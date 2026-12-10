#include "common.h"
#include "types.h"

// ---- embedding / norms / copies ----------------------------------------------------------------------------------------
// h = embed[token] * scale. Also seeds the per-16-column partial sums of squares that the fused RMSNorm consumes.
kernel void embed(device const uint* toks [[buffer(0)]], device const bfloat4* E [[buffer(1)]], device half4* H [[buffer(2)]], device float* SS [[buffer(3)]],
                  constant RowP& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint m = tg.y, tok = (p.a && m > 0) ? p.b : toks[m], i = tg.x * 32 + lane;   // p.a: draft block, rows > 0 are the mask token
    const half4 v = half4(float4(E[ulong(tok) * (p.I / 4) + i]) * p.scale); H[m * (p.I / 4) + i] = v;
    const float s = quad_sum(dot(float4(v), float4(v))); if ((lane & 3) == 0) SS[m * SS_SLOTS + i / 4] = s;
}
// X = rmsnorm(H) * w * scale, one threadgroup of 4 simdgroups per row; optionally refreshes SS.
kernel void norm_rows(device const half4* H [[buffer(0)]], device const bfloat4* w [[buffer(1)]], device half4* X [[buffer(2)]], device float* SS [[buffer(3)]],
                      constant RowP& p [[buffer(4)]], threadgroup float* t [[threadgroup(0)]], uint m [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint n = p.I / 4; device const half4* h = H + m * n; device half4* x = X + m * n; float s = 0;
    for (uint i = tid; i < n; i += 128) { const float4 v = float4(h[i]); s += dot(v, v); }
    s = simd_sum(s); if (lane == 0) t[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup);
    const float f = rsqrt((t[0] + t[1] + t[2] + t[3]) / p.I + p.eps) * p.scale;
    for (uint i = tid; i < n; i += 128) {
        const half4 v = half4(float4(h[i]) * float4(w[i]) * f); x[i] = v;
        if (p.a) { const float q = quad_sum(dot(float4(v), float4(v))); if ((lane & 3) == 0) SS[m * SS_SLOTS + i / 4] = q; }
    }
}
kernel void copy_rows(device const half4* A [[buffer(0)]], device half4* B [[buffer(1)]], constant RowP& p [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    B[g.y * p.a / 4 + p.b / 4 + g.x] = A[g.y * p.I / 4 + g.x];   // B row stride a, column offset b
}
kernel void pick_row(device const half4* A [[buffer(0)]], device half4* B [[buffer(1)]], constant RowP& p [[buffer(2)]], uint i [[thread_position_in_grid]]) { B[i] = A[p.a * p.I / 4 + i]; }
kernel void advance(device State& st [[buffer(0)]], constant RowP& p [[buffer(1)]], uint i [[thread_position_in_grid]]) { st.pos += p.a; }

// ---- drafter-only pieces -----------------------------------------------------------------------------------------------
// Two-tap grouped dynamic convolution over the block. side 0: X -> Y; side 1 (a=1): H += scale * conv(X).
kernel void conv(device const half4* X [[buffer(0)]], device const half* D [[buffer(1)]], device const bfloat4* B [[buffer(2)]], device half4* Y [[buffer(3)]],
                 constant RowP& p [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint n = p.I / 4, m = g.y, i = g.x, grp = i / 4; device const half* d = D + m * 768 + p.a * 384; device const bfloat4* b = B + p.a * 2 * n;
    float4 y = (float4(b[i]) + float(d[grp])) * float4(X[m * n + i]);
    if (m > 0) y += (float4(b[n + i]) + float(d[192 + grp])) * float4(X[(m - 1) * n + i]);
    if (p.a) Y[m * n + i] = half4(float4(Y[m * n + i]) + y * p.scale); else Y[m * n + i] = half4(y);
}
// Raw q|k|v rows -> q/k RMSNorm + RoPE; queries to Q, keys/values into the cache. One simdgroup per (row, head).
kernel void qk_norm_rope(device const half4* Y [[buffer(0)]], device const bfloat4* qn [[buffer(1)]], device const bfloat4* kn [[buffer(2)]], device half4* Q [[buffer(3)]],
                         device half4* KC [[buffer(4)]], device half4* VC [[buffer(5)]], device const float2* rope [[buffer(6)]], device const State& st [[buffer(7)]],
                         constant RowP& p [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint H = tg.x + p.a, m = tg.y, pos = st.pos + m; float4 v = float4(Y[m * 2048 + H * 32 + lane]);
    if (H < 56) {
        v *= rsqrt(simd_sum(dot(v, v)) / 128 + 1e-5f) * float4(H < 48 ? qn[lane] : kn[lane]);
        const float4 o = simd_shuffle_xor(v, ushort(16)); device const float2* r = rope + pos * 64 + (lane & 15) * 4;
        const float4 c = float4(r[0].x, r[1].x, r[2].x, r[3].x), s = float4(r[0].y, r[1].y, r[2].y, r[3].y);
        v = lane < 16 ? v * c - o * s : v * c + o * s;
    }
    if (H < 48) Q[(m * 48 + H) * 32 + lane] = half4(v); else if (H < 56) KC[((H - 48) * p.b + pos) * 32 + lane] = half4(v); else VC[((H - 56) * p.b + pos) * 32 + lane] = half4(v);
}

// ---- exact top-k + rescoring -------------------------------------------------------------------------------------------
// Every top-k token lives in one of the k tiles with the largest maxima, so we bisect twice: over tile maxima, then over the
// surviving tiles' logits. Ties at the cutoff can leave more than k survivors, so survivors are ranked by (logit, token id) and
// the first k kept; dropping by arrival order would be nondeterministic and could lose the best token. Those k are rescored
// against the full-precision bf16 head rows and sorted.
static inline ushort key_of(half v) { const ushort b = as_type<ushort>(v); return (b & 0x8000) ? ushort(~b) : ushort(b | 0x8000); }
#define TT 128
static ushort kth_key(threadgroup const ushort* k, uint n, uint want, threadgroup uint* cnt, uint tid, uint sg, uint lane) {
    ushort t = 0;
    for (int bit = 15; bit >= 0; bit--) {
        const ushort c = t | ushort(1u << bit); uint n_ge = 0; for (uint i = tid; i < n; i += TT) n_ge += k[i] >= c;
        n_ge = simd_sum(n_ge); threadgroup uint* o = cnt + (bit & 1) * 4; if (lane == 0) o[sg] = n_ge; threadgroup_barrier(mem_flags::mem_threadgroup);
        if (o[0] + o[1] + o[2] + o[3] >= want) t = c;
    }
    return t;
}
kernel void topk(device const half* L [[buffer(0)]], device const float* TM [[buffer(1)]], device const half4* X [[buffer(2)]], device const bfloat4* H16 [[buffer(3)]],
                 device Cand* C [[buffer(4)]], constant RowP& p [[buffer(5)]], threadgroup ushort* keys [[threadgroup(0)]], threadgroup uint* cnt [[threadgroup(1)]],
                 threadgroup atomic_uint* na [[threadgroup(2)]], threadgroup uint* tiles [[threadgroup(3)]], threadgroup uint* cand [[threadgroup(4)]], threadgroup float* part [[threadgroup(5)]], threadgroup uint* surv [[threadgroup(6)]],
                 uint m [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint V = p.I, nt = p.a; device const half* l = L + m * V; device const float* tm = TM + m * nt;
    if (tid == 0) { atomic_store_explicit(&na[0], 0, memory_order_relaxed); atomic_store_explicit(&na[1], 0, memory_order_relaxed); }
    tiles[tid] = 0; if (tid < NCAND) cand[tid] = 0;
    for (uint i = tid; i < nt; i += TT) keys[i] = key_of(half(tm[i]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ushort t = kth_key(keys, nt, NCAND, cnt, tid, sg, lane);
    for (uint i = tid; i < nt; i += TT) if (keys[i] >= t) { const uint j = atomic_fetch_add_explicit(&na[0], 1, memory_order_relaxed); if (j < TT) tiles[j] = i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = min(atomic_load_explicit(&na[0], memory_order_relaxed), uint(TT)) * 32;
    for (uint i = tid; i < n; i += TT) keys[i] = key_of(l[tiles[i / 32] * 32 + i % 32]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    t = kth_key(keys, n, NCAND, cnt, tid, sg, lane);
    for (uint i = tid; i < n; i += TT) if (keys[i] >= t) { const uint j = atomic_fetch_add_explicit(&na[1], 1, memory_order_relaxed); if (j < TT) surv[j] = tiles[i / 32] * 32 + i % 32; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint ns = min(atomic_load_explicit(&na[1], memory_order_relaxed), uint(TT));
    if (tid < ns) {
        const uint me = surv[tid]; const ushort mk = key_of(l[me]); uint r = 0; for (uint j = 0; j < ns && r < NCAND; j++) { const uint ot = surv[j]; const ushort ok = key_of(l[ot]); r += ok > mk || (ok == mk && ot < me); }
        if (r < NCAND) cand[r] = me;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tok = cand[lane]; device const bfloat4* h = H16 + ulong(tok) * 768 + sg * 192; device const half4* x = X + m * 768 + sg * 192;
    float s = 0; for (uint i = 0; i < 192; i++) s += dot(float4(h[i]), float4(x[i]));
    part[tid] = s; threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    s = part[lane] + part[32 + lane] + part[64 + lane] + part[96 + lane]; uint rank = 0;
    for (ushort j = 0; j < 32; j++) { const float o = simd_broadcast(s, j); const uint ot = simd_broadcast(tok, j); rank += o > s || (o == s && ot < tok); }
    C[m * NCAND + rank] = Cand{tok, s};
}

// ---- sampling ----------------------------------------------------------------------------------------------------------
static inline float gumbel(uint seed, uint pos, uint tok) {
    uint3 v = uint3(seed, pos, tok) * 1664525u + 1013904223u; v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; v ^= v >> 16; v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return -log(-log((float(v.z >> 9) + 0.5f) * (1.0f / 8388608.0f)));
}
// Each lane holds one candidate. Returns the sampled lane. temperature -> top-k -> top-p -> Gumbel-max.
// Noise depends only on (seed, position, token), so the drafter and the target draw with common random numbers: the emitted
// stream is exactly what plain sampling from the target would produce, while draft/target agreement is maximised.
static inline uint sample(float logit, uint tok, bool valid, constant SampleP& s, uint pos, uint lane) {
    logit = valid ? logit : -INFINITY; const float top = simd_max(logit); float g = logit;
    if (s.temp > 0) {
        float pr = exp((logit - top) / s.temp); uint rank = 0; float above = 0, kept = 0;
        for (ushort j = 0; j < 32; j++) { const float ol = simd_broadcast(logit, j); const uint ot = simd_broadcast(tok, j); rank += ol > logit || (ol == logit && ot < tok && ol != -INFINITY); }
        if (s.top_k > 0 && rank >= s.top_k) pr = 0;
        kept = simd_sum(pr); for (ushort j = 0; j < 32; j++) { const float o = simd_broadcast(pr, j); const uint r = simd_broadcast(rank, j); above += r < rank ? o : 0; }
        g = (pr > 0 && above < s.top_p * kept) ? (logit - top) / s.temp + gumbel(s.seed, pos, tok) : -INFINITY;
    }
    const float best = simd_max(g); const uint bt = simd_min(g == best ? tok : 0xffffffffu); // ties -> lowest token id
    return simd_min(g == best && tok == bt ? lane : 99u);
}

// hidden_projection(x) for the candidate selector: one thread per (position, rank).
kernel void sel_proj(device const half4* X [[buffer(0)]], device const bfloat4* P [[buffer(1)]], device float* G [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    float s = 0; for (uint i = 0; i < 768; i++) s += dot(float4(X[g.y * 768 + i]), float4(P[g.x * 768 + i])); G[g.y * 256 + g.x] = s;
}
// Walk the block left to right: score = unary logit + <pred[prev] * gate, succ[cand]>.
kernel void sel_walk(device const Cand* C [[buffer(0)]], device const float4* G [[buffer(1)]], device const bfloat4* pred [[buffer(2)]], device const bfloat4* succ [[buffer(3)]],
                     device State& st [[buffer(4)]], constant SampleP& sp [[buffer(5)]], uint lane [[thread_index_in_simdgroup]]) {
    uint prev = st.tokens[0]; const uint pos = st.pos;
    for (int i = 1; i < BLOCK; i++) {
        const float4 g0 = float4(pred[ulong(prev) * 64 + lane]) * G[i * 64 + lane], g1 = float4(pred[ulong(prev) * 64 + 32 + lane]) * G[i * 64 + 32 + lane]; float score = 0; uint tok = 0;
        for (uint c = 0; c < 16; c++) {
            const Cand cc = C[i * NCAND + c]; const float e = simd_sum(dot(g0, float4(succ[ulong(cc.tok) * 64 + lane])) + dot(g1, float4(succ[ulong(cc.tok) * 64 + 32 + lane])));
            if (lane == c) { score = cc.logit + e; tok = cc.tok; }
        }
        const uint w = sample(score, tok, lane < 16, sp, pos + i, lane); prev = simd_shuffle(tok, ushort(w)); if (lane == 0) st.tokens[i] = prev;
    }
}
// Sample every row from the target, accept the longest matching draft prefix, advance the state. p.a = rows (1 or BLOCK).
kernel void verify(device const Cand* C [[buffer(0)]], device State& st [[buffer(1)]], device Record* ring [[buffer(2)]], constant SampleP& sp [[buffer(3)]], constant RowP& p [[buffer(4)]],
                   uint lane [[thread_index_in_simdgroup]]) {
    uint out[BLOCK], n = 0; bool ok = true; const uint pos = st.pos;
    for (uint m = 0; m < p.a; m++) {
        const Cand c = C[m * NCAND + lane]; const uint w = sample(c.logit, c.tok, true, sp, pos + m + 1, lane); out[m] = simd_shuffle(c.tok, ushort(w));
        if (ok) n = m + 1; ok = ok && m + 1 < p.a && out[m] == st.tokens[m + 1];
    }
    if (lane != 0) return;
    device Record& r = ring[st.step % RING]; r.n = n; r.pos = pos; r.drafted = p.a - 1; for (uint m = 0; m < n; m++) r.tokens[m] = out[m];
    st.tokens[0] = out[n - 1]; st.pos = pos + n; st.step++;
}
// Same as verify for the last prompt row: the prompt is already in the cache, so pos does not move.
kernel void first_token(device const Cand* C [[buffer(0)]], device State& st [[buffer(1)]], device Record* ring [[buffer(2)]], constant SampleP& sp [[buffer(3)]], uint lane [[thread_index_in_simdgroup]]) {
    const uint w = sample(C[lane].logit, C[lane].tok, true, sp, st.pos, lane); const uint t = simd_shuffle(C[lane].tok, ushort(w)); if (lane != 0) return;
    device Record& r = ring[st.step % RING]; r.n = 1; r.pos = st.pos; r.drafted = 0; r.tokens[0] = t; st.tokens[0] = t; st.step++;
}
