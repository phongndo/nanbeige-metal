#include "common.h"
#include "types.h"
// Grouped-query attention as two register-tiled GEMMs, so no simdgroup needs threadgroup memory or barriers:
//   attn_score: S = Q K^T in tiles of QB x KB 8x8 blocks, stored as half relative to the tile's row maximum (kept in f32)
//   attn_value: O = softmax(S) V, each simdgroup accumulating 32 of the 128 dims in registers
//   MODE 0: one token;     8 rows  = the 6 query heads that share a KV head (2 unused)
//   MODE 1: 8 tokens;      QB=3 blocks of 8 rows = 3 query heads x 8 tokens
//   MODE 2: long batches;  QB=4 blocks of 8 rows = 32 consecutive tokens of one query head
// Work is split over keys by tile index (tile % NS), so results do not depend on how a decode is blocked.
#define KB 4
#define TILE (8 * KB)
struct Rows { uint m, qh; };
template <int MODE> static inline Rows row_of(uint y, uint z, uint b, uint r8) {
    return MODE == 0 ? Rows{0, y * 6 + min(r8, 5u)} : MODE == 1 ? Rows{r8, y * 3 + b} : Rows{z * 32 + b * 8 + r8, y};
}
template <int MODE> static inline uint kv_head(uint y) { return MODE == 0 ? y : MODE == 1 ? y / 2 : y / 6; }
template <int MODE> static inline uint key_end(constant AttnP& p, uint pos, uint z) { return pos + (MODE == 2 && p.causal ? min(p.limit, z * 32 + 32) : p.limit); }

template <int MODE, int QB>
kernel void attn_score(device const half* Q [[buffer(0)]], device const half* KC [[buffer(1)]], device half2* S [[buffer(2)]], device float* MX [[buffer(3)]],
                       constant AttnP& p [[buffer(4)]], device const State& st [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r8 = frag_row(lane), c2 = frag_col(lane), z = tg.z + p.row0 / 32, T = key_end<MODE>(p, st.pos, z), grp = tg.z * p.groups + tg.y;
    device const half* K = KC + kv_head<MODE>(tg.y) * p.cap * 128 + r8 * 16; device const half4* q[QB]; uint last[QB];
    UNROLL for (int b = 0; b < QB; b++) { const Rows r = row_of<MODE>(tg.y, z, b, r8); q[b] = (device const half4*)(Q + (r.m * 48 + r.qh) * 128 + c2 * 16); last[b] = p.causal ? st.pos + r.m : T - 1; }
    for (uint tile = tg.x; tile * TILE < T; tile += p.NS) {
        const uint t0 = tile * TILE; mat8<float> A[QB][KB]; UNROLL for (int b = 0; b < QB; b++) UNROLL for (int k = 0; k < KB; k++) A[b][k] = mat8<float>(0.0f);
        UNROLL for (int d = 0; d < 4; d++) {
            half4 qa[QB], qb[QB], ka[KB], kb[KB]; UNROLL for (int b = 0; b < QB; b++) { qa[b] = q[b][d]; qb[b] = q[b][d + 4]; }
            UNROLL for (int k = 0; k < KB; k++) { device const half4* kk = (device const half4*)(K + (t0 + k * 8 + c2) * 128) + d; ka[k] = kk[0]; kb[k] = kk[32]; }
            UNROLL for (int e = 0; e < 4; e++) {
                mat8<float> KM[KB]; UNROLL for (int k = 0; k < KB; k++) KM[k] = frag<float>(float2(ka[k][e], kb[k][e]));
                UNROLL for (int b = 0; b < QB; b++) { const mat8<float> QM = frag<float>(float2(qa[b][e], qb[b][e])); UNROLL for (int k = 0; k < KB; k++) simdgroup_multiply_accumulate(A[b][k], QM, KM[k], A[b][k]); }
            }
        }
        device half2* so = S + (ulong(grp) * p.tiles + tile) * QB * KB * 32 + lane; device float* mo = MX + (grp * p.tiles + tile) * QB * 8 + r8;
        UNROLL for (int b = 0; b < QB; b++) {
            float2 s[KB]; float mx = -INFINITY;
            UNROLL for (int k = 0; k < KB; k++) { const uint t = t0 + k * 8 + c2; s[k] = select(float2(-INFINITY), elems<float>(A[b][k]) * 0.08838834764831845f, uint2(t, t + 1) <= last[b]); mx = max(mx, max(s[k].x, s[k].y)); }
            mx = max(mx, simd_shuffle_xor(mx, ushort(1))); mx = max(mx, simd_shuffle_xor(mx, ushort(8)));
            const float sub = mx == -INFINITY ? 0 : mx; UNROLL for (int k = 0; k < KB; k++) so[(b * KB + k) * 32] = half2(s[k] - sub); if (c2 == 0) mo[b * 8] = mx;
        }
    }
}
template <int MODE, int QB>
kernel void attn_value(device const half2* S [[buffer(0)]], device const float* MX [[buffer(1)]], device const half* VC [[buffer(2)]], device half* O [[buffer(3)]], device float* ZO [[buffer(4)]],
                       constant AttnP& p [[buffer(5)]], device const State& st [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r8 = frag_row(lane), c2 = frag_col(lane), zg = tg.z / 4, dr = tg.z % 4, z = zg + p.row0 / 32, T = key_end<MODE>(p, st.pos, z), grp = zg * p.groups + tg.y;
    device const half* V = VC + (kv_head<MODE>(tg.y) * p.cap + r8) * 128 + dr * 32 + c2 * 4;
    device const float* mi = MX + grp * p.tiles * QB * 8 + r8; float gm[QB], zs[QB]; mat8<float> A[QB][4];
    UNROLL for (int b = 0; b < QB; b++) { gm[b] = -INFINITY; zs[b] = 0; UNROLL for (int e = 0; e < 4; e++) A[b][e] = mat8<float>(0.0f); }
    for (uint i = 0; i * TILE < T; i++) UNROLL for (int b = 0; b < QB; b++) gm[b] = max(gm[b], mi[(i * QB + b) * 8]);
    for (uint tile = tg.x; tile * TILE < T; tile += p.NV) {
        device const half2* si = S + (ulong(grp) * p.tiles + tile) * QB * KB * 32 + lane; float dm[QB]; UNROLL for (int b = 0; b < QB; b++) dm[b] = mi[(tile * QB + b) * 8] - gm[b];
        UNROLL for (int k = 0; k < KB; k++) {
            device const half4* vv = (device const half4*)(V + (tile * TILE + k * 8) * 128); const half4 v0 = vv[0], v1 = vv[1]; mat8<float> VM[4]; UNROLL for (int e = 0; e < 4; e++) VM[e] = frag<float>(float2(v0[e], v1[e]));
            UNROLL for (int b = 0; b < QB; b++) { const float2 pr = exp(float2(si[(b * KB + k) * 32]) + dm[b]); zs[b] += pr.x + pr.y; const mat8<float> PM = frag<float>(pr); UNROLL for (int e = 0; e < 4; e++) simdgroup_multiply_accumulate(A[b][e], PM, VM[e], A[b][e]); }
        }
    }
    if (MODE == 0 && r8 >= 6) return;
    UNROLL for (int b = 0; b < QB; b++) {
        const float zz = sum_cols(zs[b]), iz = zz > 0 ? 1 / zz : 0; const Rows r = row_of<MODE>(tg.y, z, b, r8); const uint idx = (tg.x * p.M + r.m) * 48 + r.qh;
        float2 a[4]; UNROLL for (int e = 0; e < 4; e++) a[e] = elems<float>(A[b][e]) * iz; device half4* o = (device half4*)(O + idx * 128 + dr * 32 + c2 * 4);
        o[0] = half4(a[0].x, a[1].x, a[2].x, a[3].x); o[1] = half4(a[0].y, a[1].y, a[2].y, a[3].y); if (p.NV > 1 && dr == 0 && c2 == 0) ZO[idx] = zz;
    }
}
#define ATT(MODE, QB) template [[host_name("attn_score_" #MODE)]] kernel void attn_score<MODE, QB>(device const half*, device const half*, device half2*, device float*, constant AttnP&, device const State&, uint3, uint); \
    template [[host_name("attn_value_" #MODE)]] kernel void attn_value<MODE, QB>(device const half2*, device const float*, device const half*, device half*, device float*, constant AttnP&, device const State&, uint3, uint);
ATT(0, 1) ATT(1, 3) ATT(2, 4)

// Weighted sum of the NV partial results: one simdgroup per (token, query head), one half4 per lane.
kernel void attn_merge(device const half4* P [[buffer(0)]], device const float* Z [[buffer(1)]], device half4* O [[buffer(2)]], constant AttnP& p [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.y * 48 + tg.x; float4 a = 0; float z = 0;
    for (uint s = 0; s < p.NV; s++) { const uint i = s * p.M * 48 + row; const float w = Z[i]; z += w; a += w * float4(P[i * 32 + lane]); }
    O[row * 32 + lane] = half4(a / z);
}
