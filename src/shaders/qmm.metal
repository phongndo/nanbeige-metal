#include "common.h"
#include "types.h"
// Fused quantized matmul:  Y[m][r] = sum_c W[r][c] X[m][c], with the cheap neighbouring ops folded in.
//
// Weight layout ("frag layout"); R = 8-row blocks per tile, g = group of 32 columns, lane = SIMD lane:
//   4-bit  W: uint  [tile][g][b][lane]     S: bfloat [tile][g][b][row8]     Z: uint [tile][g][b] (8 nibbles, one per row)
//   8-bit  W: uint2 [tile][g][b][lane]     S: bfloat [tile][g/4][b][row8]   (symmetric)
// A lane owns row r8 and column pair p; its 8 codes are columns g*32 + p*8 + {0..7}. Codes (2k, 2k+1) are exactly the two
// elements this lane holds of the k-th 8x8 simdgroup matrix, so weights go from memory to matrix registers with one unpack.
constant int IN_MODE [[function_constant(0)]];   // 0: half X   1: RMSNorm(residual) computed on load
constant int OUT_MODE [[function_constant(1)]];  // see emit()
constant int SPLIT [[function_constant(2)]];     // simdgroups sharing one tile (each takes a column range)
enum { OUT_PLAIN, OUT_QKV, OUT_QKV_RAW, OUT_SWIGLU, OUT_RESID, OUT_HEAD };

#define MM_ARGS device const uint* W [[buffer(0)]], device const bfloat* Sc [[buffer(1)]], device const uint* Z [[buffer(2)]], \
    device const half* X [[buffer(3)]], device const float* SSin [[buffer(4)]], device const bfloat* Nw [[buffer(5)]], \
    device half* Y [[buffer(6)]], device float* SSout [[buffer(7)]], device half* KC [[buffer(8)]], device half* VC [[buffer(9)]], \
    device const float2* rope [[buffer(10)]], device const State& st [[buffer(11)]], constant MMP& p [[buffer(12)]]

// Write one output row-vector's values for this lane's row in each of the tile's R blocks.
// Returns the lane's contribution to the tile statistic (sum of squares, or max for the head).
template <int R>
static inline float emit(thread const float* y, uint m, uint tile, uint r8, device half* Y, device half* KC, device half* VC,
                         device const float2* rope, uint pos, constant MMP& p) {
    float stat = OUT_MODE == OUT_HEAD ? -INFINITY : 0;
    if (OUT_MODE == OUT_PLAIN) {
        UNROLL for (int b = 0; b < R; b++) Y[m * p.O + (tile * R + b) * 8 + r8] = half(y[b] * p.gain);
    } else if (OUT_MODE == OUT_QKV || OUT_MODE == OUT_QKV_RAW) {
        const uint H = tile / 4, t = tile % 4;               // tile = 1/4 of a head, blocks = (lo, hi) RoPE halves
        UNROLL for (int j = 0; j < R / 2; j++) {
            const uint i = (t * 2 + j) * 8 + r8; float a = y[2 * j], b = y[2 * j + 1];
            if (OUT_MODE == OUT_QKV_RAW) { Y[m * p.O + H * 128 + i] = half(a); Y[m * p.O + H * 128 + 64 + i] = half(b); continue; }
            if (H < 56) { const float2 cs = rope[(pos + m) * 64 + i]; const float a0 = a; a = a0 * cs.x - b * cs.y; b = b * cs.x + a0 * cs.y; }
            device half* o = H < 48 ? Y + (m * 48 + H) * 128 : H < 56 ? KC + ((H - 48) * p.cap + pos + m) * 128 : VC + ((H - 56) * p.cap + pos + m) * 128;
            o[i] = half(a); o[i + 64] = half(b);
        }
    } else if (OUT_MODE == OUT_SWIGLU) {
        UNROLL for (int j = 0; j < R / 2; j++) { const float g = y[2 * j], u = y[2 * j + 1]; Y[m * (p.O / 2) + (tile * 2 + j) * 8 + r8] = half(g / (1 + exp(-g)) * u * p.gain); }
    } else if (OUT_MODE == OUT_RESID) {                      // residual stream is stored scaled by H_SCALE to keep headroom in half
        UNROLL for (int b = 0; b < R; b++) { device half& h = Y[m * p.O + (tile * R + b) * 8 + r8]; const half v = half(float(h) + p.gain * y[b]); h = v; stat += float(v) * float(v); }
    } else {
        UNROLL for (int b = 0; b < R; b++) { const half v = half(y[b]); Y[m * p.O + (tile * R + b) * 8 + r8] = v; stat = max(stat, float(v)); }
    }
    return stat;
}

template <int BITS, int R>
kernel void qmv(MM_ARGS, threadgroup float* tgm [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r8 = frag_row(lane), c2 = frag_col(lane), tile = tg + p.tile0;
    const uint G = p.I / 32, g0 = sg * G / SPLIT, g1 = (sg + 1) * G / SPLIT;
    device const uint* w = W + ((ulong(tile) * G + g0) * R * 32 + lane) * (BITS == 8 ? 2 : 1);
    device const half4* x = (device const half4*)(X + g0 * 32 + c2 * 4);
    device const bfloat4* nw = (device const bfloat4*)(Nw + g0 * 32 + c2 * 4);
    float f = 1;
    if (IN_MODE == 1) { float s = 0; UNROLL for (int i = 0; i < SS_SLOTS / 32; i++) s += SSin[i * 32 + lane]; f = rsqrt(simd_sum(s) / p.I + NORM_EPS * H_SCALE * H_SCALE); }
    const uint zs = 4 * r8;
    device const bfloat* sp = BITS == 4 ? Sc + (ulong(tile) * G + g0) * R * 8 + r8 : Sc + ulong(tile) * (G / 4) * R * 8 + r8; device const uint* zp = Z + (ulong(tile) * G + g0) * R;
    float acc[R]; UNROLL for (int b = 0; b < R; b++) acc[b] = 0;
    for (uint g = g0; g < g1; g++) {
        float4 xl = float4(x[0]), xh = float4(x[1]);
        if (IN_MODE == 1) { xl *= float4(nw[0]); xh *= float4(nw[1]); }
        if (BITS == 4) {
            const float4 ev = float4(xl.xz, xh.xz), od = float4(xl.yw, xh.yw); const float sx = dot(ev + od, float4(1));
            UNROLL for (int b = 0; b < R; b++) {
                const uint q = w[b * 32];
                const float d = dot(float4(as_type<uchar4>(q & 0x0f0f0f0fu)), ev) + dot(float4(as_type<uchar4>((q >> 4) & 0x0f0f0f0fu)), od);
                acc[b] += float(sp[b * 8]) * (d - float((zp[b] >> zs) & 15) * sx);
            }
            sp += R * 8; zp += R;
        } else {
            device const bfloat* s = sp + g / 4 * R * 8;
            UNROLL for (int b = 0; b < R; b++) acc[b] += float(s[b * 8]) * (dot(float4(as_type<char4>(w[b * 64])), xl) + dot(float4(as_type<char4>(w[b * 64 + 1])), xh));
        }
        w += R * 32 * (BITS == 8 ? 2 : 1); x += 8; nw += 8;
    }
    UNROLL for (int b = 0; b < R; b++) acc[b] = sum_cols(acc[b]) * f;
    if (SPLIT > 1) {
        if (c2 == 0) UNROLL for (int b = 0; b < R; b++) tgm[(sg * R + b) * 8 + r8] = acc[b];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) return;
        UNROLL for (int b = 0; b < R; b++) { acc[b] = 0; for (int j = 0; j < SPLIT; j++) acc[b] += tgm[(j * R + b) * 8 + r8]; }
    }
    float stat = OUT_MODE == OUT_HEAD ? -INFINITY : 0;
    if (c2 == 0) stat = emit<R>(acc, 0, tile, r8, Y, KC, VC, rope, st.pos, p);
    if (OUT_MODE == OUT_RESID) { stat = simd_sum(stat); if (lane == 0) SSout[tile] = stat; }
    if (OUT_MODE == OUT_HEAD) { stat = simd_max(stat); if (lane == 0) SSout[tile] = stat; }
}

template <typename T, int BITS, int R, int TB>
kernel void qmm(MM_ARGS, threadgroup float2* tgm [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    typedef vec<T, 2> T2; typedef vec<T, 4> T4;
    const uint r8 = frag_row(lane), c2 = frag_col(lane), tile = tg.x + p.tile0, m0 = tg.y * 8 * TB;
    const uint G = p.I / 32, g0 = sg * G / SPLIT, g1 = (sg + 1) * G / SPLIT;
    device const uint* w = W + ((ulong(tile) * G + g0) * R * 32 + lane) * (BITS == 8 ? 2 : 1);
    device const half4* x = (device const half4*)(X + (m0 + c2) * p.I + g0 * 32 + (r8 >> 1) * 8);
    device const bfloat4* nw = (device const bfloat4*)(Nw + g0 * 32 + (r8 >> 1) * 8);
    const uint xs = p.I / 4; const bool odd = r8 & 1; const uint zs = 4 * r8;
    device const bfloat* sp = BITS == 4 ? Sc + (ulong(tile) * G + g0) * R * 8 + r8 : Sc + ulong(tile) * (G / 4) * R * 8 + r8; device const uint* zp = Z + (ulong(tile) * G + g0) * R;
    float2 f[TB];
    if (IN_MODE == 1) UNROLL for (int t = 0; t < TB; t++) {
        device const float* ss = SSin + (m0 + t * 8 + c2) * SS_SLOTS + r8 * (SS_SLOTS / 8); float2 s = 0;
        UNROLL for (int i = 0; i < SS_SLOTS / 8; i++) s += float2(ss[i], ss[SS_SLOTS + i]);
        f[t] = rsqrt(sum_rows(s) / p.I + NORM_EPS * H_SCALE * H_SCALE);
    }
    float2 acc[R][TB]; UNROLL for (int b = 0; b < R; b++) UNROLL for (int t = 0; t < TB; t++) acc[b][t] = 0;
    for (uint g = g0; g < g1; g++) {
        mat8<T> XM[TB][4]; float2 sx[TB]; float4 n4;
        if (IN_MODE == 1) { const bfloat4 a = nw[0], b = nw[1]; n4 = odd ? float4(a.y, a.w, b.y, b.w) : float4(a.x, a.z, b.x, b.z); }
        UNROLL for (int t = 0; t < TB; t++) {
            device const half4* xx = x + t * 8 * xs; const half4 a0 = xx[0], a1 = xx[1], b0 = xx[xs], b1 = xx[xs + 1];
            T4 u, v;
            if (BITS == 4) {  // frag k holds codes (2k, 2k+1) -> matrix row parity selects even/odd columns
                u = T4(select(half4(a0.xz, a1.xz), half4(a0.yw, a1.yw), bool4(odd))); v = T4(select(half4(b0.xz, b1.xz), half4(b0.yw, b1.yw), bool4(odd)));
            } else { u = T4(select(half4(a0.xz, a1.xz), half4(a0.yw, a1.yw), bool4(odd))); v = T4(select(half4(b0.xz, b1.xz), half4(b0.yw, b1.yw), bool4(odd))); }
            if (IN_MODE == 1) { u = T4(float4(u) * (n4 * f[t].x)); v = T4(float4(v) * (n4 * f[t].y)); }
            UNROLL for (int k = 0; k < 4; k++) XM[t][k] = frag<T>(T2(u[k], v[k]));
            if (BITS == 4) sx[t] = sum_rows(float2(dot(float4(u), float4(1)), dot(float4(v), float4(1))));
        }
        UNROLL for (int b = 0; b < R; b++) {
            mat8<T> WM[4]; float s, z = 0;
            if (BITS == 4) {
                const uint q = w[b * 32]; const T4 lo = T4(as_type<uchar4>(q & 0x0f0f0f0fu)), hi = T4(as_type<uchar4>((q >> 4) & 0x0f0f0f0fu));
                UNROLL for (int k = 0; k < 4; k++) WM[k] = frag<T>(T2(lo[k], hi[k]));
                s = float(sp[b * 8]); z = float((zp[b] >> zs) & 15);
            } else {
                const T4 lo = T4(as_type<char4>(w[b * 64])), hi = T4(as_type<char4>(w[b * 64 + 1]));
                WM[0] = frag<T>(lo.xy); WM[1] = frag<T>(lo.zw); WM[2] = frag<T>(hi.xy); WM[3] = frag<T>(hi.zw);
                s = float(sp[(g / 4 * R + b) * 8]);
            }
            UNROLL for (int t = 0; t < TB; t++) {
                mat8<T> A = WM[0] * XM[t][0];
                UNROLL for (int k = 1; k < 4; k++) simdgroup_multiply_accumulate(A, WM[k], XM[t][k], A);
                if (BITS == 4) acc[b][t] += s * (float2(elems<T>(A)) - z * sx[t]); else acc[b][t] += s * float2(elems<T>(A));
            }
        }
        w += R * 32 * (BITS == 8 ? 2 : 1); x += 8; nw += 8; if (BITS == 4) { sp += R * 8; zp += R; }
    }
    if (SPLIT > 1) {
        UNROLL for (int t = 0; t < TB; t++) UNROLL for (int b = 0; b < R; b++) tgm[((sg * TB + t) * R + b) * 32 + lane] = acc[b][t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) return;
        UNROLL for (int t = 0; t < TB; t++) UNROLL for (int b = 0; b < R; b++) { float2 a = 0; for (int j = 0; j < SPLIT; j++) a += tgm[((j * TB + t) * R + b) * 32 + lane]; acc[b][t] = a; }
    }
    UNROLL for (int t = 0; t < TB; t++) {
        float y0[R], y1[R]; UNROLL for (int b = 0; b < R; b++) { y0[b] = acc[b][t].x; y1[b] = acc[b][t].y; }
        const uint m = m0 + t * 8 + c2;
        float2 stat = float2(emit<R>(y0, m, tile, r8, Y, KC, VC, rope, st.pos, p), emit<R>(y1, m + 1, tile, r8, Y, KC, VC, rope, st.pos, p));
        if (OUT_MODE == OUT_RESID) { stat = sum_rows(stat); if (r8 == 0) { SSout[m * SS_SLOTS + tile] = stat.x; SSout[(m + 1) * SS_SLOTS + tile] = stat.y; } }
        if (OUT_MODE == OUT_HEAD) {
            stat = max(stat, simd_shuffle_xor(stat, ushort(2))); stat = max(stat, simd_shuffle_xor(stat, ushort(4))); stat = max(stat, simd_shuffle_xor(stat, ushort(16)));
            const uint nt = p.O / (8 * R); if (r8 == 0) { SSout[m * nt + tile] = stat.x; SSout[(m + 1) * nt + tile] = stat.y; }
        }
    }
}
#define MMT device const uint*, device const bfloat*, device const uint*, device const half*, device const float*, device const bfloat*, device half*, device float*, device half*, device half*, device const float2*, device const State&, constant MMP&
#define QMV(B, R) template [[host_name("qmv_b" #B "_r" #R)]] kernel void qmv<B, R>(MMT, threadgroup float*, uint, uint, uint);
#define QMM(T, B, R, TB) template [[host_name("qmm_" #T "_b" #B "_r" #R "_t" #TB)]] kernel void qmm<T, B, R, TB>(MMT, threadgroup float2*, uint2, uint, uint);
QMV(4, 2) QMV(4, 4) QMV(8, 2) QMV(8, 4)
#define QMMS(T, B) QMM(T, B, 2, 1) QMM(T, B, 4, 1) QMM(T, B, 2, 2) QMM(T, B, 4, 2) QMM(T, B, 2, 4) QMM(T, B, 4, 4)
QMMS(half, 4) QMMS(float, 4) QMMS(float, 8) QMMS(half, 8)
