#pragma once
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// Every constant-bound inner loop must carry this. Without it the compiler keeps small arrays of matrices in stack memory once
// they reach ~16 elements, and throughput drops from ~14 to ~2 TFLOPS (M4 Max).
#define UNROLL _Pragma("clang loop unroll(full)")

// ---- 8x8 simdgroup-matrix lane geometry -------------------------------------------------
// Apple GPUs spread an 8x8 matrix over 32 lanes; each lane owns one row and two adjacent columns.
static inline ushort frag_row(ushort lane) { return ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3); }
static inline ushort frag_col(ushort lane) { return ((lane >> 3) & 1) * 4 + (lane & 1) * 2; }

template <typename T> using mat8 = simdgroup_matrix<T, 8, 8>;
template <typename T> static inline mat8<T> frag(vec<T, 2> v) {
    mat8<T> m; reinterpret_cast<thread vec<T, 2>&>(m.thread_elements()) = v; return m;
}
template <typename T> static inline vec<T, 2> elems(thread mat8<T>& m) {
    return reinterpret_cast<thread vec<T, 2>&>(m.thread_elements());
}
// Sum over the 8 lanes that share a column pair (i.e. over matrix rows).
template <typename V> static inline V sum_rows(V v) {
    v += simd_shuffle_xor(v, ushort(2)); v += simd_shuffle_xor(v, ushort(4)); v += simd_shuffle_xor(v, ushort(16)); return v;
}
// Sum over the 4 lanes that share a row (i.e. over column pairs).
template <typename V> static inline V sum_cols(V v) {
    v += simd_shuffle_xor(v, ushort(1)); v += simd_shuffle_xor(v, ushort(8)); return v;
}
