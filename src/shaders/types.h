#pragma once
// Structures shared by the C++ engine and the Metal shaders.
#ifdef __METAL_VERSION__
#define CONSTANT constant
#else
#include <cstdint>
typedef uint32_t uint;
#define CONSTANT static constexpr
#endif
CONSTANT int BLOCK = 8;        // speculative block: 1 anchor + 7 drafts
CONSTANT int NCAND = 32;       // candidates rescored with the exact bf16 head
CONSTANT int CTX_ALIGN = 128;  // KV capacity granularity
CONSTANT int SS_SLOTS = 192;   // partial sums of squares per row (3072 / 16)
CONSTANT int RING = 256;

struct State {            // GPU-resident decode state; the GPU advances it without CPU round trips
    uint pos;             // tokens already in the KV cache
    uint step;
    uint tokens[BLOCK];   // [0] = anchor (sampled, not yet in cache), rest = drafts
};
struct Record { uint n, pos, drafted, tokens[BLOCK]; };   // per-step output, read by the CPU
struct Cand { uint tok; float logit; };
struct MMP { uint I, O, M, tile0, cap; float gain; };   // gain: output scale
struct AttnP { uint M, cap, NS, NV, causal, limit, row0, tiles, groups; };  // NS/NV: key splits of the score/value pass
struct SampleP { float temp, top_p; uint top_k, seed; };
struct RowP { uint M, I, a, b; float scale, eps; };
// Residual streams are stored in half at a reduced scale (RMSNorm makes the model invariant to it, with eps scaled to match).
// Peak magnitudes: target ~3.1e4, drafter ~3.1e5.
CONSTANT float H_SCALE = 0.25f, DH_SCALE = 1.0f / 32;
CONSTANT float Z_SCALE = 1.0f / 16;   // MLP activations (up to ~1e3), so that 32-term sums of code*activation stay in half range
CONSTANT float NORM_EPS = 1e-5f;
