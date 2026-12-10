#pragma once
#include <Metal/Metal.hpp>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <vector>
#include "shaders/types.h"

struct Config {
    uint32_t hidden, ffn, n_q, n_kv, head_dim, layers, loops, vocab, eos, draft_layers, block, mask_token, sel_rank, sel_k;
    float eps; double rope_theta; std::vector<uint32_t> taps;
};
enum class Mode { Plain, Padded, Spec };   // one token/step, one token/step through the 8-row kernels (tests), speculative
struct GenStats { double seconds = 0, gpu_seconds = 0; uint32_t tokens = 0, steps = 0; bool full = false; };   // full: stopped because the context ran out

class Engine {
public:
    Engine(const std::string& model_path, uint32_t ctx);
    ~Engine();
    const Config& config() const { return cfg; }
    uint32_t capacity() const { return cap; }

    // Append tokens to the context starting at position `pos` (everything before it is reused) and sample the next token.
    uint32_t prefill(std::span<const uint32_t> toks, uint32_t pos, const SampleP& s, double* seconds = nullptr);
    // Continue from the last sampled token. on_tokens gets each step's new tokens; return false to stop.
    GenStats generate(Mode mode, uint32_t max_new, const SampleP& s, const std::function<bool(std::span<const uint32_t>)>& on_tokens);

    // --- test hooks ---
    // Runs tokens in steps of M rows (1, 8, or a multiple of 16); returns hidden states [loops*layers][T][H] (unscaled) and/or logits [T][V].
    void trace(std::span<const uint32_t> toks, uint32_t M, std::vector<float>* hidden, std::vector<float>* logits, std::vector<Cand>* cands);
    // GPU milliseconds per stage, each stage run for all layers in isolation at context position `pos`.
    std::vector<std::pair<std::string, double>> profile(uint32_t rows, uint32_t pos);
    // Drafts one block after prefill() with the given anchor; returns the drafter's residual stream [8][H] (unscaled) and the 7 drafts.
    std::vector<float> probe_draft(uint32_t anchor, uint32_t layers, std::vector<uint32_t>& drafts);

private:
    struct Mat { MTL::Buffer* b; size_t W, S, Z; uint32_t bits, I, O, R, tiles; bool wide; };
    struct Layer { Mat qkv, o, gu, down; size_t n1, n2; };
    struct DraftLayer : Layer { Mat aproj, mproj; size_t abase, mbase, qn, kn; };
    struct Enc;
    Config cfg; uint32_t cap;
    MTL::Device* dev; MTL::CommandQueue* queue; MTL::Library* lib; MTL::ResidencySet* rset;
    MTL::Buffer *model, *kv, *dkv, *rope, *state, *ring, *toks, *h, *ss, *ss2, *q, *att, *mz, *sc, *smax, *o, *z, *x, *logits, *tmax, *cands, *taps, *dh, *dx, *dy, *dyn, *dp, *gate, *dump;
    std::vector<Layer> tl; std::vector<DraftLayer> dl; Mat head, fc;
    std::map<std::string, size_t> off; size_t base = 0; std::map<std::string, MTL::ComputePipelineState*> psos;
    size_t kv_layer_bytes;

    MTL::ComputePipelineState* pso(const std::string& name, int in = -1, int out = 0, int split = 1);
    MTL::Buffer* alloc(size_t n);
    void mm(Enc& e, const Mat& m, uint32_t rows, int in, int out, MTL::Buffer* X, MTL::Buffer* Y, MTL::Buffer* ssin, size_t norm, MTL::Buffer* ssout, MTL::Buffer* kvb, size_t kvoff, uint32_t tile0 = 0, uint32_t ntiles = 0);
    void attention(Enc& e, uint32_t rows, MTL::Buffer* kvb, size_t kvoff, bool causal, uint32_t upper);
    void target(Enc& e, uint32_t rows, uint32_t upper, bool dump_h = false);
    void head_topk(Enc& e, uint32_t rows, MTL::Buffer* hidden, size_t norm, float eps, MTL::Buffer* xout);
    void draft_context(Enc& e, uint32_t rows);
    void draft_block(Enc& e, const SampleP& s);
};
