#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include "engine.hpp"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// The shaders ship as source and are compiled by the system at startup (0.4 s the first time, then cached by macOS), so building
// needs neither Xcode nor its Metal toolchain.
__asm__(".section __TEXT,__const\n.globl _nb_shaders\n_nb_shaders:\n.incbin \"build/shaders.metal\"\n.byte 0\n.text\n");
extern "C" const char nb_shaders[];

enum { OUT_PLAIN, OUT_QKV, OUT_QKV_RAW, OUT_SWIGLU, OUT_RESID, OUT_HEAD };
static constexpr uint32_t MAX_ROWS = 512, NSPLIT = 10, VSPLIT = 5;
static constexpr float H_EPS = NORM_EPS * H_SCALE * H_SCALE, DH_EPS = NORM_EPS * DH_SCALE * DH_SCALE;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void check(bool ok, const std::string& m) { if (!ok) throw std::runtime_error(m); }

// Thin recorder over a concurrent compute encoder: barriers are explicit, so independent dispatches overlap.
struct Engine::Enc {
    MTL::CommandBuffer* cb; MTL::ComputeCommandEncoder* e;
    Enc(MTL::CommandQueue* q) { cb = q->commandBufferWithUnretainedReferences(); e = cb->computeCommandEncoder(MTL::DispatchTypeConcurrent); }
    void barrier() { e->memoryBarrier(MTL::BarrierScopeBuffers); }
    void pipe(MTL::ComputePipelineState* p) { e->setComputePipelineState(p); }
    void buf(int i, const MTL::Buffer* b, size_t o = 0) { e->setBuffer(b, o, i); }
    template <class T> void arg(int i, const T& v) { e->setBytes(&v, sizeof v, i); }
    void tgm(int i, size_t n) { e->setThreadgroupMemoryLength((n + 15) / 16 * 16, i); }
    void groups(uint32_t x, uint32_t y, uint32_t z, uint32_t per) { e->dispatchThreadgroups(MTL::Size(x, y, z), MTL::Size(per, 1, 1)); }
    void threads(uint32_t x, uint32_t y, uint32_t per) { e->dispatchThreads(MTL::Size(x, y, 1), MTL::Size(per, 1, 1)); }
    void commit() { e->endEncoding(); cb->commit(); }
    void wait() { cb->waitUntilCompleted(); check(cb->status() == MTL::CommandBufferStatusCompleted, cb->error() ? cb->error()->localizedDescription()->utf8String() : "GPU error"); }
};

MTL::Buffer* Engine::alloc(size_t n) { auto* b = dev->newBuffer(n, MTL::ResourceStorageModeShared); check(b, "allocation failed"); rset->addAllocation(b); return b; }

MTL::ComputePipelineState* Engine::pso(const std::string& name, int in, int out, int split) {
    const std::string key = name + "/" + std::to_string(in) + "/" + std::to_string(out) + "/" + std::to_string(split);
    if (auto it = psos.find(key); it != psos.end()) return it->second;
    NS::Error* err = nullptr; auto* fcv = MTL::FunctionConstantValues::alloc()->init();
    if (in >= 0) { fcv->setConstantValue(&in, MTL::DataTypeInt, NS::UInteger(0)); fcv->setConstantValue(&out, MTL::DataTypeInt, NS::UInteger(1)); fcv->setConstantValue(&split, MTL::DataTypeInt, NS::UInteger(2)); }
    auto* f = lib->newFunction(NS::String::string(name.c_str(), NS::UTF8StringEncoding), fcv, &err); check(f, "missing kernel " + name);
    auto* p = dev->newComputePipelineState(f, &err); check(p, name + ": " + (err ? err->localizedDescription()->utf8String() : "pipeline error")); f->release(); fcv->release();
    return psos[key] = p;
}

Engine::Engine(const std::string& path, uint32_t ctx) {
    auto* pool = NS::AutoreleasePool::alloc()->init(); NS::Error* err = nullptr;
    dev = MTL::CreateSystemDefaultDevice(); check(dev, "no Metal device"); queue = dev->newCommandQueue();
    auto* co = MTL::CompileOptions::alloc()->init(); co->setLanguageVersion(MTL::LanguageVersion4_0); lib = dev->newLibrary(NS::String::string(nb_shaders, NS::UTF8StringEncoding), co, &err); co->release();
    check(lib, std::string("cannot compile the shaders (macOS 26 or newer is required): ") + (err ? err->localizedDescription()->utf8String() : ""));
    auto* rd = MTL::ResidencySetDescriptor::alloc()->init(); rset = dev->newResidencySet(rd, &err); rd->release(); check(rset, "residency set");

    int fd = open(path.c_str(), O_RDONLY); check(fd >= 0, "cannot open " + path); struct stat sb; fstat(fd, &sb);
    auto* map = (char*)mmap(nullptr, sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd); check(map != MAP_FAILED && !memcmp(map, "NBM1", 4), "not an .nbm file");
    base = *(uint32_t*)(map + 4); const json::Value J = json::parse(std::string(map + 12, *(uint32_t*)(map + 8))); const auto& c = J["config"];
    auto u = [&](const char* k) { return (uint32_t)c[k].num(); };
    cfg = {u("hidden"), u("ffn"), u("n_q"), u("n_kv"), u("head_dim"), u("layers"), u("loops"), u("vocab"), u("eos"), u("draft_layers"), u("block"), u("mask_token"), u("sel_rank"), u("sel_k"), (float)c["eps"].num(), c["rope_theta"].num(), {}};
    for (auto& t : c["taps"].arr()) cfg.taps.push_back((uint32_t)t.num());
    check(cfg.n_q == 48 && cfg.n_kv == 8 && cfg.head_dim == 128 && cfg.hidden == 3072 && cfg.block == BLOCK && cfg.taps.size() == 5, "unsupported model shape");
    model = dev->newBuffer(map, (sb.st_size + 16383) / 16384 * 16384, MTL::ResourceStorageModeShared, nullptr); check(model, "cannot map model"); rset->addAllocation(model);
    auto at = [&](const std::string& n) { return base + (size_t)J["tensors"][n]["offset"].num(); };
    auto mat = [&](const std::string& n) { const auto& t = J["tensors"][n + ".W"]; Mat m{model, at(n + ".W"), at(n + ".S"), 0, (uint32_t)t["bits"].num(), (uint32_t)t["I"].num(), (uint32_t)t["O"].num(), (uint32_t)t["R"].num(), 0, n[0] == 'd'};   // f32 accumulators for the drafter, whose inputs are larger; elsewhere sums peak at 11% of half's range
        if (m.bits == 4) m.Z = at(n + ".Z"); m.tiles = m.O / (8 * m.R); return m; };
    auto layer = [&](const std::string& p) { return Layer{mat(p + ".qkv"), mat(p + ".o"), mat(p + ".gu"), mat(p + ".down"), at(p + ".n1"), at(p + ".n2")}; };
    for (uint32_t l = 0; l < cfg.layers; l++) tl.push_back(layer("t" + std::to_string(l)));
    for (uint32_t l = 0; l < cfg.draft_layers; l++) { const std::string p = "d" + std::to_string(l); dl.push_back({layer(p), mat(p + ".attention_conv.proj"), mat(p + ".mlp_conv.proj"), at(p + ".attention_conv.base"), at(p + ".mlp_conv.base"), at(p + ".qnorm"), at(p + ".knorm")}); }
    head = mat("head"); fc = mat("d.fc"); for (const char* n : {"norm", "embed", "head16", "d.hidden_norm", "d.norm", "d.pred", "d.succ", "d.hproj"}) off[n] = at(n);

    cap = (ctx + CTX_ALIGN - 1) / CTX_ALIGN * CTX_ALIGN + CTX_ALIGN; const uint32_t H = cfg.hidden, R = MAX_ROWS; const size_t h2 = 2;
    kv_layer_bytes = (size_t)cfg.n_kv * cap * 128 * h2 * 2;
    kv = alloc(kv_layer_bytes * cfg.layers * cfg.loops); dkv = alloc(kv_layer_bytes * cfg.draft_layers);
    rope = alloc((size_t)(cap + 16) * 64 * 8); auto* r = (float*)rope->contents();
    for (uint32_t p = 0; p < cap + 16; p++) for (int i = 0; i < 64; i++) { const double a = p * std::pow(cfg.rope_theta, -2.0 * i / 128); r[(p * 64 + i) * 2] = (float)std::cos(a); r[(p * 64 + i) * 2 + 1] = (float)std::sin(a); }
    state = alloc(sizeof(State)); ring = alloc(sizeof(Record) * RING); toks = alloc(4 * (R + 16)); memset(state->contents(), 0, sizeof(State));
    h = alloc(R * H * h2); ss = alloc(R * SS_SLOTS * 4); ss2 = alloc(R * SS_SLOTS * 4); q = alloc((size_t)R * 8192 * h2); att = alloc((size_t)std::max(R, VSPLIT * BLOCK) * 6144 * h2); mz = alloc(VSPLIT * BLOCK * 48 * 4);
    const size_t sc_rows = std::max<size_t>((size_t)cap * 48 * 32, std::min<size_t>(32u << 20, (size_t)cap * 48 * R)); sc = alloc(sc_rows * 2); smax = alloc(sc_rows / 32 * 4);
    o = alloc((size_t)R * 6144 * h2); z = alloc((size_t)R * cfg.ffn * h2); x = alloc(R * H * h2); logits = alloc((size_t)BLOCK * cfg.vocab * h2); tmax = alloc((size_t)BLOCK * head.tiles * 4); cands = alloc(sizeof(Cand) * BLOCK * NCAND);
    taps = alloc((size_t)R * H * 5 * h2); dh = alloc(R * H * h2); dx = alloc(R * H * h2); dy = alloc((size_t)R * 8192 * h2); dyn = alloc(BLOCK * 768 * h2); dp = alloc(BLOCK * H * h2); gate = alloc(BLOCK * 256 * 4); dump = nullptr;
    rset->commit(); rset->requestResidency(); queue->addResidencySet(rset); pool->release();
    // Compile the pipelines and fault in the weights now, not during the first prompt.
    const uint32_t warm[33] = {}; const SampleP s{0, 1, 0, 0}; for (uint32_t n : {33u, 1u}) prefill(std::span(warm, n), 0, s); for (Mode m : {Mode::Plain, Mode::Spec}) generate(m, 1, s, [](auto) { return false; });
    memset(state->contents(), 0, sizeof(State));
}
Engine::~Engine() { queue->release(); }

void Engine::mm(Enc& e, const Mat& m, uint32_t rows, int in, int out, MTL::Buffer* X, MTL::Buffer* Y, MTL::Buffer* ssin, size_t norm, MTL::Buffer* ssout, MTL::Buffer* kvb, size_t kvoff, uint32_t tile0, uint32_t ntiles) {
    // Few wide rows (R=2 tiles) need column splitting to fill the GPU when the batch is small; large batches parallelise over rows.
    const int split = rows > BLOCK || out == OUT_HEAD ? 1 : rows == 1 && m.R == 4 ? 4 : 8, tb = rows > BLOCK ? 4 : 1;
    if (rows == 1) e.pipe(pso("qmv_b" + std::to_string(m.bits) + "_r" + std::to_string(m.R), in, out, split));
    else e.pipe(pso(std::string("qmm_") + (m.wide ? "float" : "half") + "_b" + std::to_string(m.bits) + "_r" + std::to_string(m.R) + "_t" + std::to_string(tb), in, out, split));
    e.buf(0, m.b, m.W); e.buf(1, m.b, m.S); e.buf(2, m.b, m.Z); e.buf(3, X); e.buf(4, ssin ? ssin : ss); e.buf(5, model, norm); e.buf(6, Y); e.buf(7, ssout ? ssout : ss2);
    e.buf(8, kvb ? kvb : kv, kvoff); e.buf(9, kvb ? kvb : kv, kvoff + kv_layer_bytes / 2); e.buf(10, rope); e.buf(11, state); const float gain = (X == z ? 1 / Z_SCALE : 1) * (out == OUT_RESID ? H_SCALE : out == OUT_SWIGLU ? Z_SCALE : 1); e.arg(12, MMP{m.I, m.O, rows, tile0, cap, gain});
    e.tgm(0, split * m.R * tb * 32 * 8); e.groups(ntiles ? ntiles : m.tiles, rows == 1 ? 1 : (rows + 8 * tb - 1) / (8 * tb), 1, 32 * split);
}

void Engine::attention(Enc& e, uint32_t rows, MTL::Buffer* kvb, size_t kvoff, bool causal, uint32_t upper) {
    const int mode = rows == 1 ? 0 : rows <= BLOCK ? 1 : 2; const uint32_t groups = mode == 0 ? 8 : mode == 1 ? 16 : 48; const std::string sfx = std::to_string(mode);
    // Decode: the GPU knows the true length, so the split is fixed. Batches: the length is known here and the score buffer bounds the rows per pass.
    const uint32_t tiles = mode == 2 ? (upper + 31) / 32 : cap / 32, ns = mode == 2 ? (tiles + 3) / 4 : NSPLIT, nv = mode == 2 ? 1 : VSPLIT, all = mode == 2 ? (rows + 31) / 32 * 32 : rows;
    const uint32_t step = mode == 2 ? std::clamp<uint32_t>((uint32_t)(sc->length() / (48ull * tiles * 32 * 2)) / 32 * 32, 32, all) : all;
    for (uint32_t r0 = 0; r0 < all; r0 += step) {
        const uint32_t z = mode == 2 ? std::min(step, all - r0) / 32 : 1; const AttnP p{all, cap, ns, nv, causal, rows, r0, tiles, groups}; if (r0) e.barrier();
        e.pipe(pso("attn_score_" + sfx)); e.buf(0, q); e.buf(1, kvb, kvoff); e.buf(2, sc); e.buf(3, smax); e.arg(4, p); e.buf(5, state); e.groups(ns, groups, z, 32); e.barrier();
        e.pipe(pso("attn_value_" + sfx)); e.buf(0, sc); e.buf(1, smax); e.buf(2, kvb, kvoff + kv_layer_bytes / 2); e.buf(3, nv == 1 ? o : att); e.buf(4, mz); e.arg(5, p); e.buf(6, state); e.groups(nv, groups, z * 4, 32);
        if (nv > 1) { e.barrier(); e.pipe(pso("attn_merge")); e.buf(0, att); e.buf(1, mz); e.buf(2, o); e.arg(3, p); e.groups(48, rows, 1, 32); }
    }
}

// Runs `rows` tokens (already embedded in h/ss) through all loops. KV is written at state.pos.
void Engine::target(Enc& e, uint32_t rows, uint32_t upper, bool dump_h) {
    MTL::Buffer* s = ss; uint32_t tap = 0;
    for (uint32_t il = 0; il < cfg.layers * cfg.loops; il++) {
        const Layer& L = tl[il % cfg.layers]; const size_t kvo = kv_layer_bytes * il;
        e.barrier(); mm(e, L.qkv, rows, 1, OUT_QKV, h, q, s, L.n1, nullptr, kv, kvo);
        e.barrier(); attention(e, rows, kv, kvo, true, upper);
        e.barrier(); mm(e, L.o, rows, 0, OUT_RESID, o, h, nullptr, 0, ss, nullptr, 0); s = ss;
        e.barrier(); mm(e, L.gu, rows, 1, OUT_SWIGLU, h, z, s, L.n2, nullptr, nullptr, 0);
        e.barrier(); mm(e, L.down, rows, 0, OUT_RESID, z, h, nullptr, 0, ss, nullptr, 0);
        auto copy = [&](MTL::Buffer* dst, size_t doff, uint32_t stride, uint32_t col) { e.pipe(pso("copy_rows")); e.buf(0, h); e.buf(1, dst, doff); e.arg(2, RowP{rows, cfg.hidden, stride, col, 1}); e.threads(cfg.hidden / 4, rows, 32); };
        if (tap < cfg.taps.size() && cfg.taps[tap] == il) { e.barrier(); copy(taps, 0, cfg.hidden * 5, cfg.hidden * tap++); }
        if (dump_h) { e.barrier(); copy(dump, (size_t)il * MAX_ROWS * cfg.hidden * 2, cfg.hidden, 0); }
        if ((il + 1) % cfg.layers == 0 && il + 1 < cfg.layers * cfg.loops) {   // the final norm is also applied between loops
            e.barrier(); e.pipe(pso("norm_rows")); e.buf(0, h); e.buf(1, model, off["norm"]); e.buf(2, h); e.buf(3, ss); e.arg(4, RowP{rows, cfg.hidden, 1, 0, H_SCALE, H_EPS}); e.tgm(0, 16); e.groups(rows, 1, 1, 128);
        }
    }
}

// hidden -> norm -> 4-bit head -> exact top candidates rescored with the bf16 head.
void Engine::head_topk(Enc& e, uint32_t rows, MTL::Buffer* hidden, size_t norm, float eps, MTL::Buffer* xout) {
    e.barrier(); e.pipe(pso("norm_rows")); e.buf(0, hidden); e.buf(1, model, norm); e.buf(2, xout); e.buf(3, ss2); e.arg(4, RowP{rows, cfg.hidden, 0, 0, 1, eps}); e.tgm(0, 16); e.groups(rows, 1, 1, 128);
    e.barrier(); mm(e, head, rows, 0, OUT_HEAD, xout, logits, nullptr, 0, tmax, nullptr, 0);
    e.barrier(); e.pipe(pso("topk")); e.buf(0, logits); e.buf(1, tmax); e.buf(2, xout); e.buf(3, model, off["head16"]); e.buf(4, cands); e.arg(5, RowP{rows, cfg.vocab, head.tiles, 0, 1});
    e.tgm(0, std::max<size_t>(head.tiles, 4096) * 2); e.tgm(1, 32); e.tgm(2, 16); e.tgm(3, 512); e.tgm(4, NCAND * 4); e.tgm(5, 512); e.tgm(6, 512); e.groups(rows, 1, 1, 128);
}

// Project captured target states into the drafter's KV cache at state.pos.
void Engine::draft_context(Enc& e, uint32_t rows) {
    e.barrier(); mm(e, fc, rows, 0, OUT_PLAIN, taps, dh, nullptr, 0, nullptr, nullptr, 0);
    e.barrier(); e.pipe(pso("norm_rows")); e.buf(0, dh); e.buf(1, model, off["d.hidden_norm"]); e.buf(2, dx); e.buf(3, ss2); e.arg(4, RowP{rows, cfg.hidden, 0, 0, 1, H_EPS}); e.tgm(0, 16); e.groups(rows, 1, 1, 128);
    for (uint32_t l = 0; l < cfg.draft_layers; l++) {
        const auto& L = dl[l]; e.barrier(); mm(e, L.qkv, rows, 0, OUT_QKV_RAW, dx, dy, nullptr, 0, nullptr, nullptr, 0, 192, 64);
        e.barrier(); e.pipe(pso("qk_norm_rope")); e.buf(0, dy); e.buf(1, model, L.qn); e.buf(2, model, L.kn); e.buf(3, q); e.buf(4, dkv, kv_layer_bytes * l); e.buf(5, dkv, kv_layer_bytes * l + kv_layer_bytes / 2); e.buf(6, rope); e.buf(7, state); e.arg(8, RowP{rows, 0, 48, cap, 1}); e.groups(16, rows, 1, 32);
    }
}

// One denoising pass over [anchor, mask x 7], then the candidate selector. Leaves drafts in state.tokens[1..7].
void Engine::draft_block(Enc& e, const SampleP& s) {
    const uint32_t B = BLOCK, H = cfg.hidden;
    e.barrier(); e.pipe(pso("embed")); e.buf(0, state, offsetof(State, tokens)); e.buf(1, model, off["embed"]); e.buf(2, dh); e.buf(3, ss2); e.arg(4, RowP{B, H, 1, cfg.mask_token, DH_SCALE}); e.groups(H / 128, B, 1, 32);
    auto norm = [&](size_t w) { e.barrier(); e.pipe(pso("norm_rows")); e.buf(0, dh); e.buf(1, model, w); e.buf(2, dx); e.buf(3, ss2); e.arg(4, RowP{B, H, 0, 0, 1, DH_EPS}); e.tgm(0, 16); e.groups(B, 1, 1, 128); };
    auto conv = [&](MTL::Buffer* in, size_t w, MTL::Buffer* out, uint32_t side) { e.barrier(); e.pipe(pso("conv")); e.buf(0, in); e.buf(1, dyn); e.buf(2, model, w); e.buf(3, out); e.arg(4, RowP{B, H, side, 0, DH_SCALE}); e.threads(H / 4, B, 32); };
    for (uint32_t l = 0; l < cfg.draft_layers; l++) {
        const auto& L = dl[l]; const size_t kvo = kv_layer_bytes * l;
        norm(L.n1); e.barrier(); mm(e, L.aproj, B, 0, OUT_PLAIN, dx, dyn, nullptr, 0, nullptr, nullptr, 0); conv(dx, L.abase, dp, 0);
        e.barrier(); mm(e, L.qkv, B, 0, OUT_QKV_RAW, dp, dy, nullptr, 0, nullptr, nullptr, 0);
        e.barrier(); e.pipe(pso("qk_norm_rope")); e.buf(0, dy); e.buf(1, model, L.qn); e.buf(2, model, L.kn); e.buf(3, q); e.buf(4, dkv, kvo); e.buf(5, dkv, kvo + kv_layer_bytes / 2); e.buf(6, rope); e.buf(7, state); e.arg(8, RowP{B, 0, 0, cap, 1}); e.groups(64, B, 1, 32);
        e.barrier(); attention(e, B, dkv, kvo, false, 0);
        e.barrier(); mm(e, L.o, B, 0, OUT_PLAIN, o, dx, nullptr, 0, nullptr, nullptr, 0); conv(dx, L.abase, dh, 1);
        norm(L.n2); e.barrier(); mm(e, L.mproj, B, 0, OUT_PLAIN, dx, dyn, nullptr, 0, nullptr, nullptr, 0); conv(dx, L.mbase, dp, 0);
        e.barrier(); mm(e, L.gu, B, 0, OUT_SWIGLU, dp, z, nullptr, 0, nullptr, nullptr, 0);
        e.barrier(); mm(e, L.down, B, 0, OUT_PLAIN, z, dx, nullptr, 0, nullptr, nullptr, 0); conv(dx, L.mbase, dh, 1);
    }
    head_topk(e, B, dh, off["d.norm"], DH_EPS, dx);
    e.pipe(pso("sel_proj")); e.buf(0, dx); e.buf(1, model, off["d.hproj"]); e.buf(2, gate); e.threads(256, B, 32);
    e.barrier(); e.pipe(pso("sel_walk")); e.buf(0, cands); e.buf(1, gate); e.buf(2, model, off["d.pred"]); e.buf(3, model, off["d.succ"]); e.buf(4, state); e.arg(5, s); e.groups(1, 1, 1, 32);
}

uint32_t Engine::prefill(std::span<const uint32_t> t, uint32_t pos, const SampleP& s, double* seconds) {
    check(!t.empty() && pos + t.size() + BLOCK < cap, "prompt does not fit in the context (--ctx)");
    auto* pool = NS::AutoreleasePool::alloc()->init(); auto* st = (State*)state->contents(); st->pos = pos; const double t0 = now(); const uint32_t H = cfg.hidden, slot = st->step % RING;
    for (size_t i = 0; i < t.size(); i += MAX_ROWS) {
        const uint32_t n = (uint32_t)std::min<size_t>(MAX_ROWS, t.size() - i), rows = (n + 31) / 32 * 32; const bool last = i + n == t.size();
        memset(toks->contents(), 0, rows * 4); memcpy(toks->contents(), t.data() + i, n * 4);
        Enc e(queue); e.pipe(pso("embed")); e.buf(0, toks); e.buf(1, model, off["embed"]); e.buf(2, h); e.buf(3, ss); e.arg(4, RowP{rows, H, 0, 0, H_SCALE}); e.groups(H / 128, rows, 1, 32);
        target(e, rows, pos + (uint32_t)i + rows);
        if (last) { e.barrier(); e.pipe(pso("pick_row")); e.buf(0, h); e.buf(1, x); e.arg(2, RowP{1, H, n - 1, 0, 1}); e.threads(H / 4, 1, 32); }
        draft_context(e, rows); e.barrier(); e.pipe(pso("advance")); e.buf(0, state); e.arg(1, RowP{0, 0, n, 0, 0}); e.threads(1, 1, 1);
        if (last) { head_topk(e, 1, x, off["norm"], H_EPS, dx); e.barrier(); e.pipe(pso("first_token")); e.buf(0, cands); e.buf(1, state); e.buf(2, ring); e.arg(3, s); e.groups(1, 1, 1, 32); }
        e.commit(); e.wait();
    }
    if (seconds) *seconds = now() - t0; const uint32_t tok = ((Record*)ring->contents())[slot].tokens[0]; pool->release(); return tok;
}

GenStats Engine::generate(Mode mode, uint32_t max_new, const SampleP& s, const std::function<bool(std::span<const uint32_t>)>& on_tokens) {
    // The GPU owns the decode state, so steps are encoded ahead of time and run back to back; the CPU only drains the ring.
    GenStats g; auto* st = (State*)state->contents(); const uint32_t rows = mode == Mode::Plain ? 1 : BLOCK, H = cfg.hidden; uint32_t step = st->step, pos = st->pos; bool run = true;
    std::deque<std::pair<MTL::CommandBuffer*, uint32_t>> fly; const double t0 = now(); auto* outer = NS::AutoreleasePool::alloc()->init();
    uint32_t enc_step = step;
    while (run || !fly.empty()) {
        while (run && fly.size() < 3 && pos + BLOCK * (fly.size() + 2) < cap) {
            auto* pool = NS::AutoreleasePool::alloc()->init(); Enc e(queue);
            if (mode == Mode::Spec) draft_block(e, s);
            e.barrier(); e.pipe(pso("embed")); e.buf(0, state, offsetof(State, tokens)); e.buf(1, model, off["embed"]); e.buf(2, h); e.buf(3, ss); e.arg(4, RowP{rows, H, 0, 0, H_SCALE}); e.groups(H / 128, rows, 1, 32);
            target(e, rows, 0); head_topk(e, rows, h, off["norm"], H_EPS, x); if (mode == Mode::Spec) draft_context(e, rows);
            e.barrier(); e.pipe(pso("verify")); e.buf(0, cands); e.buf(1, state); e.buf(2, ring); e.arg(3, s); e.arg(4, RowP{0, 0, mode == Mode::Spec ? (uint32_t)BLOCK : 1u, 0, 0}); e.groups(1, 1, 1, 32);
            e.cb->retain(); e.commit(); fly.push_back({e.cb, enc_step++}); pool->release();
        }
        if (fly.empty()) { g.full = true; break; }
        auto [cb, sidx] = fly.front(); fly.pop_front(); cb->waitUntilCompleted(); check(cb->status() == MTL::CommandBufferStatusCompleted, "GPU error during decode"); g.gpu_seconds += cb->GPUEndTime() - cb->GPUStartTime(); cb->release();
        if (!run) continue;
        const Record& r = ((Record*)ring->contents())[sidx % RING]; pos = r.pos + r.n; g.steps++; g.tokens += r.n;
        g.seconds = now() - t0; if (!on_tokens({r.tokens, r.n}) || g.tokens >= max_new) run = false;
    }
    outer->release(); return g;
}

std::vector<std::pair<std::string, double>> Engine::profile(uint32_t rows, uint32_t pos) {
    auto* st = (State*)state->contents(); std::vector<std::pair<std::string, double>> out; const uint32_t NL = cfg.layers * cfg.loops, H = cfg.hidden; const size_t K = kv_layer_bytes;
    auto time = [&](const char* name, auto body) { double best = 1e9; for (int i = 0; i < 5; i++) { st->pos = pos; Enc e(queue); body(e); e.commit(); e.wait(); best = std::min(best, e.cb->GPUEndTime() - e.cb->GPUStartTime()); } out.push_back({name, best * 1e3}); };
    auto each = [&](auto f) { return [&, f](Enc& e) { for (uint32_t i = 0; i < NL; i++) { e.barrier(); f(e, tl[i % cfg.layers], i); } }; };
    time("qkv", each([&](Enc& e, const Layer& L, uint32_t i) { mm(e, L.qkv, rows, 1, OUT_QKV, h, q, ss, L.n1, nullptr, kv, K * i); }));
    time("attn", each([&](Enc& e, const Layer&, uint32_t i) { attention(e, rows, kv, K * i, true, pos + rows); }));
    time("o", each([&](Enc& e, const Layer& L, uint32_t) { mm(e, L.o, rows, 0, OUT_RESID, o, h, nullptr, 0, ss, nullptr, 0); }));
    time("gate_up", each([&](Enc& e, const Layer& L, uint32_t) { mm(e, L.gu, rows, 1, OUT_SWIGLU, h, z, ss, L.n2, nullptr, nullptr, 0); }));
    time("down", each([&](Enc& e, const Layer& L, uint32_t) { mm(e, L.down, rows, 0, OUT_RESID, z, h, nullptr, 0, ss, nullptr, 0); }));
    time("target total", [&](Enc& e) { e.pipe(pso("embed")); e.buf(0, toks); e.buf(1, model, off["embed"]); e.buf(2, h); e.buf(3, ss); e.arg(4, RowP{rows, H, 0, 0, H_SCALE}); e.groups(H / 128, rows, 1, 32); target(e, rows, pos + rows); });
    if (rows <= BLOCK) time("head+topk", [&](Enc& e) { head_topk(e, rows, h, off["norm"], H_EPS, x); });
    time("draft context", [&](Enc& e) { draft_context(e, rows); });
    if (rows == BLOCK) time("draft block", [&](Enc& e) { draft_block(e, SampleP{0, 1, 0, 0}); });
    time("256 empty barriers", [&](Enc& e) { for (int i = 0; i < 256; i++) { e.barrier(); e.pipe(pso("advance")); e.buf(0, state); e.arg(1, RowP{0, 0, 0, 0, 0}); e.threads(1, 1, 1); } });
    return out;
}

std::vector<float> Engine::probe_draft(uint32_t anchor, uint32_t layers, std::vector<uint32_t>& drafts) {
    auto* st = (State*)state->contents(); st->tokens[0] = anchor; const uint32_t keep = cfg.draft_layers; cfg.draft_layers = layers; Enc e(queue); draft_block(e, SampleP{0, 1, 0, 0}); e.commit(); e.wait(); cfg.draft_layers = keep;
    drafts.assign(st->tokens + 1, st->tokens + BLOCK); std::vector<float> r(BLOCK * cfg.hidden); for (size_t i = 0; i < r.size(); i++) r[i] = ((__fp16*)dh->contents())[i] / DH_SCALE; return r;
}

void Engine::trace(std::span<const uint32_t> t, uint32_t M, std::vector<float>* hidden, std::vector<float>* lg, std::vector<Cand>* cd) {
    auto* pool = NS::AutoreleasePool::alloc()->init(); auto* st = (State*)state->contents(); st->pos = 0; const uint32_t H = cfg.hidden, NL = cfg.layers * cfg.loops, T = (uint32_t)t.size();
    if (hidden && !dump) { dump = alloc((size_t)NL * MAX_ROWS * H * 2); rset->commit(); }
    if (hidden) hidden->resize((size_t)NL * T * H); if (lg) lg->resize((size_t)T * cfg.vocab); if (cd) cd->resize(T * NCAND);
    for (uint32_t i = 0; i < T; i += M) {
        const uint32_t n = std::min(M, T - i); memset(toks->contents(), 0, M * 4); memcpy(toks->contents(), t.data() + i, n * 4);
        { Enc e(queue); e.pipe(pso("embed")); e.buf(0, toks); e.buf(1, model, off["embed"]); e.buf(2, h); e.buf(3, ss); e.arg(4, RowP{M, H, 0, 0, H_SCALE}); e.groups(H / 128, M, 1, 32); target(e, M, i + M, hidden != nullptr); e.commit(); e.wait(); }
        if (hidden) for (uint32_t l = 0; l < NL; l++) for (uint32_t m = 0; m < n; m++) { auto* a = (__fp16*)dump->contents() + ((size_t)l * MAX_ROWS + m) * H; for (uint32_t k = 0; k < H; k++) (*hidden)[((size_t)l * T + i + m) * H + k] = a[k] / H_SCALE; }
        if (lg || cd) for (uint32_t m = 0; m < n; m += BLOCK) {
            const uint32_t k = M == 1 ? 1 : BLOCK; Enc e(queue); e.pipe(pso("copy_rows")); e.buf(0, h, (size_t)m * H * 2); e.buf(1, dh); e.arg(2, RowP{k, H, H, 0, 1}); e.threads(H / 4, k, 32); head_topk(e, k, dh, off["norm"], H_EPS, x); e.commit(); e.wait();
            for (uint32_t j = 0; j < k && m + j < n; j++) { if (lg) { auto* a = (__fp16*)logits->contents() + (size_t)j * cfg.vocab; for (uint32_t v = 0; v < cfg.vocab; v++) (*lg)[(size_t)(i + m + j) * cfg.vocab + v] = a[v]; }
                if (cd) memcpy(cd->data() + (i + m + j) * NCAND, (Cand*)cands->contents() + j * NCAND, sizeof(Cand) * NCAND); }
        }
        st->pos += n;
    }
    pool->release();
}
