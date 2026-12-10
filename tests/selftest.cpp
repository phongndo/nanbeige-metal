// Self-consistency checks, plus a comparison with reference activations from tools/oracle.py if those are given.
// usage: selftest model.nbm [ORACLE_INT4_DIR ORACLE_BF16_DIR]
#include "../src/engine.hpp"
#include <cmath>
#include <cstring>
#include <cstdio>
#include <fstream>
template <class T> std::vector<T> load(const std::string& p) { std::ifstream f(p, std::ios::binary | std::ios::ate); if (!f) { printf("missing %s\n", p.c_str()); exit(1); } std::vector<T> v(f.tellg() / sizeof(T)); f.seekg(0); f.read((char*)v.data(), v.size() * sizeof(T)); return v; }
static bool consistency(Engine& e) {
    bool ok = true; auto report = [&](const char* what, bool pass) { printf("%-72s %s\n", what, pass ? "ok" : "FAILED"); ok &= pass; };
    std::vector<uint32_t> t; for (uint32_t i = 0; i < 1500; i++) t.push_back(1000 + (i * 7919) % 150000); const std::span<const uint32_t> all(t);
    for (uint32_t M : {1u, 8u, 256u}) {   // same input, same bits (catches missing barriers and order-dependent atomics)
        std::vector<float> h0, l0; std::vector<Cand> c0; bool same = true; const auto in = all.first(256); e.trace(in, M, &h0, &l0, &c0);
        for (int r = 0; r < 3; r++) { std::vector<float> h, l; std::vector<Cand> cd; e.trace(in, M, &h, &l, &cd); same &= h == h0 && l == l0 && !memcmp(cd.data(), c0.data(), cd.size() * sizeof(Cand)); }
        report(("bitwise repeatable, " + std::to_string(M) + " rows per step").c_str(), same);
    }
    auto gen = [&](Mode m, const SampleP& s, std::span<const uint32_t> p, uint32_t reuse, uint32_t n) { std::vector<uint32_t> o{e.prefill(p.subspan(reuse), reuse, s)}; e.generate(m, n, s, [&](auto v) { o.insert(o.end(), v.begin(), v.end()); return o.size() < n; }); o.resize(n); return o; };
    for (size_t len : {1, 7, 31, 32, 33, 511, 512, 513, 1500}) for (float temp : {0.0f, 0.9f}) {   // speculation must not change the output
        const SampleP s{temp, 0.95f, 20, 42}; auto p = all.first(len); char b[96]; snprintf(b, sizeof b, "speculative == sequential, prompt %zu, temp %.1f", len, temp); report(b, gen(Mode::Spec, s, p, 0, 160) == gen(Mode::Padded, s, p, 0, 160));
    }
    return ok;
}
int main(int c, char** a) {
    if (c < 2) return 2; Engine e(a[1], 4096); bool ok = consistency(e); if (c < 4) { puts(ok ? "OK" : "FAILED"); return !ok; }
    const std::string o4 = a[2], o16 = a[3]; const uint32_t H = 3072, V = e.config().vocab;
    {   // per-layer hidden states on the short prompt, through each kernel family
        auto ids = load<uint32_t>(o4 + "/short/ids.i32"); auto ref = load<float>(o4 + "/short/hidden.f32"); const size_t T = ids.size();
        auto slot = [](int il) { return 1 + il + (il >= 22); };   // oracle order: embed, 22 layers, norm, 22 layers, norm
        for (uint32_t M : {1u, 8u, 48u}) {
            std::vector<float> h; std::vector<Cand> cd; e.trace(ids, M, &h, nullptr, &cd); printf("M=%-3u rel.err by layer:", M); double worst = 0;
            for (int il = 0; il < 44; il++) { double worst_row = 0; for (size_t t = 0; t < T; t++) { double d = 0, n = 0; for (uint32_t k = 0; k < H; k++) { double r = ref[(slot(il) * T + t) * H + k], x = h[(il * T + t) * H + k]; d += (r - x) * (r - x); n += r * r; } worst_row = std::max(worst_row, std::sqrt(d / n)); }
                if (il % 6 == 0 || il == 43 || il == 22) printf(" %d:%.4f", il, worst_row); worst = std::max(worst, worst_row); }
            auto lr = load<__fp16>(o4 + "/short/logits.f16"); int agree = 0; for (size_t t = 0; t < T; t++) { size_t b = 0; for (uint32_t v = 0; v < V; v++) if (lr[t * V + v] > lr[t * V + b]) b = v; agree += b == cd[t * NCAND].tok; }
            printf("  | worst %.4f  top1 vs oracle %d/%zu\n", worst, agree, T); ok &= worst < 0.02;
        }
    }
    for (const char* t : {"code", "prose"}) {   // distribution distance on longer texts
        auto ids = load<uint32_t>(o4 + "/" + t + "/ids.i32"); auto r4 = load<__fp16>(o4 + "/" + t + "/logits.f16"), r16 = load<__fp16>(o16 + "/" + t + "/logits.f16"); const size_t T = ids.size();
        for (uint32_t M : {512u, 8u, 1u}) {
            if (M == 1) { ids.resize(256); } const size_t n = ids.size(); std::vector<float> lg; std::vector<Cand> cd; e.trace(ids, M, nullptr, &lg, &cd);
            auto kl = [&](const std::vector<__fp16>& r, int& top, int& topc) { double s = 0; top = topc = 0; for (size_t i = 0; i < n; i++) { const __fp16* p = &r[i * V]; const float* q = &lg[i * V]; double mp = -1e9, mq = -1e9; size_t bp = 0, bq = 0; for (uint32_t v = 0; v < V; v++) { if (p[v] > mp) mp = p[v], bp = v; if (q[v] > mq) mq = q[v], bq = v; }
                double zp = 0, zq = 0, k = 0; for (uint32_t v = 0; v < V; v++) { double a = std::exp(p[v] - mp); zp += a; zq += std::exp(q[v] - mq); k += a * ((p[v] - mp) - (q[v] - mq)); } s += k / zp - std::log(zp) + std::log(zq); top += bp == bq; topc += bp == cd[i * NCAND].tok; } return s / n; };
            int t4, c4, t16, c16; double k4 = kl(r4, t4, c4), k16 = kl(r16, t16, c16);
            printf("%-5s M=%-3u vs INT4 oracle: KL(4-bit head) %.4f top1 %.3f, rescored top1 %.3f | vs bf16: KL %.4f top1 %.3f, rescored %.3f\n", t, M, k4, t4 / double(n), c4 / double(n), k16, t16 / double(n), c16 / double(n)); ok &= c4 > 0.97 * n;
        }
    }
    puts(ok ? "OK" : "FAILED"); return !ok;
}
