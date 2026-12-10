#include "engine.hpp"
#include "tokenizer.hpp"
#include "chat.hpp"
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <unistd.h>

static volatile std::sig_atomic_t g_stop = 0;
struct Args { std::string cmd = "chat", model, prompt, system; bool think = true, spec = true, padded = false, raw = false, quiet = false; uint32_t ctx = 16384, n = 0; SampleP s{0.6f, 0.95f, 20, 0}; };

static void usage() {
    puts("nanbeige - Metal inference for Nanbeige4.3-3B\n\n"
         "  nanbeige chat                 interactive chat\n"
         "  nanbeige run \"prompt\"         answer once (use - to read the prompt from stdin)\n"
         "  nanbeige bench                prefill/decode benchmark\n"
         "  nanbeige tokenize FILE        print token ids\n\n"
         "  -m, --model PATH     .nbm file (default: ~/.cache/nanbeige/nanbeige4.3-3b.nbm)\n"
         "  -n, --max-tokens N   stop after N tokens\n"
         "  --ctx N              context capacity (default 16384, about 200 KB/token)\n"
         "  --no-think           answer without a reasoning trace\n"
         "  --system TEXT        system prompt\n"
         "  --temp T --top-p P --top-k K --seed S   sampling (default 0.6 / 0.95 / 20; --temp 0 is greedy; top-k is capped at 32)\n"
         "  --no-spec            disable speculative decoding\n"
         "  --raw                run: use the prompt verbatim, without the chat template");
}
static std::string default_model() {
    if (auto* e = getenv("NANBEIGE_MODEL")) return e; const std::string file = "nanbeige4.3-3b.nbm", home = getenv("HOME") ? getenv("HOME") : "";
    const std::string cache = home + "/.cache/nanbeige/" + file; if (const std::string local = "models/" + file; std::filesystem::exists(local)) return local; if (std::filesystem::exists(cache)) return cache;
    throw std::runtime_error("no model found at " + cache + "\nGet it (14 GB download, 5 GB result) with one of:\n  nix run github:phongndo/nanbeige-metal#fetch-model\n  uv run tools/fetch_model.py      (in a checkout of the repository)");
}

int main(int argc, char** argv) try {
    Args a; std::vector<std::string> pos; a.s.seed = (uint32_t)time(nullptr) * 2654435761u;
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i]; auto val = [&] { if (++i >= argc) { usage(); exit(2); } return std::string(argv[i]); };
        if (k == "-m" || k == "--model") a.model = val(); else if (k == "-n" || k == "--max-tokens") a.n = std::stoul(val()); else if (k == "--ctx") a.ctx = std::stoul(val()); else if (k == "--no-think") a.think = false;
        else if (k == "--system") a.system = val(); else if (k == "--temp") a.s.temp = std::stof(val()); else if (k == "--top-p") a.s.top_p = std::stof(val()); else if (k == "--top-k") a.s.top_k = std::min(32ul, std::stoul(val())); else if (k == "--seed") a.s.seed = std::stoul(val());
        else if (k == "--no-spec") a.spec = false; else if (k == "--padded") a.padded = true; else if (k == "--raw") a.raw = true; else if (k == "-q") a.quiet = true; else if (k == "-h" || k == "--help") { usage(); return 0; }
        else if (k.size() > 1 && k[0] == '-') { fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; } else pos.push_back(k);
    }
    if (!pos.empty()) a.cmd = pos[0]; if (a.model.empty()) a.model = default_model();
    Tokenizer tok(a.model);
    if (a.cmd == "tokenize") { std::ifstream f(pos.at(1)); std::stringstream ss; ss << f.rdbuf(); for (uint32_t t : tok.encode(ss.str())) printf("%u\n", t); return 0; }
    if (a.cmd != "chat" && a.cmd != "run" && a.cmd != "bench" && a.cmd != "profile") { usage(); return 2; }
    Engine eng(a.model, a.ctx); const uint32_t eos = eng.config().eos, eot = tok.id("<|endoftext|>"); const Mode mode = a.spec ? Mode::Spec : a.padded ? Mode::Padded : Mode::Plain;
    std::signal(SIGINT, [](int) { if (g_stop) _exit(130); g_stop = 1; });
    ChatOptions co; co.think = a.think;
    std::vector<uint32_t> ctx;   // tokens whose KV entries are valid
    auto whole = [](const std::string& s) {   // length of s without a trailing incomplete UTF-8 character
        for (size_t k = 1; k <= 3 && k <= s.size(); k++) { const unsigned char c = s[s.size() - k]; if ((c & 0xC0) == 0x80) continue; return (c >= 0xF0 ? 4u : c >= 0xE0 ? 3u : c >= 0xC0 ? 2u : 1u) > k ? s.size() - k : s.size(); }
        return s.size(); };

    auto answer = [&](const std::string& text, bool print, GenStats* st, double* pre, size_t* npre) {
        auto ids = tok.encode(text); size_t keep = 0; while (keep < ctx.size() && keep + 1 < ids.size() && ctx[keep] == ids[keep]) keep++;
        double t; uint32_t first = eng.prefill(std::span(ids).subspan(keep), (uint32_t)keep, a.s, &t); if (pre) *pre = t; if (npre) *npre = ids.size() - keep; ctx = ids; std::string out; size_t shown = 0;
        bool done = false; auto emit = [&](uint32_t id) { if (done || g_stop || id == eos || id == eot) { done = true; return; } out += tok.decode(id); const size_t n = whole(out); if (print && n > shown) { fwrite(out.data() + shown, 1, n - shown, stdout); fflush(stdout); shown = n; } };
        emit(first); uint32_t last = first; uint32_t budget = a.n ? a.n : ~0u, made = 1;
        if (!done && made < budget) { auto r = eng.generate(mode, ~0u, a.s, [&](std::span<const uint32_t> t) { for (uint32_t id : t) { if (done) break; ctx.push_back(last); last = id; emit(id); if (++made >= budget) done = true; } return !done; }); if (st) *st = r; }
        out.resize(whole(out)); return out; };

    auto full = [&](const GenStats& g) { if (g.full) fprintf(stderr, "\n[stopped: the %u-token context is full; raise it with --ctx%s]\n", eng.capacity(), a.cmd == "chat" ? " or start over with /reset" : ""); };

    if (a.cmd == "profile") { for (uint32_t r : {1u, 8u, 512u}) { printf("rows=%u, context=%u\n", r, a.n ? a.n : 512); for (auto& [n, ms] : eng.profile(r, a.n ? a.n : 512)) printf("  %-20s %8.3f ms\n", n.c_str(), ms); } return 0; }
    if (a.cmd == "bench") {
        struct P { const char* name; const char* text; };
        const P ps[] = {{"code", "Write a Python class implementing an LRU cache with get and put in O(1), using a doubly linked list and a dict. Include type hints and a short usage example."},
                        {"math", "A train leaves city A at 60 km/h. Two hours later a second train leaves city A on the same track at 90 km/h. How long after the second train leaves does it catch the first, and how far from A are they? Show the steps."},
                        {"chat", "Explain why the sky is blue to a curious twelve year old, then suggest a simple home experiment that demonstrates it."}};
        std::vector<uint32_t> fill; for (uint32_t i = 0; i < 4096; i++) fill.push_back(1000 + (i * 7919) % 150000);
        for (uint32_t n : {128u, 512u, 2048u}) { double t, best = 1e9; for (int i = 0; i < 4; i++) { eng.prefill(std::span(fill).first(n), 0, a.s, &t); best = std::min(best, t); } printf("prefill %5u tokens  %7.0f tok/s\n", n, n / best); }
        ctx.clear(); if (!a.n) a.n = 512; co.think = false;
        for (auto& p : ps) for (Mode m : {Mode::Plain, Mode::Spec}) { GenStats g; const std::string text = render_chat({{"user", p.text}}, co); auto ids = tok.encode(text); uint32_t first = eng.prefill(ids, 0, a.s); (void)first;
            g = eng.generate(m, a.n, a.s, [&](auto) { return true; }); printf("%-5s %-12s %6.1f tok/s   %.2f tokens/step   %.2f ms/step (gpu %.2f)\n", p.name, m == Mode::Spec ? "speculative" : "plain", g.tokens / g.seconds, (double)g.tokens / g.steps, 1e3 * g.seconds / g.steps, 1e3 * g.gpu_seconds / g.steps); }
        return 0;
    }
    if (a.cmd == "run") {
        std::string p = pos.size() > 1 ? pos[1] : "-"; if (p == "-") { std::stringstream ss; ss << std::cin.rdbuf(); p = ss.str(); }
        std::vector<Message> m; if (!a.system.empty()) m.push_back({"system", a.system}); m.push_back({"user", p}); GenStats g; double t = 0; size_t np = 0;
        answer(a.raw ? p : render_chat(m, co), true, &g, &t, &np); puts(""); full(g);
        if (!a.quiet) fprintf(stderr, "\n[%zu prompt tokens at %.0f tok/s, %u tokens at %.1f tok/s, %.2f tokens/step]\n", np, np / t, g.tokens, g.tokens / std::max(g.seconds, 1e-9), (double)g.tokens / std::max(1u, g.steps)); return 0;
    }
    std::vector<Message> m; if (!a.system.empty()) m.push_back({"system", a.system}); const bool tty = isatty(0);
    if (tty) puts("Nanbeige4.3-3B. /reset clears the conversation, Ctrl-C interrupts an answer, Ctrl-D quits.");
    for (std::string line;;) {
        if (tty) { printf("\n\033[1m> \033[0m"); fflush(stdout); } if (!std::getline(std::cin, line)) break; if (line.empty()) continue;
        if (line == "/reset") { m.clear(); if (!a.system.empty()) m.push_back({"system", a.system}); ctx.clear(); continue; }
        m.push_back({"user", line}); GenStats g; double t = 0; size_t np = 0; g_stop = 0; std::string out;
        try { out = answer(render_chat(m, co), true, &g, &t, &np); } catch (const std::exception& e) { fprintf(stderr, "error: %s. Use /reset to clear the conversation.\n", e.what()); m.pop_back(); continue; }
        m.push_back({"assistant", a.think ? "<think>\n" + out : out}); full(g);
        fprintf(stderr, "\n\033[2m[%zu prompt tokens at %.0f tok/s, %u tokens at %.1f tok/s, %.2f tokens/step]\033[0m\n", np, np / t, g.tokens, g.tokens / std::max(g.seconds, 1e-9), (double)g.tokens / std::max(1u, g.steps));
    }
    return 0;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
