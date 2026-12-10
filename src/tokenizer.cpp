#include "tokenizer.hpp"
#include "json.hpp"
#include <cstring>
#include <fstream>
#include <queue>

static const std::string SP = "\xE2\x96\x81";   // U+2581

Tokenizer::Tokenizer(const std::string& path) {
    std::ifstream f(path, std::ios::binary); char m[4]; uint32_t base, hl; f.read(m, 4); f.read((char*)&base, 4); f.read((char*)&hl, 4);
    if (!f || memcmp(m, "NBM1", 4)) throw std::runtime_error("cannot read " + path);
    std::string hdr(hl, 0); f.read(hdr.data(), hl); const auto J = json::parse(hdr); const auto& T = J["config"]["tokenizer"]; const auto& X = J["tensors"];
    auto read = [&](const char* n, auto& v) { v.resize((size_t)X[n]["bytes"].num() / sizeof(v[0])); f.seekg(base + (size_t)X[n]["offset"].num()); f.read((char*)v.data(), v.size() * sizeof(v[0])); };
    std::vector<uint32_t> off, mg; std::vector<char> by; read("tok.off", off); read("tok.bytes", by); read("tok.merges", mg);
    const size_t n = off.size() - 1; words_.resize(n); vocab_.reserve(n); for (size_t i = 0; i < n; i++) words_[i].assign(by.data() + off[i], off[i + 1] - off[i]);
    for (size_t i = 0; i < n; i++) if (!words_[i].empty()) vocab_.emplace(words_[i], (uint32_t)i);
    for (auto& [k, v] : T["added"].o) added_[k] = (uint32_t)v.num();
    merges_.reserve(mg.size() / 3); for (size_t i = 0; i < mg.size(); i += 3) merges_.emplace((uint64_t)mg[i] << 32 | mg[i + 1], std::pair{(uint32_t)(i / 3), mg[i + 2]});
    for (int b = 0; b < 256; b++) { char t[8]; snprintf(t, sizeof t, "<0x%02X>", b); byte_[b] = vocab_.at(t); }
}

void Tokenizer::bpe(std::string_view s, std::vector<uint32_t>& out) const {
    struct Sym { uint32_t id; int prev, next; }; std::vector<Sym> y; y.reserve(s.size());
    auto push = [&](uint32_t id) { y.push_back({id, (int)y.size() - 1, (int)y.size() + 1}); };
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = s[i]; size_t n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4; n = std::min(n, s.size() - i);
        if (auto it = vocab_.find(s.substr(i, n)); it != vocab_.end()) push(it->second); else for (size_t k = 0; k < n; k++) push(byte_[(unsigned char)s[i + k]]);
        i += n;
    }
    if (y.empty()) return; y.back().next = -1;
    struct Cand { uint32_t rank; int l; uint32_t a, b, id; bool operator<(const Cand& o) const { return rank != o.rank ? rank > o.rank : l > o.l; } }; std::priority_queue<Cand> pq;
    auto consider = [&](int l) { if (l < 0 || y[l].next < 0) return; const uint32_t a = y[l].id, b = y[y[l].next].id; if (auto it = merges_.find((uint64_t)a << 32 | b); it != merges_.end()) pq.push({it->second.first, l, a, b, it->second.second}); };
    for (int i = 0; i + 1 < (int)y.size(); i++) consider(i);
    constexpr uint32_t DEAD = ~0u;
    while (!pq.empty()) {
        const Cand c = pq.top(); pq.pop(); const int r = y[c.l].id == c.a ? y[c.l].next : -1; if (r < 0 || y[r].id != c.b) continue;
        y[c.l].id = c.id; y[c.l].next = y[r].next; if (y[r].next >= 0) y[y[r].next].prev = c.l; y[r].id = DEAD; consider(y[c.l].prev); consider(c.l);
    }
    for (int i = 0; i >= 0; i = y[i].next) out.push_back(y[i].id);
}

std::vector<uint32_t> Tokenizer::encode(std::string_view t) const {
    std::vector<uint32_t> out; size_t start = 0;
    auto flush = [&](size_t end) {
        if (end == start) return; std::string s; s.reserve(end - start + 8); if (start == 0 && t[0] != ' ' && t.substr(0, 3) != SP) s += SP;
        for (size_t i = start; i < end; i++) if (t[i] == ' ') s += SP; else s += t[i]; bpe(s, out);
    };
    for (size_t i = 0; i < t.size();) {
        const std::pair<const std::string, uint32_t>* hit = nullptr;
        if (t[i] == '<') for (auto& a : added_) if (t.substr(i, a.first.size()) == a.first && (!hit || a.first.size() > hit->first.size())) hit = &a;
        if (hit) { flush(i); out.push_back(hit->second); i += hit->first.size(); start = i; } else i++;
    }
    flush(t.size()); return out;
}

std::string Tokenizer::decode(uint32_t id) const {
    if (id >= words_.size()) return ""; const std::string& w = words_[id];
    if (w.size() == 6 && w.compare(0, 3, "<0x") == 0 && w[5] == '>') return std::string(1, (char)std::stoi(w.substr(3, 2), nullptr, 16));
    std::string r; for (size_t i = 0; i < w.size();) if (w.compare(i, 3, SP) == 0) { r += ' '; i += 3; } else r += w[i++]; return r;
}

static std::string trim(const std::string& s) { const char* ws = " \t\r\n\f\v"; const size_t a = s.find_first_not_of(ws); return a == std::string::npos ? "" : s.substr(a, s.find_last_not_of(ws) - a + 1); }
std::string render_chat(const std::vector<Message>& msgs, bool think) {
    std::string r; size_t i = 0;
    if (!msgs.empty() && msgs[0].role == "system") { r = "<|im_start|>system\n" + msgs[0].content + "<|im_end|>\n"; i = 1; }
    else r = "<|im_start|>system\n你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。<|im_end|>\n";
    for (; i < msgs.size(); i++) {
        std::string c = msgs[i].content;
        if (msgs[i].role == "assistant") { if (const size_t e = c.rfind("</think>"); e != std::string::npos) c = c.substr(e + 8); c = "<think>\n\n</think>\n\n" + trim(c); }
        r += "<|im_start|>" + msgs[i].role + "\n" + c + "<|im_end|>\n";
    }
    return r + "<|im_start|>assistant\n" + (think ? "<think>\n" : "<think>\n\n</think>\n\n");
}
