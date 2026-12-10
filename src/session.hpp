#pragma once
#include "engine.hpp"
#include "tokenizer.hpp"
#include <algorithm>

// One conversation's worth of context. Prompts that extend (or share a prefix with) the previous one only process the new part.
class Session {
public:
    struct Stats { size_t prompt = 0, cached = 0, generated = 0; double prompt_seconds = 0; GenStats gen; bool length = false; };   // length: stopped by the budget or a full context
    Session(Engine& e, const Tokenizer& t) : eng_(e), stop_{e.config().eos, t.id("<|endoftext|>")} {}
    void reset() { ctx_.clear(); }
    bool fits(size_t prompt) const { return prompt + BLOCK < eng_.capacity(); }

    // Calls on_token for each new token (the end-of-turn token is not reported) until it returns false, the model stops or `budget` is reached.
    Stats run(const std::vector<uint32_t>& ids, Mode mode, const SampleP& s, size_t budget, const std::function<bool(uint32_t)>& on_token) {
        Stats st; size_t keep = 0; while (keep < ctx_.size() && keep + 1 < ids.size() && ctx_[keep] == ids[keep]) keep++;
        st.prompt = ids.size(); st.cached = keep; ctx_.resize(keep);   // from here on only `keep` entries are known to be valid
        uint32_t last = eng_.prefill(std::span(ids).subspan(keep), (uint32_t)keep, s, &st.prompt_seconds); ctx_ = ids; bool done = false;
        auto take = [&](uint32_t id) { if (id == stop_[0] || id == stop_[1]) { done = true; return; } st.generated++; if (!on_token(id)) done = true; else if (st.generated >= budget) done = st.length = true; };
        take(last); if (done) return st;
        st.gen = eng_.generate(mode, ~0u, s, [&](std::span<const uint32_t> t) { for (uint32_t id : t) { if (done) break; ctx_.push_back(last); last = id; take(id); } return !done; });
        st.length |= st.gen.full; return st;
    }
private:
    Engine& eng_; uint32_t stop_[2]; std::vector<uint32_t> ctx_;   // tokens whose KV entries are valid
};

// Length of s without a trailing incomplete UTF-8 character.
inline size_t whole_utf8(const std::string& s) {
    for (size_t k = 1; k <= 3 && k <= s.size(); k++) { const unsigned char c = s[s.size() - k]; if ((c & 0xC0) == 0x80) continue; return (c >= 0xF0 ? 4u : c >= 0xE0 ? 3u : c >= 0xC0 ? 2u : 1u) > k ? s.size() - k : s.size(); }
    return s.size();
}
