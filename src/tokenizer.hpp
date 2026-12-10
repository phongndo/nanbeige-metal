#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// SentencePiece-style BPE with byte fallback, matching the model's tokenizer.json (Metaspace, prepend "first", no splitting).
class Tokenizer {
public:
    explicit Tokenizer(const std::string& nbm_path);
    std::vector<uint32_t> encode(std::string_view text) const;   // recognises <|im_start|>, <think>, ... in the text
    std::string decode(uint32_t id) const;                       // raw bytes; may be a partial UTF-8 sequence
    uint32_t id(const std::string& added) const { return added_.at(added); }
private:
    void bpe(std::string_view seg, std::vector<uint32_t>& out) const;
    std::vector<std::string> words_; std::unordered_map<std::string_view, uint32_t> vocab_; std::unordered_map<std::string, uint32_t> added_;
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> merges_; uint32_t byte_[256];
};

struct Message { std::string role, content; };
// Renders the model's chat template (no-tools path). Reasoning in earlier assistant turns is dropped, as the model card advises for chat.
std::string render_chat(const std::vector<Message>& msgs, bool think);
