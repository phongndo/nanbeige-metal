#pragma once
#include "json.hpp"
#include <functional>
#include <optional>
#include <string>
#include <vector>

struct ToolCall { std::string name; json::Value args; };
struct Message { std::string role, content; std::optional<std::string> reasoning; std::vector<ToolCall> calls; };
struct ChatOptions {
    bool think = true;                  // let the model reason before it answers
    bool preserve = false;              // keep the reasoning of turns before the last question (advised for tool use, not for chat)
    std::vector<json::Value> tools;     // OpenAI-style tool definitions
};
// Renders the model's chat template, with tool calls in its recommended XML format.
std::string render_chat(const std::vector<Message>& msgs, const ChatOptions& opt);

// Splits generated text into reasoning, answer and tool calls while it streams. Text that might be the start of a tag is held back.
class ChatParser {
public:
    std::function<void(const std::string&)> on_reasoning, on_content;
    std::function<void(const ToolCall&)> on_call;
    ChatParser(const ChatOptions& opt) : opt_(opt), state_(opt.think ? Reason : Content) {}
    void feed(const std::string& text);
    void finish();
private:
    enum State { Reason, Content, Call };
    void emit(size_t n, bool end);
    bool parse_call(const std::string& body, ToolCall& c) const;
    const ChatOptions& opt_; State state_; std::string buf_; bool skip_space_ = true;
};
