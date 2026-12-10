#include "chat.hpp"

static const char* WS = " \t\r\n\f\v";
static std::string rtrim(const std::string& s) { const size_t e = s.find_last_not_of(WS); return e == std::string::npos ? "" : s.substr(0, e + 1); }
static std::string trim(const std::string& s) { const size_t a = s.find_first_not_of(WS); return a == std::string::npos ? "" : rtrim(s.substr(a)); }

std::string render_chat(const std::vector<Message>& msgs, const ChatOptions& opt) {
    std::string r = "<|im_start|>system\n"; const bool sys = !msgs.empty() && msgs[0].role == "system";
    if (opt.tools.empty()) r += (sys ? msgs[0].content : "你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。") + "<|im_end|>\n";
    else {
        r += sys ? msgs[0].content + "\n\n"
                 : "你是一位工具函数调用专家，你会得到一个问题和一组可能的工具函数。根据问题，你需要进行一个或多个函数/工具调用以实现目的，请尽量尝试探索通过工具解决问题。\n如果没有一个函数可以使用，请直接使用自然语言回复用户。\n"
                   "如果给定的问题缺少函数所需的参数，请使用自然语言进行提问，向用户询问必要信息。\n如果调用结果已经足够回答用户问题，请对历史结果进行总结，使用自然语言回复用户。";
        r += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
        for (auto& t : opt.tools) r += "\n" + json::dump(t);
        r += "\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
             "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call><|im_end|>\n";
    }
    size_t last_query = msgs.empty() ? 0 : msgs.size() - 1;
    for (size_t i = msgs.size(); i-- > 0;) if (msgs[i].role == "user" && !(msgs[i].content.starts_with("<tool_response>") && msgs[i].content.ends_with("</tool_response>"))) { last_query = i; break; }
    for (size_t i = sys; i < msgs.size(); i++) {
        const Message& m = msgs[i];
        if (m.role == "system") throw std::runtime_error("the system message must come first");
        if (m.role == "assistant") {
            std::string c = m.content, th = m.reasoning.value_or("");
            if (const size_t e = c.find("</think>"); !m.reasoning && e != std::string::npos) { th = c.substr(0, e); if (const size_t b = th.rfind("<think>"); b != std::string::npos) th = th.substr(b + 7); c = c.substr(c.rfind("</think>") + 8); }
            c = trim(c); r += "<|im_start|>assistant\n<think>\n" + (!opt.preserve && i < last_query ? "" : trim(th)) + "\n</think>\n\n" + c;
            for (size_t k = 0; k < m.calls.size(); k++) {
                r += (k ? "\n" : c.empty() ? "" : "\n\n") + std::string("<tool_call>\n<function=") + m.calls[k].name + ">\n";
                for (auto& [name, v] : m.calls[k].args.o) r += "<parameter=" + name + ">\n" + (v.kind == json::Value::Str ? v.s : json::dump(v)) + "\n</parameter>\n";
                r += "</function>\n</tool_call>";
            }
            r += "<|im_end|>\n";
        } else if (m.role == "tool") {
            if (i > 0 && msgs[i - 1].role != "tool") r += "<|im_start|>user";
            r += "\n<tool_response>\n" + m.content + "\n</tool_response>"; if (i + 1 == msgs.size() || msgs[i + 1].role != "tool") r += "<|im_end|>\n";
        } else r += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
    }
    return r + "<|im_start|>assistant\n" + (opt.think ? "<think>\n" : "<think>\n\n</think>\n\n");
}

// Sends the first n bytes of the buffer on. Whitespace around the text is dropped: before it until something is shown, after it at the end.
void ChatParser::emit(size_t n, bool end) {
    std::string t = buf_.substr(0, n); size_t keep = n;
    if (skip_space_) { const size_t a = t.find_first_not_of(WS); t = a == std::string::npos ? "" : t.substr(a); if (!t.empty()) skip_space_ = false; }
    const std::string shown = rtrim(t); if (!end) keep = n - (t.size() - shown.size());   // trailing space waits for what follows
    buf_.erase(0, keep); if (!shown.empty()) (state_ == Reason ? on_reasoning : on_content)(shown);
}

void ChatParser::feed(const std::string& text) {
    buf_ += text;
    for (;;) {
        if (state_ == Call) {
            const size_t e = buf_.find("</tool_call>"); if (e == std::string::npos) return;
            ToolCall c; if (parse_call(buf_.substr(0, e), c)) on_call(c); else on_content("<tool_call>" + buf_.substr(0, e + 12)); buf_.erase(0, e + 12); state_ = Content; skip_space_ = true; continue;
        }
        const std::string tag = state_ == Reason ? "</think>" : "<tool_call>"; const bool look = state_ == Reason || !opt_.tools.empty();
        if (const size_t e = look ? buf_.find(tag) : std::string::npos; e != std::string::npos) { emit(e, true); buf_.erase(0, tag.size()); state_ = state_ == Reason ? Content : Call; skip_space_ = true; continue; }
        size_t hold = look ? std::min(tag.size() - 1, buf_.size()) : 0; while (hold && !tag.starts_with(std::string_view(buf_).substr(buf_.size() - hold))) hold--;
        emit(buf_.size() - hold, false); return;
    }
}

void ChatParser::finish() {
    if (state_ == Call) { ToolCall c; if (buf_.find("</function>") != std::string::npos && parse_call(buf_, c)) { on_call(c); buf_.clear(); return; } buf_ = "<tool_call>" + buf_; state_ = Content; }
    emit(buf_.size(), true);
}

// Whether a parameter's schema allows a string; anything else is decoded as JSON.
static bool takes_string(const json::Value& schema) {
    if (auto* t = schema.find("type")) { if (t->kind == json::Value::Str) return t->s == "string"; for (auto& x : t->a) if (x.s == "string") return true; return false; }
    for (const char* k : {"anyOf", "oneOf"}) if (auto* u = schema.find(k)) { for (auto& x : u->a) if (takes_string(x)) return true; return false; }
    return true;
}

bool ChatParser::parse_call(const std::string& b, ToolCall& c) const {
    c.args.kind = json::Value::Obj;
    size_t p = b.find("<function=");
    if (p == std::string::npos) {   // the model's alternative JSON form
        try { const json::Value v = json::parse(b); c.name = v["name"].str(); if (auto* a = v.find("arguments")) c.args = *a; return c.args.kind == json::Value::Obj; } catch (const std::exception&) { return false; }
    }
    const size_t ne = b.find('>', p); if (ne == std::string::npos) return false; c.name = trim(b.substr(p + 10, ne - p - 10)); p = ne + 1;
    const json::Value* props = nullptr;
    for (auto& t : opt_.tools) if (auto* f = t.find("function")) if (auto* n = f->find("name"); n && n->s == c.name) if (auto* ps = f->find("parameters")) props = ps->find("properties");
    while ((p = b.find("<parameter=", p)) != std::string::npos) {
        const size_t ke = b.find('>', p); if (ke == std::string::npos) return false; const std::string key = trim(b.substr(p + 11, ke - p - 11)); size_t v0 = ke + 1; if (b[v0] == '\n') v0++;
        size_t v1 = b.find("\n</parameter>", v0 - 1); if (v1 == std::string::npos) v1 = b.find("</parameter>", v0); if (v1 == std::string::npos) return false;
        json::Value v; v.kind = json::Value::Str; v.s = v1 > v0 ? b.substr(v0, v1 - v0) : "";
        if (const json::Value* schema = props ? props->find(key) : nullptr; schema && !takes_string(*schema)) {
            const std::string raw = trim(v.s);
            if (raw == "True" || raw == "False") { v.kind = json::Value::Bool; v.n = raw == "True"; v.s.clear(); }
            else try { json::Parser q{raw}; json::Value x = q.value(); q.ws(); if (q.i == raw.size()) v = x; } catch (const std::exception&) {}
        }
        c.args.o.emplace_back(key, v); p = b.find("</parameter>", v1); p = p == std::string::npos ? b.size() : p + 12;
    }
    return !c.name.empty();
}
