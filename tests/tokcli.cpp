// Helper for tokenizer_test.py and chat_test.py. stdin: one JSON value per line; stdout: one line per input.
//   "text"                                        -> token ids
//   {"think", "preserve", "tools", "messages"}    -> token ids of the rendered chat
//   {"think", "tools", "parse": [chunk, ...]}     -> JSON list of what the output parser reported
#include "../src/chat.hpp"
#include "../src/tokenizer.hpp"
#include <cstdio>
#include <iostream>
int main(int, char** a) {
    Tokenizer tok(a[1]);
    for (std::string l; std::getline(std::cin, l);) {
        const json::Value v = json::parse(l); std::string text;
        if (l[0] == '{') {
            ChatOptions o; o.think = v["think"].num() != 0; if (auto* p = v.find("preserve")) o.preserve = p->num() != 0; if (auto* t = v.find("tools")) o.tools = t->arr();
            if (auto* chunks = v.find("parse")) {
                std::string r, c, calls; ChatParser p(o); p.on_reasoning = [&](const std::string& t) { r += t; }; p.on_content = [&](const std::string& t) { c += t; };
                p.on_call = [&](const ToolCall& x) { calls += (calls.empty() ? "" : ", ") + std::string("[") + json::quote(x.name) + ", " + json::dump(x.args) + "]"; };
                for (auto& x : chunks->arr()) p.feed(x.str()); p.finish(); printf("[%s, %s, [%s]]\n", json::quote(r).c_str(), json::quote(c).c_str(), calls.c_str()); continue;
            }
            std::vector<Message> m;
            for (auto& x : v["messages"].arr()) { Message y{x["role"].str(), x["content"].str(), {}, {}}; if (auto* t = x.find("reasoning_content")) y.reasoning = t->str(); if (auto* t = x.find("tool_calls")) for (auto& k : t->arr()) y.calls.push_back({k["function"]["name"].str(), k["function"]["arguments"]}); m.push_back(y); }
            text = render_chat(m, o);
        } else text = v.str();
        for (uint32_t t : tok.encode(text)) printf("%u ", t); puts("");
    }
}
