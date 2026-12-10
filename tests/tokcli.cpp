// Helper for tokenizer_test.py. stdin: one JSON value per line, either "text" or {"think":bool,"messages":[{role,content}]}.
// stdout: one line of token ids per input line.
#include "../src/json.hpp"
#include "../src/tokenizer.hpp"
#include <cstdio>
#include <iostream>
int main(int, char** a) {
    Tokenizer tok(a[1]);
    for (std::string l; std::getline(std::cin, l);) {
        const json::Value v = json::parse(l); std::string text;
        if (l[0] == '{') { std::vector<Message> m; for (auto& x : v["messages"].arr()) m.push_back({x["role"].str(), x["content"].str()}); text = render_chat(m, v["think"].num() != 0); } else text = v.str();
        std::string back; for (uint32_t t : tok.encode(text)) printf("%u ", t); puts("");
    }
}
