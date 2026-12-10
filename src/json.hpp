#pragma once
// Minimal JSON reader: enough for the .nbm header and tokenizer.json.
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unordered_map>
#include <memory>
namespace json {
struct Value {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null; double n = 0; std::string s; std::vector<Value> a; std::vector<std::pair<std::string, Value>> o;
    double num() const { if (kind != Num && kind != Bool) throw std::runtime_error("json: number expected"); return n; }
    const std::string& str() const { if (kind != Str) throw std::runtime_error("json: string expected"); return s; }
    const std::vector<Value>& arr() const { return a; }
    const Value* find(const std::string& k) const { for (auto& [x, v] : o) if (x == k) return &v; return nullptr; }
    const Value& operator[](const std::string& k) const { if (auto* v = find(k)) return *v; throw std::runtime_error("json: missing key " + k); }
};
struct Parser {
    const std::string& t; size_t i = 0;
    void ws() { while (i < t.size() && (t[i] == ' ' || t[i] == '\n' || t[i] == '\t' || t[i] == '\r')) i++; }
    static void utf8(std::string& o, uint32_t c) { if (c < 0x80) o += (char)c; else if (c < 0x800) { o += (char)(0xC0 | c >> 6); o += (char)(0x80 | (c & 63)); } else if (c < 0x10000) { o += (char)(0xE0 | c >> 12); o += (char)(0x80 | (c >> 6 & 63)); o += (char)(0x80 | (c & 63)); } else { o += (char)(0xF0 | c >> 18); o += (char)(0x80 | (c >> 12 & 63)); o += (char)(0x80 | (c >> 6 & 63)); o += (char)(0x80 | (c & 63)); } }
    std::string string() {
        std::string r; i++;
        while (t.at(i) != '"') {
            if (t[i] != '\\') { r += t[i++]; continue; }
            char c = t.at(++i); i++;
            if (c == 'u') { uint32_t u = std::stoul(t.substr(i, 4), nullptr, 16); i += 4; if (u >= 0xD800 && u < 0xDC00 && t.at(i) == '\\') { uint32_t v = std::stoul(t.substr(i + 2, 4), nullptr, 16); i += 6; u = 0x10000 + ((u - 0xD800) << 10) + (v - 0xDC00); } utf8(r, u); }
            else r += c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c == 'b' ? '\b' : c == 'f' ? '\f' : c;
        }
        i++; return r;
    }
    Value value() {
        ws(); Value v; char c = t.at(i);
        if (c == '{') { v.kind = Value::Obj; i++; ws(); while (t.at(i) != '}') { ws(); auto k = string(); ws(); i++; v.o.emplace_back(std::move(k), value()); ws(); if (t.at(i) == ',') i++; ws(); } i++; }
        else if (c == '[') { v.kind = Value::Arr; i++; ws(); while (t.at(i) != ']') { v.a.push_back(value()); ws(); if (t.at(i) == ',') i++; ws(); } i++; }
        else if (c == '"') { v.kind = Value::Str; v.s = string(); }
        else if (c == 't') { v.kind = Value::Bool; v.n = 1; i += 4; } else if (c == 'f') { v.kind = Value::Bool; i += 5; } else if (c == 'n') i += 4;
        else { char* e; v.kind = Value::Num; v.n = std::strtod(t.c_str() + i, &e); if (e == t.c_str() + i) throw std::runtime_error("json: bad value"); i = e - t.c_str(); }
        return v;
    }
};
inline Value parse(const std::string& t) { Parser p{t}; return p.value(); }
}
