#pragma once
// Minimal JSON reader and writer: the .nbm header and the HTTP API.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unordered_map>
#include <memory>
namespace json {
struct Value {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null; double n = 0; std::string s;   // s also keeps a number's original spelling
    std::vector<Value> a; std::vector<std::pair<std::string, Value>> o;
    double num() const { if (kind != Num && kind != Bool) throw std::runtime_error("json: number expected"); return n; }
    const std::string& str() const { if (kind != Str) throw std::runtime_error("json: string expected"); return s; }
    const std::vector<Value>& arr() const { return a; }
    const Value* find(const std::string& k) const { for (auto& [x, v] : o) if (x == k) return &v; return nullptr; }
    const Value& operator[](const std::string& k) const { if (auto* v = find(k)) return *v; throw std::runtime_error("json: missing key " + k); }
};
struct Parser {
    const std::string& t; size_t i = 0; int depth = 0;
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
        ws(); Value v; char c = t.at(i); if (++depth > 200) throw std::runtime_error("json: nested too deeply");
        if (c == '{') { v.kind = Value::Obj; i++; ws(); while (t.at(i) != '}') { ws(); auto k = string(); ws(); i++; v.o.emplace_back(std::move(k), value()); ws(); if (t.at(i) == ',') i++; ws(); } i++; }
        else if (c == '[') { v.kind = Value::Arr; i++; ws(); while (t.at(i) != ']') { v.a.push_back(value()); ws(); if (t.at(i) == ',') i++; ws(); } i++; }
        else if (c == '"') { v.kind = Value::Str; v.s = string(); }
        else if (c == 't') { v.kind = Value::Bool; v.n = 1; i += 4; } else if (c == 'f') { v.kind = Value::Bool; i += 5; } else if (c == 'n') i += 4;
        else { char* e; v.kind = Value::Num; v.n = std::strtod(t.c_str() + i, &e); if (e == t.c_str() + i) throw std::runtime_error("json: bad value"); v.s = t.substr(i, e - t.c_str() - i); i = e - t.c_str(); }
        depth--; return v;
    }
};
inline Value parse(const std::string& t) { Parser p{t}; return p.value(); }
// Same text as Python's json.dumps(v, ensure_ascii=False), which the chat template uses.
inline void quote(std::string& r, const std::string& s) {
    r += '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { r += '\\'; r += (char)c; } else if (c == '\n') r += "\\n"; else if (c == '\t') r += "\\t"; else if (c == '\r') r += "\\r"; else if (c == '\b') r += "\\b"; else if (c == '\f') r += "\\f";
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); r += b; } else r += (char)c;
    }
    r += '"';
}
inline std::string quote(const std::string& s) { std::string r; quote(r, s); return r; }
inline void dump(std::string& r, const Value& v) {
    if (v.kind == Value::Null) r += "null"; else if (v.kind == Value::Bool) r += v.n ? "true" : "false"; else if (v.kind == Value::Num) r += v.s; else if (v.kind == Value::Str) quote(r, v.s);
    else if (v.kind == Value::Arr) { r += '['; for (size_t i = 0; i < v.a.size(); i++) { if (i) r += ", "; dump(r, v.a[i]); } r += ']'; }
    else { r += '{'; for (size_t i = 0; i < v.o.size(); i++) { if (i) r += ", "; quote(r, v.o[i].first); r += ": "; dump(r, v.o[i].second); } r += '}'; }
}
inline std::string dump(const Value& v) { std::string r; dump(r, v); return r; }
}
