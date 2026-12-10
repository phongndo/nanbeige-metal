#include "server.hpp"
#include "chat.hpp"
#include <arpa/inet.h>
#include <csignal>
#include <cstring>
#include <ctime>
#include <mutex>
#include <netdb.h>
#include <random>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>

static const char* MODEL = "nanbeige4.3-3b";
static constexpr size_t MAX_BODY = 64u << 20;
struct HttpError { int code; std::string type, message; };
struct Request { std::string method, path, body; std::unordered_map<std::string, std::string> headers; };

static bool send_all(int fd, const std::string& s) {
    for (size_t i = 0; i < s.size();) { const ssize_t n = send(fd, s.data() + i, s.size() - i, 0); if (n <= 0) return false; i += n; } return true;
}
static void respond(int fd, int code, const std::string& body) {
    const char* text = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 401 ? "Unauthorized" : code == 403 ? "Forbidden" : code == 404 ? "Not Found" : code == 411 ? "Length Required" : code == 413 ? "Content Too Large" : "Internal Server Error";
    send_all(fd, "HTTP/1.1 " + std::to_string(code) + " " + text + "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
}

static bool read_request(int fd, Request& r) {
    std::string in; char b[65536]; size_t end;
    while ((end = in.find("\r\n\r\n")) == std::string::npos) { const ssize_t n = recv(fd, b, sizeof b, 0); if (n <= 0 || in.size() > 65536) return false; in.append(b, n); }
    size_t p = in.find("\r\n"); const std::string line = in.substr(0, p); const size_t a = line.find(' '), c = line.find(' ', a + 1); if (a == std::string::npos || c == std::string::npos) return false;
    r.method = line.substr(0, a); r.path = line.substr(a + 1, c - a - 1); r.path = r.path.substr(0, r.path.find('?'));
    while (p < end) { const size_t s = p + 2; p = in.find("\r\n", s); const std::string h = in.substr(s, p - s); const size_t k = h.find(':'); if (k == std::string::npos) continue;
        std::string name = h.substr(0, k); for (char& x : name) x = (char)tolower(x); const size_t v = h.find_first_not_of(' ', k + 1); r.headers[name] = v == std::string::npos ? "" : h.substr(v); }
    r.body = in.substr(end + 4); if (r.headers.count("transfer-encoding")) throw HttpError{411, "invalid_request_error", "send a Content-Length instead of a chunked body"};
    const auto cl = r.headers.find("content-length"); const size_t len = cl == r.headers.end() ? 0 : std::strtoull(cl->second.c_str(), nullptr, 10); if (len > MAX_BODY) throw HttpError{413, "invalid_request_error", "request body too large"};
    if (const auto ex = r.headers.find("expect"); ex != r.headers.end() && r.body.size() < len) send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    while (r.body.size() < len) { const ssize_t n = recv(fd, b, std::min(sizeof b, len - r.body.size()), 0); if (n <= 0) return false; r.body.append(b, n); }
    return true;
}

// A web page could otherwise use the server through the visitor's browser.
static bool local_origin(const std::string& o) { for (const char* h : {"http://localhost", "http://127.0.0.1", "https://localhost"}) if (o.starts_with(h) && (o.size() == strlen(h) || o[strlen(h)] == ':')) return true; return false; }

static std::string text_of(const json::Value& c) {   // a string, or a list of parts
    if (c.kind == json::Value::Str) return c.s; std::string r;
    for (auto& x : c.a) { if (x.kind == json::Value::Str) { r += x.s; continue; } auto* t = x.find("type"); const std::string k = t && t->kind == json::Value::Str ? t->s : "";
        if (auto* s = x.find("text"); k == "text" && s) r += s->str(); else if (!k.empty()) r += "<reminder>You are unable to process this " + k.substr(0, k.find('_')) + " because you don't have multi-modal input ability. Try different methods.</reminder>"; }
    return r;
}

static std::vector<Message> messages_of(const json::Value& list) {
    std::vector<Message> out;
    for (auto& v : list.arr()) {
        Message m; m.role = v["role"].str(); if (auto* c = v.find("content")) m.content = text_of(*c); if (m.role == "developer") m.role = "system"; if (m.role == "function") m.role = "tool";
        for (const char* k : {"reasoning_content", "reasoning"}) if (auto* c = v.find(k); c && c->kind == json::Value::Str && !m.reasoning) m.reasoning = c->s;
        if (auto* calls = v.find("tool_calls")) for (auto& x : calls->arr()) {
            const json::Value& f = x["function"]; ToolCall c{f["name"].str(), {}}; c.args.kind = json::Value::Obj;
            if (auto* a = f.find("arguments")) { if (a->kind == json::Value::Obj) c.args = *a; else if (a->kind == json::Value::Str && a->s.find_first_not_of(" \n") != std::string::npos) c.args = json::parse(a->s); } m.calls.push_back(c);
        }
        if (m.role == "system" && !out.empty() && out[0].role == "system" && out.size() == 1) out[0].content += "\n\n" + m.content; else out.push_back(m);
    }
    if (out.empty()) throw std::runtime_error("messages is empty"); return out;
}

static void chat_completion(int fd, const Request& rq, Session& ses, Engine& eng, const Tokenizer& tok, const ServeOptions& opt, std::mutex& gpu) {
    ChatOptions co; std::vector<Message> msgs; SampleP sp{0.6f, 0.95f, 20, std::random_device{}()}; size_t budget = ~(size_t)0; bool stream = false, usage = false; std::vector<std::string> stops; std::vector<uint32_t> ids;
    try {
        const json::Value q = json::parse(rq.body); auto num = [&](const char* k) { auto* v = q.find(k); return v && v->kind == json::Value::Num ? std::optional(v->n) : std::nullopt; };
        auto flag = [](const json::Value& o, const char* k, bool d) { auto* v = o.find(k); return v && v->kind == json::Value::Bool ? v->n != 0 : d; }; auto word = [&](const char* k) { auto* v = q.find(k); return v && v->kind == json::Value::Str ? v->s : std::string(); };
        msgs = messages_of(q["messages"]); if (auto* t = q.find("tools"); t && word("tool_choice") != "none") co.tools = t->arr();
        // The model card advises temperature 1.0 and keeping earlier reasoning for tool use, 0.6 and dropping it for chat.
        if (!co.tools.empty()) { sp.temp = 1.0f; co.preserve = true; } co.think = opt.think; const std::string effort = word("reasoning_effort"); if (!effort.empty()) co.think = effort != "none" && effort != "off";
        if (auto* k = q.find("chat_template_kwargs")) { co.think = flag(*k, "enable_thinking", co.think); co.preserve = flag(*k, "preserve_thinking", co.preserve); }
        if (auto v = num("temperature")) sp.temp = std::max(0.0, *v); if (auto v = num("top_p")) sp.top_p = *v; if (auto v = num("top_k")) sp.top_k = *v < 1 ? NCAND : std::min<double>(NCAND, *v); if (auto v = num("seed")) sp.seed = (uint32_t)(int64_t)*v;
        for (const char* k : {"max_tokens", "max_completion_tokens"}) if (auto v = num(k); v && *v >= 1) budget = (size_t)*v;
        stream = flag(q, "stream", false); if (auto* o = q.find("stream_options")) usage = flag(*o, "include_usage", false);
        if (auto* s = q.find("stop")) { if (s->kind == json::Value::Str) stops = {s->s}; for (auto& x : s->a) stops.push_back(x.str()); } std::erase(stops, "");
        ids = tok.encode(render_chat(msgs, co));
    } catch (const std::exception& e) { throw HttpError{400, "invalid_request_error", e.what()}; }
    if (!ses.fits(ids.size())) throw HttpError{400, "context_length_exceeded", "This model's maximum context length is " + std::to_string(eng.capacity() - BLOCK) + " tokens, but the prompt has " + std::to_string(ids.size()) + " tokens. Start the server with a larger --ctx or shorten the prompt."};

    const std::unique_lock lock(gpu); const std::string id = "chatcmpl-" + std::to_string(std::random_device{}()), head = "{\"id\": \"" + id + "\", \"object\": \"chat.completion" + (stream ? ".chunk" : "") + "\", \"created\": " + std::to_string(time(nullptr)) + ", \"model\": \"" + MODEL + "\", ";
    bool alive = true, stopped = false; size_t ncalls = 0; std::string reasoning, content, calls, held; size_t longest = 0; for (auto& s : stops) longest = std::max(longest, s.size());
    auto event = [&](const std::string& delta, const std::string& finish = "null") { if (stream && alive) alive = send_all(fd, "data: " + head + "\"choices\": [{\"index\": 0, \"delta\": {" + delta + "}, \"finish_reason\": " + finish + "}]}\n\n"); };
    auto say = [&](const std::string& t) { if (t.empty()) return; content += t; event("\"content\": " + json::quote(t)); };
    auto release = [&](bool end) {   // look for stop strings, holding back as much text as the longest one could still need
        size_t cut = std::string::npos; for (auto& s : stops) cut = std::min(cut, held.find(s)); if (cut != std::string::npos) { say(held.substr(0, cut)); held.clear(); stopped = true; return; }
        size_t n = end || !longest ? held.size() : held.size() - std::min(held.size(), longest - 1); while (n && n < held.size() && ((unsigned char)held[n] & 0xC0) == 0x80) n--; say(held.substr(0, n)); held.erase(0, n); };
    ChatParser parser(co);
    parser.on_reasoning = [&](const std::string& t) { reasoning += t; event("\"reasoning_content\": " + json::quote(t)); };
    parser.on_content = [&](const std::string& t) { if (!stopped) { held += t; release(false); } };
    parser.on_call = [&](const ToolCall& c) { if (stopped) return; release(true);
        const std::string call = "\"id\": \"call_" + id.substr(9) + "_" + std::to_string(ncalls) + "\", \"type\": \"function\", \"function\": {\"name\": " + json::quote(c.name) + ", \"arguments\": " + json::quote(json::dump(c.args)) + "}}";
        event("\"tool_calls\": [{\"index\": " + std::to_string(ncalls) + ", " + call + "]"); calls += (ncalls++ ? ", {" : "{") + call; };

    if (stream) { alive = send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"); event("\"role\": \"assistant\", \"content\": \"\""); }
    std::string bytes; const auto st = ses.run(ids, opt.mode, sp, budget, [&](uint32_t t) { bytes += tok.decode(t); const size_t n = whole_utf8(bytes); if (n) { parser.feed(bytes.substr(0, n)); bytes.erase(0, n); } return alive && !stopped; });
    parser.finish(); if (!stopped) release(true);

    const std::string finish = ncalls ? "\"tool_calls\"" : st.length && !stopped ? "\"length\"" : "\"stop\""; const double rate = st.gen.seconds > 0 ? st.gen.tokens / st.gen.seconds : 0; char t[512];
    snprintf(t, sizeof t, "\"usage\": {\"prompt_tokens\": %zu, \"completion_tokens\": %zu, \"total_tokens\": %zu, \"prompt_tokens_details\": {\"cached_tokens\": %zu}}, \"timings\": {\"prompt_n\": %zu, \"prompt_per_second\": %.1f, \"predicted_n\": %zu, \"predicted_per_second\": %.1f}}",
             st.prompt, st.generated, st.prompt + st.generated, st.cached, st.prompt - st.cached, (st.prompt - st.cached) / st.prompt_seconds, st.generated, rate);
    if (stream) { event("", finish); if (usage && alive) alive = send_all(fd, "data: " + head + "\"choices\": [], " + t + "\n\n"); if (alive) send_all(fd, "data: [DONE]\n\n"); }
    else respond(fd, 200, head + "\"choices\": [{\"index\": 0, \"message\": {\"role\": \"assistant\", \"content\": " + (content.empty() && ncalls ? "null" : json::quote(content)) + (reasoning.empty() ? "" : ", \"reasoning_content\": " + json::quote(reasoning)) + (ncalls ? ", \"tool_calls\": [" + calls + "]" : "") + "}, \"finish_reason\": " + finish + "}], " + t);
    fprintf(stderr, "%zu prompt tokens (%zu cached) at %.0f tok/s, %zu new at %.0f tok/s%s%s\n", st.prompt, st.cached, (st.prompt - st.cached) / st.prompt_seconds, st.generated, rate, ncalls ? ", tool call" : "", alive ? "" : ", client left");
}

int serve(Engine& eng, const Tokenizer& tok, const ServeOptions& opt) {
    signal(SIGPIPE, SIG_IGN); addrinfo hints{}, *ai = nullptr; hints.ai_socktype = SOCK_STREAM; hints.ai_flags = AI_PASSIVE;
    if (const int e = getaddrinfo(opt.host.c_str(), std::to_string(opt.port).c_str(), &hints, &ai)) { fprintf(stderr, "error: %s: %s\n", opt.host.c_str(), gai_strerror(e)); return 1; }
    const int s = socket(ai->ai_family, SOCK_STREAM, 0), on = 1; setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
    if (bind(s, ai->ai_addr, ai->ai_addrlen) || listen(s, 64)) { fprintf(stderr, "error: cannot listen on %s:%u: %s\n", opt.host.c_str(), opt.port, strerror(errno)); return 1; } freeaddrinfo(ai);
    const char* key = getenv("NANBEIGE_API_KEY"); const std::string auth = key && *key ? std::string("Bearer ") + key : ""; std::mutex gpu; Session ses(eng, tok);
    fprintf(stderr, "listening on http://%s:%u/v1 (model %s, %u tokens of context)\n", opt.host.c_str(), opt.port, MODEL, eng.capacity());
    if (auth.empty() && opt.host != "127.0.0.1" && opt.host != "localhost" && opt.host != "::1") fprintf(stderr, "warning: anyone who can reach this address can use the model; set NANBEIGE_API_KEY to require a key\n");
    for (;;) {
        const int fd = accept(s, nullptr, nullptr); if (fd < 0) { if (errno == EMFILE || errno == ENFILE) usleep(10000); continue; }
        std::thread([&, fd] {
            const timeval tv{30, 0}; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv); setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
            try {
                Request r; if (read_request(fd, r)) {
                    const auto o = r.headers.find("origin"), a = r.headers.find("authorization");
                    if (o != r.headers.end() && !local_origin(o->second)) throw HttpError{403, "invalid_request_error", "requests from web pages are not allowed"};
                    if (r.path == "/health") respond(fd, 200, "{\"status\": \"ok\"}");
                    else if (!auth.empty() && (a == r.headers.end() || a->second != auth)) throw HttpError{401, "invalid_request_error", "missing or wrong API key"};
                    else if (r.path == "/v1/models" && r.method == "GET") respond(fd, 200, std::string("{\"object\": \"list\", \"data\": [{\"id\": \"") + MODEL + "\", \"object\": \"model\", \"created\": 0, \"owned_by\": \"nanbeige\", \"context_length\": " + std::to_string(eng.capacity()) + "}]}");
                    else if (r.path == "/v1/chat/completions" && r.method == "POST") chat_completion(fd, r, ses, eng, tok, opt, gpu);
                    else throw HttpError{404, "invalid_request_error", "no such endpoint: " + r.method + " " + r.path};
                }
            } catch (const HttpError& e) { respond(fd, e.code, "{\"error\": {\"message\": " + json::quote(e.message) + ", \"type\": " + json::quote(e.type) + ", \"code\": " + json::quote(e.type) + "}}");
            } catch (const std::exception& e) { respond(fd, 500, "{\"error\": {\"message\": " + json::quote(e.what()) + ", \"type\": \"server_error\"}}"); fprintf(stderr, "error: %s\n", e.what()); }
            close(fd);
        }).detach();
    }
}
