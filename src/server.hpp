#pragma once
#include "session.hpp"
struct ServeOptions { std::string host = "127.0.0.1"; uint16_t port = 8088; bool think = true; Mode mode = Mode::Spec; };
// OpenAI-compatible HTTP server: GET /health, GET /v1/models, POST /v1/chat/completions. Answers one request at a time.
// If NANBEIGE_API_KEY is set, requests need "Authorization: Bearer <key>". Returns only if the address cannot be used.
int serve(Engine& eng, const Tokenizer& tok, const ServeOptions& opt);
