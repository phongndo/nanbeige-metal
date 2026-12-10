"""End-to-end test of `nanbeige serve` with real generation.

usage: server_test.py build/nanbeige model.nbm
"""

import concurrent.futures
import http.client
import json
import os
import socket
import subprocess
import sys
import time

PORT = 18188
env = dict(os.environ)
env.pop("NANBEIGE_API_KEY", None)
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"{name:66s} {'ok' if cond else 'FAILED ' + str(info)[:600]}", flush=True)


def req(method, path, body=None, headers=None, port=PORT):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    c.request(
        method,
        path,
        json.dumps(body) if isinstance(body, dict) else body,
        {"Content-Type": "application/json", **(headers or {})},
    )
    r = c.getresponse()
    return r.status, r.read().decode()


def chat(stream=False, **kw):
    kw.setdefault("reasoning_effort", "none")
    kw.setdefault("temperature", 0)
    s, t = req(
        "POST",
        "/v1/chat/completions",
        {"model": "x", "stream": stream, **({"stream_options": {"include_usage": True}} if stream else {}), **kw},
    )
    if not stream:
        return s, json.loads(t)
    ev = [line[6:] for line in t.split("\n") if line.startswith("data: ")]
    assert ev[-1] == "[DONE]", t[-300:]
    return s, [json.loads(e) for e in ev[:-1]]


def join(ev, key):
    return "".join(c["delta"].get(key) or "" for e in ev for c in e["choices"])


def start(port, extra=(), **e):
    p = subprocess.Popen(
        [sys.argv[1], "serve", "-m", sys.argv[2], "--port", str(port), *extra],
        stderr=subprocess.PIPE,
        text=True,
        env={**env, **e},
    )
    assert p.stderr
    for line in p.stderr:
        if "listening" in line:
            break
    return p


def user(text):
    return [{"role": "user", "content": text}]


def double(i):
    return chat(messages=user(f"What is {i}+{i}? Just the number."))[1]["choices"][0]["message"]["content"]


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city", "days"],
            },
        },
    }
]
p = start(PORT, ["--ctx", "4096"])
try:
    check("health", req("GET", "/health") == (200, '{"status": "ok"}'))
    check("models", json.loads(req("GET", "/v1/models")[1])["data"][0]["id"] == "nanbeige4.3-3b")
    s, a = chat(messages=user("What is the capital of Portugal? One word."))
    m = a["choices"][0]
    check("plain answer", s == 200 and "Lisbon" in m["message"]["content"] and m["finish_reason"] == "stop", a)
    long = user(
        "List the numbers from 1 to 60 separated by commas, then write one sentence with an emoji and the word café."
    )
    _, a = chat(messages=long)
    _, ev = chat(True, messages=long)
    check(
        "streamed text == whole text",
        join(ev, "content") == a["choices"][0]["message"]["content"] and len(ev) > 5,
        (join(ev, "content"), a),
    )
    check(
        "usage in the last event",
        ev[-1]["choices"] == [] and ev[-1]["usage"]["completion_tokens"] == a["usage"]["completion_tokens"],
        ev[-1],
    )
    _, a = chat(messages=user("What is 17*23?"), reasoning_effort="high", max_tokens=1500)
    m = a["choices"][0]["message"]
    check(
        "reasoning is separate from the answer",
        m.get("reasoning_content") and "391" in m["content"] and "</think>" not in m["content"],
        a,
    )
    _, a = chat(messages=user("Count from 1 to 100."), max_tokens=10)
    check("max_tokens", a["choices"][0]["finish_reason"] == "length" and a["usage"]["completion_tokens"] == 10, a)
    for st in (False, True):
        r = chat(st, messages=user("Print exactly: alpha beta gamma delta"), stop=["gamma"])[1]
        t = join(r, "content") if st else r["choices"][0]["message"]["content"]
        check(f"stop string, stream={st}", "beta" in t and "gam" not in t, t)
    _, a = chat(messages=user("What will the weather be in Porto over the next 3 days?"), tools=tools)
    c = a["choices"][0]
    f = (c["message"].get("tool_calls") or [{}])[0].get("function", {})
    check(
        "tool call",
        c["finish_reason"] == "tool_calls"
        and f.get("name") == "get_weather"
        and json.loads(f["arguments"]) == {"city": "Porto", "days": 3},
        a,
    )
    _, ev = chat(True, messages=user("What will the weather be in Porto over the next 3 days?"), tools=tools)
    d = [x for e in ev for c2 in e["choices"] for x in c2["delta"].get("tool_calls", [])]
    check(
        "streamed tool call",
        len(d) == 1
        and json.loads(d[0]["function"]["arguments"]) == {"city": "Porto", "days": 3}
        and "<tool" not in join(ev, "content"),
        ev,
    )
    turn2 = [
        *user("What will the weather be in Porto over the next 3 days?"),
        c["message"],
        {"role": "tool", "tool_call_id": c["message"]["tool_calls"][0]["id"], "content": "sunny, 24 C all three days"},
    ]
    _, a = chat(messages=turn2, tools=tools)
    check("answer from the tool result", "24" in a["choices"][0]["message"]["content"], a)
    check(
        "earlier turn is reused from cache",
        a["usage"]["prompt_tokens_details"]["cached_tokens"] > 0.8 * a["usage"]["prompt_tokens"] - 60,
        a["usage"],
    )
    _, x = chat(messages=user("Name three colours."), temperature=0.9, seed=7)
    _, y = chat(messages=user("Name three colours."), temperature=0.9, seed=7)
    check("same seed, same answer", x["choices"] == y["choices"], (x, y))
    s, a = chat(messages=user("word " * 6000))
    check("prompt longer than the context is refused", s == 400 and a["error"]["code"] == "context_length_exceeded", a)
    for name, body in (
        ("bad JSON", '{"messages": ['),
        ("no messages", {}),
        ("deep nesting", "[" * 100000),
        ("wrong types", {"messages": "hi"}),
    ):
        s, t = req("POST", "/v1/chat/completions", body)
        check(f"400 for {name}", s == 400 and "error" in json.loads(t), (s, t))
    check("404", req("GET", "/nope")[0] == 404)
    check(
        "web pages are refused",
        req("POST", "/v1/chat/completions", {"messages": user("hi")}, {"Origin": "https://example.com"})[0] == 403,
    )
    k = socket.create_connection(("127.0.0.1", PORT))
    b = json.dumps({"messages": user("Write a very long story about the sea."), "stream": True}).encode()
    k.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(b) + b)
    k.recv(2000)
    time.sleep(0.5)
    k.close()
    t0 = time.time()
    s, a = chat(messages=user("Say hi."))
    check("generation stops when the client leaves", s == 200 and time.time() - t0 < 3, time.time() - t0)
    with concurrent.futures.ThreadPoolExecutor(6) as ex:
        r = dict(zip(range(11, 17), ex.map(double, range(11, 17)), strict=True))
        check("six clients at once", all(str(2 * i) in t for i, t in r.items()), r)
    check("still healthy", p.poll() is None and req("GET", "/health")[0] == 200)
finally:
    p.kill()
p = start(PORT + 1, ["--ctx", "2048"], NANBEIGE_API_KEY="test-key")
try:
    check(
        "API key is required when set",
        req("GET", "/v1/models", port=PORT + 1)[0] == 401
        and req("GET", "/v1/models", headers={"Authorization": "Bearer test-key"}, port=PORT + 1)[0] == 200,
    )
finally:
    p.kill()
print("OK" if ok else "FAILED")
sys.exit(not ok)
