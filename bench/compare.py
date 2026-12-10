"""Interleaved comparison with llama.cpp and MLX: same prompts, greedy, no reasoning trace, up to 512 new tokens.

usage: compare.py ROUNDS [--only PROMPT,...|long] [--llama TARGET.gguf DRAFT.gguf] [--mlx PYTHON MODEL_DIR]
(run from the repository root)
"""

import json
import pathlib
import re
import statistics
import subprocess
import sys
import time
import urllib.request

here = pathlib.Path(__file__).parent
P = json.loads((here / "prompts.json").read_text())
a = sys.argv[1:]
rounds = int(a[0])
N = 512
long_only = "--only" in a and a[a.index("--only") + 1] == "long"
if "--only" in a:
    P = {k: v for k, v in P.items() if k in a[a.index("--only") + 1].split(",")}
LONG = "Summarise this source file in two sentences.\n\n" + (here.parent / "src/shaders/misc.metal").read_text()[:5200]
engines, procs = {}, []


def ours(*flags):
    def f(p, n):
        e = subprocess.run(
            ["./build/nanbeige", "run", "--no-think", "--temp", "0", "-n", str(n), *flags, "-"],
            input=p,
            capture_output=True,
            text=True,
        ).stderr
        found = re.search(r"\[(\d+) prompt tokens at ([\d.]+) tok/s, (\d+) tokens at ([\d.]+)", e)
        if not found:
            raise RuntimeError(f"nanbeige reported no speed: {e[-500:]}")
        pt, pr, t, r = found.groups()
        return int(pt), float(pr), int(t), float(r)

    return f


def llama(port, *flags):
    procs.append(
        subprocess.Popen(
            ["llama-server", "-c", "8192", "-np", "1", "--port", str(port), "--jinja", *flags],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    )

    def f(p, n):
        b = {
            "messages": [{"role": "user", "content": p}],
            "temperature": 0,
            "max_tokens": n,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t = json.load(
            urllib.request.urlopen(
                urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    json.dumps(b).encode(),
                    {"Content-Type": "application/json"},
                ),
                timeout=300,
            )
        )["timings"]
        return t["prompt_n"], t["prompt_per_second"], t["predicted_n"], t["predicted_per_second"]

    for _ in range(240):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health")
            break
        except OSError:
            time.sleep(0.5)
    return f


MLX = """
import sys, json
from mlx_lm import load, stream_generate
m, t = load(sys.argv[1], tokenizer_config={"trust_remote_code": True})
for line in sys.stdin:
    p, n = json.loads(line)
    chat = [{"role": "user", "content": p}]
    ids = t.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=False)
    for r in stream_generate(m, t, ids, max_tokens=n): pass
    print(json.dumps([r.prompt_tokens, r.prompt_tps, r.generation_tokens, r.generation_tps]), flush=True)
"""


def mlx(py, model):
    q = subprocess.Popen([py, "-c", MLX, model], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    procs.append(q)
    assert q.stdin and q.stdout
    stdin, stdout = q.stdin, q.stdout

    def f(p, n):
        stdin.write(json.dumps([p, n]) + "\n")
        stdin.flush()
        return json.loads(stdout.readline())

    return f


try:
    engines["this engine"] = ours()
    engines["this engine, no drafting"] = ours("--no-spec")
    if "--llama" in a:
        g, d = a[a.index("--llama") + 1 :][:2]
        engines["llama.cpp + DFlash2"] = llama(
            18101, "-m", g, "-md", d, "--spec-type", "draft-dflash2", "--spec-draft-n-max", "7"
        )
        engines["llama.cpp"] = llama(18102, "-m", g)
    if "--mlx" in a:
        engines["MLX 4-bit"] = mlx(*a[a.index("--mlx") + 1 :][:2])
    for f in engines.values():
        f("Say hi.", 16)
    R = {e: {p: [] for p in [*P, "long"]} for e in engines}
    for _ in range(rounds):
        for p, text in [*P.items(), ("long", LONG)]:
            for e, f in engines.items():
                R[e][p].append(f(text, 8 if p == "long" else N))
    if long_only:
        for e in engines:
            rates = [x[1] for x in R[e]["long"]]
            print(f"{e:26s} prefill {statistics.median(rates):6.0f} tok/s   {[round(x) for x in rates]}")
        sys.exit()
    print(f"{'decode tok/s':26s}" + "".join(f"{p:>11s}" for p in P) + f"{'overall':>9s}{'prefill':>9s}")
    for e in engines:  # overall = tokens / time summed over prompts
        tk = {p: R[e][p][0][2] for p in P}
        rate = {p: statistics.median(x[3] for x in R[e][p]) for p in P}
        overall = sum(tk.values()) / sum(tk[p] / rate[p] for p in P)
        prefill = statistics.median(x[1] for x in R[e]["long"])
        print(f"{e:26s}" + "".join(f"{rate[p]:11.1f}" for p in P) + f"{overall:9.1f}{prefill:9.0f}")
    print("long prompt tokens:", {e: R[e]["long"][0][0] for e in engines})
finally:
    for q in procs:
        q.kill()
