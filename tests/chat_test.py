"""Chat template against Hugging Face's, and the streaming output parser.

usage: chat_test.py HF_MODEL_DIR model.nbm TOKCLI
"""

import itertools
import json
import random
import subprocess
import sys

from transformers import AutoTokenizer

hf = AutoTokenizer.from_pretrained(sys.argv[1], use_fast=True)
random.seed(0)


def fn(name, props, description=""):
    params = {"type": "object", "properties": props, "required": list(props)[:1]}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": params}}


def call(name, /, **args):
    return {"id": "x", "type": "function", "function": {"name": name, "arguments": args}}


tools = [
    fn("bash", {"command": {"type": "string"}, "timeout": {"type": "number"}}, 'Run "a" <b> command & more\n\tüñí'),
    fn(
        "edit",
        {
            "path": {"type": "string"},
            "edits": {"type": "array", "items": {"type": "object"}},
            "dry": {"type": "boolean"},
            "n": {"type": ["integer", "null"]},
        },
    ),
]
S, U = {"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}
A = {"role": "assistant", "content": "Hello!\n", "reasoning_content": "they greet "}
B = {
    "role": "assistant",
    "content": "",
    "reasoning_content": "run it",
    "tool_calls": [call("bash", command="ls -la\necho 'x'", timeout=1.5)],
}
C = {
    "role": "assistant",
    "content": "On it.",
    "tool_calls": [
        call("edit", path="a.py", edits=[{"old": 'é"', "new": "\\"}], dry=True, n=None),
        call("bash", command="true"),
    ],
}
T, T2 = {"role": "tool", "content": "total 0\n"}, {"role": "tool", "content": ""}
INLINE = {"role": "assistant", "content": "<think>\ninline\n</think>\n\nanswer"}
chats = [
    [*c, U] if c[-1]["role"] == "assistant" and not c[-1].get("tool_calls") else c
    for c in (
        [U],
        [S, U],
        [U, A],
        [S, U, A, U, B, T],
        [U, B, T, C, T, T2],
        [S, U, B, T, A],
        [U, INLINE],
        [U, INLINE, U, B, T, INLINE, U, C, T, T2],
    )
]
reqs = [
    {"think": th, "preserve": pr, "tools": tl, "messages": c}
    for c, th, pr, tl in itertools.product(chats, (True, False), (True, False), (tools, []))
]
x1 = """<tool_call>
<function=bash>
<parameter=command>
ls <dir> && echo '</think>'
</parameter>
<parameter=timeout>
30
</parameter>
</function>
</tool_call>"""
x2 = """<tool_call>
<function=edit>
<parameter=path>
42
</parameter>
<parameter=edits>
[{"a": 1}]
</parameter>
<parameter=dry>
true
</parameter>
</function>
</tool_call>"""
r1, r2 = (
    ["bash", {"command": "ls <dir> && echo '</think>'", "timeout": 30}],
    ["edit", {"path": "42", "edits": [{"a": 1}], "dry": True}],
)
cases = [  # generated text, thinking, tools -> reasoning, content, calls
    ("hm\n</think>\n\nHello <b>there</b>\n", True, tools, ["hm", "Hello <b>there</b>", []]),
    ("Hello", False, tools, ["", "Hello", []]),
    ("only thoughts", True, tools, ["only thoughts", "", []]),
    ("plan\n</think>\n\nLet me look.\n\n" + x1, True, tools, ["plan", "Let me look.", [r1]]),
    (x1 + "\n" + x2, False, tools, ["", "", [r1, r2]]),
    ("a < b and <tool", False, tools, ["", "a < b and <tool", []]),
    ("see " + x1, False, [], ["", "see " + x1, []]),
    ("x <tool_call>\nnonsense\n</tool_call> y", False, tools, ["", "x<tool_call>\nnonsense\n</tool_call>y", []]),
    (
        '<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n</tool_call>',
        False,
        tools,
        ["", "", [["bash", {"command": "ls"}]]],
    ),
    (x1[: -len("\n</tool_call>")], False, tools, ["", "", [r1]]),
    (
        "<tool_call>\n<function=bash>\n<parameter=command>\n\n</parameter>\n</function>\n</tool_call>",
        False,
        tools,
        ["", "", [["bash", {"command": ""}]]],
    ),
]


def split(s):
    cuts = {0, len(s), *(random.randint(0, len(s)) for _ in range(random.randint(0, 40)))}
    return [s[a:b] for a, b in itertools.pairwise(sorted(cuts))]


parse = [
    (chunks, case) for case in cases for chunks in [[case[0]], list(case[0]), *(split(case[0]) for _ in range(20))]
]
parse_reqs = [{"think": think, "tools": tl, "parse": chunks} for chunks, (_, think, tl, _) in parse]
out = subprocess.run(
    [sys.argv[3], sys.argv[2]],
    input="".join(json.dumps(x) + "\n" for x in reqs + parse_reqs),
    capture_output=True,
    text=True,
    check=True,
).stdout.split("\n")
bad = 0
for i, q in enumerate(reqs):
    got = [int(t) for t in out[i].split()]
    want = hf.apply_chat_template(
        q["messages"],
        tools=q["tools"] or None,
        add_generation_prompt=True,
        enable_thinking=q["think"],
        preserve_thinking=q["preserve"],
    )
    if got != want:
        bad += 1
        print("TEMPLATE MISMATCH", {k: bool(q[k]) for k in ("think", "preserve", "tools")})
        if bad <= 2:
            print("  got ", repr(hf.decode(got)[-700:]), "\n  want", repr(hf.decode(want)[-700:]))
for i, (chunks, (_, _, _, want)) in enumerate(parse):
    got = json.loads(out[len(reqs) + i])
    if got != want:
        bad += 1
        if bad < 6:
            print("PARSE MISMATCH", chunks[:6], "\n  got ", got, "\n  want", want)
print(f"{len(reqs)} chats, {len(parse)} parses, {bad} mismatches")
sys.exit(bad > 0)
