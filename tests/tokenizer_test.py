"""Compare the C++ tokenizer and chat template with Hugging Face's.

usage: tokenizer_test.py HF_MODEL_DIR model.nbm TOKCLI [TEXT_FILE...]
"""

import json
import pathlib
import random
import subprocess
import sys

from transformers import AutoTokenizer

hf = AutoTokenizer.from_pretrained(sys.argv[1], use_fast=True)
random.seed(0)
texts = [
    "",
    " ",
    "  ",
    "\n",
    "\n\n  x",
    "hello",
    " hello",
    "hello ",
    "Hello world",
    "a  b   c    d",
    "\t\tif x:\n\t\t\treturn 1",
    "你好，世界！",
    "日本語テキスト and English",
    "🙂👩‍👩‍👧‍👦🇵🇹",
    "café naïve cafe\u0301",
    "\u200b\u00a0\ufeffx",
    "def f(x):\n    return x**2  # square\n",
    "1234567890 3.14159 1e-10",
    "<|im_start|>user\nhi<|im_end|>",
    "<think>\nhmm\n</think>\n\nok",
    "a<|im_end|> b",
    "<|im_end|><|im_start|>",
    "▁already▁meta",
    "\u0000\u0001\u007f",
    "x" * 300,
    "ab" * 500,
    "=" * 120,
    "ñ\r\nß\r",
    "العربية עברית हिन्दी ไทย 한국어",
    "<|not_special|>",
    "𝔘𝔫𝔦𝔠𝔬𝔡𝔢 \U0001f9ff",
]
for p in sys.argv[4:]:
    t = pathlib.Path(p).read_text()
    texts.append(t)
    texts += [t[i : i + random.randint(1, 400)] for i in (random.randrange(len(t)) for _ in range(300))]
pool = [
    chr(c)
    for r in ((32, 127), (0xA0, 0x250), (0x370, 0x500), (0x4E00, 0x4F00), (0x1F600, 0x1F640), (0x2000, 0x2070))
    for c in range(*r)
] + ["<|im_start|>", "</think>", "  ", "\n\n", "\t"]
texts += ["".join(random.choice(pool) for _ in range(random.randint(1, 80))) for _ in range(1500)]
chats = [
    {"think": bool(th), "messages": m}
    for th in (1, 0)
    for m in (
        [{"role": "user", "content": "Hi"}],
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "<think>\nthey greet\n</think>\n\nHello!"},
            {"role": "user", "content": " 2+2? "},
        ],
        [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
            {"role": "assistant", "content": "\n d \n"},
            {"role": "user", "content": "e"},
        ],
    )
]
out = subprocess.run(
    [sys.argv[3], sys.argv[2]],
    input="".join(json.dumps(x) + "\n" for x in texts + chats),
    capture_output=True,
    text=True,
    check=True,
).stdout.split("\n")
bad = 0
for i, x in enumerate(texts + chats):
    got = [int(t) for t in out[i].split()]
    want = (
        hf.encode(x, add_special_tokens=False)
        if isinstance(x, str)
        else hf.apply_chat_template(
            x["messages"], add_generation_prompt=True, enable_thinking=x["think"], preserve_thinking=False
        )
    )
    if got != want:
        bad += 1
        if bad <= 6:
            print("MISMATCH", json.dumps(x, ensure_ascii=False)[:160])
            print("  got ", repr(hf.decode(got))[:260], got[:24])
            print("  want", repr(hf.decode(want))[:260], want[:24])
print(f"{len(texts)} texts, {len(chats)} chats, {bad} mismatches")
sys.exit(bad > 0)
