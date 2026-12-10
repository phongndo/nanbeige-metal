# nanbeige-metal

A from-scratch inference engine for [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) on Apple Silicon, written in
C++20 and Metal through Apple's `metal-cpp`. It runs the official INT4 weights with the official DFlash2 draft model for
speculative decoding. At run time it needs nothing beyond the system frameworks.

It needs an Apple Silicon Mac with macOS 26 or newer. Xcode is not needed.

## Install

With Nix:

```sh
nix run github:phongndo/nanbeige-metal#fetch-model   # once: downloads 14 GB, writes a 5 GB file to ~/.cache/nanbeige
nix run github:phongndo/nanbeige-metal               # chat
```

In a flake, use `inputs.nanbeige-metal.url = "github:phongndo/nanbeige-metal"` and
`inputs.nanbeige-metal.packages.aarch64-darwin.default`.

Without Nix, using the Command Line Tools (`xcode-select --install`) and [uv](https://docs.astral.sh/uv/):

```sh
make && sudo make install
uv run --no-dev tools/fetch_model.py
```

The 14 GB of official checkpoints stay in `~/.cache/huggingface` and can be deleted afterwards.

## Use

```sh
nanbeige                          # chat
nanbeige run "Explain KV caches"  # one answer; "-" reads the prompt from stdin
nanbeige serve                    # OpenAI-compatible server on http://127.0.0.1:8088/v1
nanbeige --help                   # sampling, context size, --no-think, --no-spec, ...
```

Memory: 5 GB of weights, plus about 200 KB per token of context (3.3 GB at the default `--ctx 16384`, 6.5 GB at the server's 32768).

### Server

`nanbeige serve` implements `/v1/chat/completions` with streaming, tool calls and separate `reasoning_content`, and `/v1/models`.
It answers one request at a time and reuses the context shared with the previous request. `reasoning_effort: "none"` turns reasoning
off. It listens only on this machine unless you pass `--host`; set `NANBEIGE_API_KEY` to require a key. Penalties, logprobs, images
and `n > 1` are not supported and are ignored.

For the [Pi](https://pi.dev) coding agent, add this provider to `~/.pi/agent/models.json`:

```json
"nanbeige": {
  "baseUrl": "http://127.0.0.1:8088/v1",
  "api": "openai-completions",
  "apiKey": "none",
  "models": [{
    "id": "nanbeige4.3-3b",
    "name": "Nanbeige4.3-3B (Metal)",
    "contextWindow": 32768,
    "maxTokens": 8192,
    "reasoning": true,
    "thinkingLevelMap": { "off": "none" },
    "compat": { "supportsReasoningEffort": true, "supportsDeveloperRole": false, "maxTokensField": "max_tokens" }
  }]
}
```

## Speed

Tokens per second on an M4 Max (40 GPU cores), greedy, no reasoning trace, up to 512 new tokens. Medians of three rounds
alternating between the engines (seven for prefill), on a desktop in normal use. "Average" is total tokens over total time for the
11 prompts in `bench/prompts.json`. Compared with llama.cpp 1.1.0 and MLX 0.32.5 (mlx-lm 0.32.2).

| | average | code (4) | math (3) | chat (4) | prefill, 2,000 tokens |
|---|---|---|---|---|---|
| **this engine** | **146** | 153-246 | 197-231 | 87-119 | 851 |
| this engine, `--no-spec` | 86 | 85-88 | 86-89 | 83-88 | 886 |
| llama.cpp Q4_K_M + DFlash2 (7 drafts) | 111 | 129-192 | 139-176 | 64-91 | 775 |
| llama.cpp Q4_K_M | 73 | 70-77 | 72-75 | 67-72 | 786 |
| MLX 4-bit (group size 64, no drafter) | 94 | 95-98 | 92-95 | 90-96 | 894 |

- Speed with drafting depends on how predictable the text is. Chat and stories sit at the low end.
- Without drafting MLX is faster. Its weights are smaller, and further from the original model.
- Decoding slows down with context: without drafting, 48 tok/s at 14,000 tokens.

## Accuracy

Nearly all of the loss against the full-precision model comes from the official INT4 weights themselves. Measured on one code and one
prose text, as the share of positions where the most likely next token is the same:

| | code | prose |
|---|---|---|
| official INT4 in PyTorch vs. bf16 in PyTorch | 92.7% | 86.6% |
| this engine vs. bf16 in PyTorch | 92.9% | 86.5% |
| this engine vs. official INT4 in PyTorch | 99.9% | 98.9% |

No task benchmarks have been run.

## How it works

- **Weights.** Nanbeige's own INT4 checkpoint (quantization-aware trained, with sensitive matrices in INT8) is repacked without loss, so that each SIMD lane loads its own piece of an
  8x8 `simdgroup_matrix` with a single unpack. `lm_head` has a 4-bit copy that picks 32 candidates, which are then rescored with
  the original bf16 rows.
- **Kernels** (`src/shaders`). RMSNorm, RoPE, SwiGLU, the residual add and the KV write are folded into the matrix multiplies, so a
  layer is five dispatches. The residual stream is stored in half precision at 1/4 scale, because raw values reach 31,000.
- **Decode loop.** The decode state lives on the GPU, which drafts, verifies and advances by itself. The CPU queues three steps
  ahead and only reads finished tokens.
- **Speculation.** The drafter proposes 7 tokens per step. Sampling noise is a function of (seed, position, token) and is shared by
  the drafter and the model, so the output is exactly what the model would have sampled without drafting. `tests/selftest` checks this.
- **Shaders** are embedded as source and compiled by macOS at startup, which takes 0.4 s the first time and is cached after that.
- **Compiler trap.** Loops over small arrays of matrices need an explicit `UNROLL` (`src/shaders/common.h`). Without it the
  compiler keeps them in stack memory, and throughput fell from about 13 to 2 TFLOPS in the attention kernel.

## Limits

- Only the 3B model's shape is supported, and one sequence at a time.
- Tuned and tested on one machine, an M4 Max (40 GPU cores).
- `--no-spec` uses different kernels, so its rounding differs and long greedy outputs can diverge from the default mode.
- `--top-k` is capped at 32.
- Reasoning from earlier turns is dropped from the context in chat and kept when the request has tools, as the model card recommends.

## Tests and tools

```sh
M=~/.cache/nanbeige/nanbeige4.3-3b.nbm
make build/selftest && ./build/selftest $M                            # repeatability, speculative == sequential
make && uv run tests/server_test.py build/nanbeige $M                 # the server, with real generation
make build/tokcli                                                     # for the next two
uv run tests/tokenizer_test.py HF_MODEL_DIR $M build/tokcli
uv run tests/chat_test.py HF_MODEL_DIR $M build/tokcli
make lint                                                             # ruff and ty on the Python scripts
./build/nanbeige profile                                              # GPU time per stage
uv run bench/compare.py 3 --llama TARGET.gguf DRAFT.gguf --mlx PYTHON MODEL_DIR
```

The Python scripts are a [uv](https://docs.astral.sh/uv/) project: `uv run` installs the versions locked in `uv.lock`. `nix develop` provides
uv and the compiler, and `direnv allow` loads them whenever you enter the directory.

`selftest` also compares every layer with PyTorch if given reference data for three texts named `short.txt` (at most 128 tokens),
`code.txt` and `prose.txt`:

```sh
INT4=INT4_MODEL_DIR uv run tools/oracle.py HF_MODEL_DIR build/ref-int4 short.txt code.txt prose.txt
uv run tools/oracle.py HF_MODEL_DIR build/ref-bf16 short.txt code.txt prose.txt
./build/selftest $M build/ref-int4 build/ref-bf16
```

## License

MIT. `third_party/metal-cpp` is Apple's, under Apache 2.0. The model weights are not included and have their own license; see the
[model card](https://huggingface.co/Nanbeige/Nanbeige4.3-3B). This project is not affiliated with Nanbeige.
