"""Reference DFlash2 drafter in PyTorch. Measures teacher-forced acceptance on a token stream.

usage: draft_ref.py BF16_DIR DRAFT_DIR INT4_DIR IDS_FILE N_PROMPT
"""

import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F
from int4 import Int4
from safetensors import safe_open
from transformers import AutoModelForCausalLM

D = "mps"
base, dd, i4, idf, P0 = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
ids = torch.tensor([int(x) for x in pathlib.Path(idf).read_text().split()])
m = AutoModelForCausalLM.from_pretrained(
    base, trust_remote_code=True, torch_dtype=torch.float32, attn_implementation="sdpa"
).eval()
ck = Int4(i4)
for n, p in m.named_parameters():
    b = n.removesuffix(".weight")
    p.data.copy_(ck.dequant(b) if ck.quantized(b) else ck.f.get_tensor(n).float())
m.to(D)
outs = []
for layer in m.model.layers:
    layer.register_forward_hook(lambda _m, _i, o: outs.append(o[0][0].clone()))
with torch.no_grad():
    lg = m(ids[None].to(D), use_cache=False).logits[0]
print("target self-agreement", (lg[P0 - 1 : -1].argmax(-1).cpu() == ids[P0:]).float().mean().item())
f = safe_open(dd + "/model.safetensors", "pt")
W = {k: f.get_tensor(k).float().to(D) for k in list(f.keys())}
inv = (1.2e8 ** (-torch.arange(0, 128, 2).float() / 128)).to(D)
emb, head = m.model.embed_tokens.weight, m.lm_head.weight


def rms(x, w, e=1e-5):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + e) * w


def rope(x, pos):
    a = pos[:, None].float() * inv
    a = torch.cat([a, a], -1)[:, None]
    r = torch.cat([-x[..., 64:], x[..., :64]], -1)
    return x * a.cos() + r * a.sin()


def conv(x, d, b):
    o = (b[0] + d[:, 0].repeat_interleave(16, -1)) * x
    s = F.pad(x[:-1], (0, 0, 1, 0))
    return o + (b[1] + d[:, 1].repeat_interleave(16, -1)) * s


def run(taps_ids, W, tag, off=0):
    ctx = rms(torch.cat([outs[i + off] for i in taps_ids], -1) @ W["fc.weight"].T, W["hidden_norm.weight"])
    acc = []
    for P in range(P0, len(ids) - 8, 5):
        h = emb[torch.tensor([ids[P].item()] + [166143] * 7, device=D)]
        pc, pb = torch.arange(P, device=D), torch.arange(P, P + 8, device=D)
        for layer in range(5):
            prefix = f"layers.{layer}."
            g = {k.removeprefix(prefix): v for k, v in W.items() if k.startswith(prefix)}
            wq, wk, wv, wo = (g[f"self_attn.{x}_proj.weight"].T for x in "qkvo")
            qnorm, knorm = g["self_attn.q_norm.weight"], g["self_attn.k_norm.weight"]
            x = rms(h, g["input_layernorm.weight"])
            d = (x @ g["attention_conv.kernel_projection.weight"].T).view(8, 2, 2, 192)
            x = conv(x, d[:, 0], g["attention_conv.base_kernel"][0])
            q = rope(rms((x @ wq).view(8, 48, 128), qnorm), pb)
            k = torch.cat([rope(rms((t @ wk).view(-1, 8, 128), knorm), p) for t, p in ((ctx[:P], pc), (x, pb))])
            v = torch.cat([(t @ wv).view(-1, 8, 128) for t in (ctx[:P], x)])
            q, k, v = (t.transpose(0, 1)[None] for t in (q, k.repeat_interleave(6, 1), v.repeat_interleave(6, 1)))
            o = F.scaled_dot_product_attention(q, k, v)[0].transpose(0, 1).reshape(8, -1) @ wo
            h = h + conv(o, d[:, 1], g["attention_conv.base_kernel"][1])
            x = rms(h, g["post_attention_layernorm.weight"])
            d = (x @ g["mlp_conv.kernel_projection.weight"].T).view(8, 2, 2, 192)
            x = conv(x, d[:, 0], g["mlp_conv.base_kernel"][0])
            gate, up, down = (g[f"mlp.{n}_proj.weight"].T for n in ("gate", "up", "down"))
            x = (F.silu(x @ gate) * (x @ up)) @ down
            h = h + conv(x, d[:, 1], g["mlp_conv.base_kernel"][1])
        h = rms(h, W["norm.weight"])
        u, c = (h[1:] @ head.T).topk(16, -1)
        z = h[1:] @ W["candidate_selector.hidden_projection.weight"].T
        prev = ids[P].item()
        n = 0
        ok = True
        for i in range(7):
            s = u[i] + (
                W["candidate_selector.predecessor_codebook"][prev]
                * z[i]
                * W["candidate_selector.successor_codebook"][c[i]]
            ).sum(-1)
            prev = c[i][s.argmax()].item()
            ok = ok and prev == ids[P + 1 + i].item()
            n += ok
        acc.append(n + 1)
    print(f"{tag:34s} mean tokens/step {np.mean(acc):.2f}", flush=True)


T = [1, 10, 22, 32, 40]
with torch.no_grad():
    run(T, W, "f32, output of layer id")
    run(T, W, "f32, input of layer id", -1)

    def q8(w, g=128):
        x = w.reshape(w.shape[0], -1, g)
        s = x.abs().amax(-1, keepdim=True) / 127
        return ((x / s.clamp_min(1e-9)).round() * s).reshape(w.shape)

    run(
        T,
        {k: q8(v) if v.dim() == 2 and "codebook" not in k and "selector" not in k else v for k, v in W.items()},
        "8-bit everything",
    )
    run(T, {**W, "fc.weight": q8(W["fc.weight"])}, "8-bit fc only")
