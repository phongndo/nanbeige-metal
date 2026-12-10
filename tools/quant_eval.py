"""Compare weight-quantization schemes by KL(bf16 || quantized) on the oracle texts."""

import json
import pathlib
import sys

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM

model_dir, oracle, int4_dir = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
D = "mps"
m = (
    AutoModelForCausalLM.from_pretrained(
        model_dir, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    .eval()
    .to(D)
)
orig = {n: p.data.clone() for n, p in m.named_parameters() if p.dim() == 2 and "embed" not in n}


def minmax(w, g, bits):
    x = w.float().reshape(w.shape[0], -1, g)
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    s = ((hi - lo) / (2**bits - 1)).clamp_min(1e-8)
    q = ((x - lo) / s).round()
    return (q * s + lo).reshape(w.shape)


def asym_ls(w, g, bits, iters=6, zp_int=False, grid=12):
    """Affine with grid search over clip range, then alternating least squares on (scale, bias)."""
    x = w.float().reshape(w.shape[0], -1, g)
    n = 2**bits - 1
    lo0, hi0 = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    best, err = torch.zeros_like(x), torch.full_like(lo0, torch.inf)
    for i in range(grid):
        f = 1 - 0.04 * i
        c = (lo0 + hi0) / 2
        lo, hi = c + (lo0 - c) * f, c + (hi0 - c) * f
        s, b = ((hi - lo) / n).clamp_min(1e-8), lo
        for _ in range(iters):
            if zp_int:
                z = (-b / s).round().clamp(0, n)
                b = -z * s
            q = ((x - b) / s).round().clamp(0, n)
            if zp_int:
                qz = q - z
                s = ((x * qz).sum(-1, keepdim=True) / (qz * qz).sum(-1, keepdim=True).clamp_min(1e-8)).clamp_min(1e-8)
                b = -z * s
            else:
                qm, xm = q.mean(-1, keepdim=True), x.mean(-1, keepdim=True)
                s = (
                    ((q - qm) * (x - xm)).sum(-1, keepdim=True) / ((q - qm) ** 2).sum(-1, keepdim=True).clamp_min(1e-8)
                ).clamp_min(1e-8)
                b = xm - s * qm
        r = q * s + b
        e = ((r - x) ** 2).sum(-1, keepdim=True)
        k = e < err
        best = torch.where(k, r, best)
        err = torch.where(k, e, err)
    return best.reshape(w.shape)


def sym_ls(w, g, bits, grid=16):
    x = w.float().reshape(w.shape[0], -1, g)
    h = 2 ** (bits - 1)
    idx = x.abs().argmax(-1, keepdim=True)
    mx = x.gather(-1, idx)
    best, err = torch.zeros_like(x), torch.full_like(mx, torch.inf)
    for i in range(grid):
        s = mx / -h * (1 - 0.03 * i)
        s = torch.where(s == 0, torch.ones_like(s) * 1e-8, s)
        for _ in range(3):
            q = (x / s).round().clamp(-h, h - 1)
            s = (x * q).sum(-1, keepdim=True) / (q * q).sum(-1, keepdim=True).clamp_min(1e-8)
            s = torch.where(s == 0, torch.ones_like(s) * 1e-8, s)
        r = q * s
        e = ((r - x) ** 2).sum(-1, keepdim=True)
        k = e < err
        best = torch.where(k, r, best)
        err = torch.where(k, e, err)
    return best.reshape(w.shape)


def unpack(p, bits, cols):
    p = p.numpy().view(np.uint32)
    per = 32 // bits
    v = np.stack([(p >> (bits * i)) & (2**bits - 1) for i in range(per)], -1).reshape(p.shape[0], -1)[:, :cols].astype(
        np.int32
    ) - 2 ** (bits - 1)
    return torch.from_numpy(v)


def official():
    f = safe_open(int4_dir + "/model.safetensors", "pt")
    keys = set(f.keys())
    out = {}
    for n in orig:
        b = n[:-7]
        if b + ".weight_packed" not in keys:
            out[n] = f.get_tensor(n).float() if n in keys else None
            continue
        s = f.get_tensor(b + ".weight_scale").float()
        r, c = orig[n].shape
        g = c // s.shape[1]
        bits = 4 if g == 32 else 8
        q = unpack(f.get_tensor(b + ".weight_packed"), bits, c).float().reshape(r, -1, g)
        z = torch.zeros_like(s)
        if b + ".weight_zero_point" in keys:
            zt = f.get_tensor(b + ".weight_zero_point")
            z = zt.float() if zt.shape == s.shape else unpack(zt.T.contiguous(), 4, r).T.float()  # packed along rows
        out[n] = ((q - z[..., None]) * s[..., None]).reshape(r, c)
    return out


def kl():
    res = []
    for t in ("code", "prose"):
        T = json.loads((oracle / t / "meta.json").read_text())["T"]
        ids = torch.from_numpy(np.fromfile(oracle / t / "ids.i32", np.int32)).long()[None].to(D)
        ref = torch.from_numpy(np.fromfile(oracle / t / "logits.f16", np.float16).reshape(T, -1)).to(D).float()
        with torch.no_grad():
            lg = m(ids, use_cache=False).logits[0].float()
        a, b = ref.log_softmax(-1), lg.log_softmax(-1)
        k = (a.exp() * (a - b)).sum(-1)
        top1 = (ref.argmax(-1) == lg.argmax(-1)).float().mean()
        nll = torch.nn.functional.cross_entropy(lg[:-1], ids[0, 1:])
        res.append(f"{t}: KL {k.mean():.4f} p99 {k.quantile(0.99):.2f} top1 {top1:.3f} nll {nll:.4f}")
    return " | ".join(res)


def apply(fn):
    for n, p in m.named_parameters():
        if n in orig:
            p.data.copy_(orig[n] if n.startswith("lm_head") else fn(orig[n]))
            torch.mps.empty_cache()


print("bf16 baseline   ", kl(), flush=True)
off = official()
fo = safe_open(int4_dir + "/model.safetensors", "pt")
fk = set(fo.keys())
saved = {}
for n, p in m.named_parameters():
    if n in orig and off.get(n) is not None:
        if "layers.0." in n or "layers.5." in n or "layers.1.mlp" in n:
            rel = (off[n].to(D) - orig[n].float()).norm() / orig[n].float().norm()
            print("   rel.diff", n, f"{rel:.4f}")
        p.data.copy_(off[n].to(D))
    elif n in fk:
        saved[n] = p.data.clone()
        nw = fo.get_tensor(n).to(D).to(p.dtype)
        d = ((nw - p.data).float().norm() / p.data.float().norm()).item()
        if d > 0:
            print("   changed 1-D", n, f"{d:.4f}")
        p.data.copy_(nw)
print("official INT4   ", kl(), flush=True)
for n, p in m.named_parameters():
    if n in saved:
        p.data.copy_(saved[n])
if len(sys.argv) > 4:
    sys.exit()
for name, fn in {
    "mlx affine g64 4.5bpw": lambda w: minmax(w, 64, 4),
    "sym_ls g32 4.5bpw": lambda w: sym_ls(w, 32, 4),
    "asym_ls g32 zp4 4.625bpw": lambda w: asym_ls(w, 32, 4, zp_int=True),
    "asym_ls g32 5bpw": lambda w: asym_ls(w, 32, 4),
    "asym_ls g64 4.5bpw": lambda w: asym_ls(w, 64, 4),
}.items():
    apply(fn)
    print(f"{name:25s}", kl(), flush=True)
for name, h in {
    "+ head sym_ls g32 4b": lambda w: sym_ls(w, 32, 4),
    "+ head asym g32 8b": lambda w: minmax(w, 32, 8),
}.items():
    for n, p in m.named_parameters():
        if n in orig:
            p.data.copy_(h(orig[n]) if n.startswith("lm_head") else orig[n])
    print(f"bf16 body {name:20s}", kl(), flush=True)
