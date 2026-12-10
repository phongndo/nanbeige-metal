"""Repack Nanbeige4.3-3B (official INT4 body) + DFlash2 drafter into one mmap-able .nbm file.

usage: convert.py BF16_DIR INT4_DIR DRAFT_DIR OUT.nbm [--draft-bits 4|8]

Body weights are repacked losslessly from the vendor's calibrated INT4 checkpoint. lm_head is shipped as bf16 by
the vendor; we keep those rows for exact rescoring and add a 4-bit copy used only to shortlist candidates.
See src/shaders/qmm.metal for the layout.
"""

import argparse
import json
import struct

import numpy as np
import torch
from int4 import Int4
from safetensors import safe_open

ALIGN = 16384
LANE_ROW = [((lane >> 4) & 1) * 4 + ((lane >> 1) & 3) for lane in range(32)]
LANE_PAIR = [(((lane >> 3) & 1) * 4 + (lane & 1) * 2) // 2 for lane in range(32)]


class Writer:
    def __init__(self, path):
        self.path, self.t, self.blobs, self.off = path, {}, [], 0

    def add(self, name, arr, **meta):
        arr = np.ascontiguousarray(arr)
        self.t[name] = dict(offset=self.off, bytes=arr.nbytes, **meta)
        self.blobs.append(arr)
        self.off += (arr.nbytes + ALIGN - 1) // ALIGN * ALIGN

    def save(self, config):
        h = json.dumps({"config": config, "tensors": self.t}).encode()
        base = (12 + len(h) + ALIGN - 1) // ALIGN * ALIGN
        with open(self.path, "wb") as f:
            f.write(b"NBM1" + struct.pack("<II", base, len(h)) + h)
            for m, a in zip(self.t.values(), self.blobs, strict=True):
                f.seek(base + m["offset"])
                f.write(a.tobytes())
            f.truncate(base + self.off)


def bf16(t):
    return t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)


def add_matrix(w, name, bits, q, s, z, R, order=None):
    """q uint8 codes [O,I]; s bf16 [O,G]; z uint8 [O,G]."""
    if order is not None:
        q, s, z = q[order], s[torch.from_numpy(order)], z[order]
    rows, cols = q.shape
    T, G, SG = rows // (8 * R), cols // 32, s.shape[1]
    assert rows == T * 8 * R and cols == G * 32
    x = q.reshape(T, R, 8, G, 4, 8).transpose(0, 3, 1, 2, 4, 5)[:, :, :, LANE_ROW, LANE_PAIR]  # [T,G,R,lane,8]
    if bits == 4:
        W = np.zeros(x.shape[:-1], np.uint32)
        for n in range(8):
            W |= x[..., n].astype(np.uint32) << (4 * n)
        zz = z.reshape(T, R, 8, G).transpose(0, 3, 1, 2)
        Z = np.zeros(zz.shape[:-1], np.uint32)
        for n in range(8):
            Z |= zz[..., n].astype(np.uint32) << (4 * n)
        w.add(name + ".Z", Z)
    else:
        assert (z == 128).all()
        W = (x.astype(np.int16) - 128).astype(np.int8)
    w.add(name + ".W", W, bits=bits, O=rows, I=cols, R=R)
    w.add(name + ".S", bf16(s).reshape(T, R, 8, SG).transpose(0, 3, 1, 2))


def quant4(w, g=32, grid=14, iters=6):
    """Affine 4-bit with integer zero point: clip-range grid search + alternating least squares."""
    dev = "mps"
    out = []
    for c in w.float().split(16384):
        x = c.to(dev).reshape(c.shape[0], -1, g)
        lo0, hi0 = x.amin(-1, keepdim=True).clamp_max(0), x.amax(-1, keepdim=True).clamp_min(0)
        best: list[torch.Tensor] = []
        for i in range(grid):
            f = 1 - 0.035 * i
            s = ((hi0 - lo0) * f / 15).clamp_min(1e-8)
            z = (-lo0 * f / s).round().clamp(0, 15)
            for _ in range(iters):
                q = (x / s + z).round().clamp(0, 15)
                d = q - z
                s = ((x * d).sum(-1, keepdim=True) / (d * d).sum(-1, keepdim=True).clamp_min(1e-8)).clamp_min(1e-8)
                z = (q.mean(-1, keepdim=True) - x.mean(-1, keepdim=True) / s).round().clamp(0, 15)
            s = s.to(torch.bfloat16).float()
            q = (x / s + z).round().clamp(0, 15)
            e = (((q - z) * s - x) ** 2).sum(-1, keepdim=True)
            if best:
                k = e < best[3]
                best = [torch.where(k, a, b) for a, b in zip((q, s, z, e), best, strict=True)]
            else:
                best = [q, s, z, e]
        q, s, z, _ = best
        out.append((q.to(torch.uint8).reshape(c.shape).cpu(), s[..., 0].cpu(), z[..., 0].to(torch.uint8).cpu()))
    q, s, z = (torch.cat(t) for t in zip(*out, strict=True))
    return 4, q.numpy(), s.to(torch.bfloat16), z.numpy()


def quant8(w, g=128):
    x = w.float().reshape(w.shape[0], -1, g)
    s = (x.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-8).to(torch.bfloat16).float()
    q = (x / s).round().clamp(-127, 127) + 128
    return (
        8,
        q.to(torch.uint8).reshape(w.shape).numpy(),
        s[..., 0].to(torch.bfloat16),
        np.full(s.shape[:2], 128, np.uint8),
    )


def cat(parts):
    return (
        parts[0][0],
        np.concatenate([p[1] for p in parts]),
        torch.cat([p[2] for p in parts]),
        np.concatenate([p[3] for p in parts]),
    )


def blocks(starts):
    return np.concatenate([np.arange(s, s + 8) for s in starts])


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def add_tokenizer(w, d):
    t = read_json(d + "/tokenizer.json")
    m = t["model"]
    V = m["vocab"]
    added = {a["content"]: a["id"] for a in t["added_tokens"]}
    assert (
        m["type"] == "BPE"
        and m["byte_fallback"]
        and t["normalizer"] is None
        and t["pre_tokenizer"]["prepend_scheme"] == "first"
        and not t["pre_tokenizer"]["split"]
    )
    words = {i: s for s, i in V.items()} | {i: s for s, i in added.items()}
    n = max(words) + 1
    enc = [words.get(i, "").encode() for i in range(n)]
    w.add("tok.off", np.cumsum([0] + [len(x) for x in enc]).astype(np.uint32))
    w.add("tok.bytes", np.frombuffer(b"".join(enc), np.uint8))
    mg = [x.split(" ") if isinstance(x, str) else x for x in m["merges"]]
    w.add("tok.merges", np.array([(V[a], V[b], V[a + b]) for a, b in mg], np.uint32))
    return {"size": n, "merges": len(mg), "added": added}


def main():
    ap = argparse.ArgumentParser()
    for x in ("bf16", "int4", "draft", "out"):
        ap.add_argument(x)
    ap.add_argument("--draft-bits", type=int, default=4)
    a = ap.parse_args()
    cfg, dcfg = read_json(a.bf16 + "/config.json"), read_json(a.draft + "/config.json")
    ck = Int4(a.int4)
    w = Writer(a.out)
    V = cfg["vocab_size"]
    nq, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    F = cfg["intermediate_size"]
    # RoPE pairs dim i with i+64: keep both halves in the same tile so the kernel can rotate in place.
    o_qkv = blocks(
        [h * hd + off for h in range(nq + 2 * nkv) for j in range(0, hd // 2, 8) for off in (j, j + hd // 2)]
    )
    o_gu = blocks([i + off for i in range(0, F, 8) for off in (0, F)])

    def layer(p, get, norm, i):
        add_matrix(w, f"{p}{i}.qkv", *cat([get(f"layers.{i}.self_attn.{x}_proj") for x in "qkv"]), 4, o_qkv)
        add_matrix(w, f"{p}{i}.o", *get(f"layers.{i}.self_attn.o_proj"), 2)
        add_matrix(w, f"{p}{i}.gu", *cat([get(f"layers.{i}.mlp.{x}_proj") for x in ("gate", "up")]), 4, o_gu)
        add_matrix(w, f"{p}{i}.down", *get(f"layers.{i}.mlp.down_proj"), 2)
        w.add(f"{p}{i}.n1", bf16(norm(f"layers.{i}.input_layernorm.weight")))
        w.add(f"{p}{i}.n2", bf16(norm(f"layers.{i}.post_attention_layernorm.weight")))

    for i in range(cfg["num_hidden_layers"]):
        layer("t", lambda n: ck.get("model." + n), lambda n: ck.f.get_tensor("model." + n), i)
        print("target layer", i, flush=True)
    w.add("norm", bf16(ck.f.get_tensor("model.norm.weight")))
    head = ck.f.get_tensor("lm_head.weight")
    w.add("embed", bf16(ck.f.get_tensor("model.embed_tokens.weight")))
    w.add("head16", bf16(head))
    add_matrix(w, "head", *quant4(head), 4)
    print("head", flush=True)
    d = safe_open(a.draft + "/model.safetensors", "pt")
    qd = quant4 if a.draft_bits == 4 else quant8
    for i in range(dcfg["num_hidden_layers"]):
        layer("d", lambda n: qd(d.get_tensor(n + ".weight")), d.get_tensor, i)
        for c in ("attention_conv", "mlp_conv"):
            add_matrix(w, f"d{i}.{c}.proj", *quant8(d.get_tensor(f"layers.{i}.{c}.kernel_projection.weight")), 2)
            w.add(f"d{i}.{c}.base", bf16(d.get_tensor(f"layers.{i}.{c}.base_kernel")))
        for n in "qk":
            w.add(f"d{i}.{n}norm", bf16(d.get_tensor(f"layers.{i}.self_attn.{n}_norm.weight")))
        print("draft layer", i, flush=True)
    add_matrix(w, "d.fc", *quant8(d.get_tensor("fc.weight")), 2)
    w.add("d.hidden_norm", bf16(d.get_tensor("hidden_norm.weight")))
    w.add("d.norm", bf16(d.get_tensor("norm.weight")))
    s = "candidate_selector."
    w.add("d.pred", bf16(d.get_tensor(s + "predecessor_codebook")))
    w.add("d.succ", bf16(d.get_tensor(s + "successor_codebook")))
    w.add("d.hproj", bf16(d.get_tensor(s + "hidden_projection.weight")))
    dc = dcfg["dflash_config"]
    w.save(
        {
            "tokenizer": add_tokenizer(w, a.bf16),
            "hidden": cfg["hidden_size"],
            "ffn": F,
            "n_q": nq,
            "n_kv": nkv,
            "head_dim": hd,
            "layers": cfg["num_hidden_layers"],
            "loops": cfg["num_loops"],
            "vocab": V,
            "eps": cfg["rms_norm_eps"],
            "rope_theta": cfg["rope_theta"],
            "eos": cfg["eos_token_id"],
            "draft_layers": dcfg["num_hidden_layers"],
            "block": dcfg["block_size"],
            "taps": dc["target_layer_ids"],
            "mask_token": dc["mask_token_id"],
            "sel_rank": dc["selector_rank"],
            "sel_k": dc["selector_top_k"],
            "conv_group": dc["conv_group_size"],
        }
    )


if __name__ == "__main__":
    main()
