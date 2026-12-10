"""Dump reference activations from the official Nanbeige PyTorch code (f32, full sequence, no KV cache).

usage: oracle.py MODEL_DIR OUT_DIR TEXT_FILE... 
Set INT4=<dir of Nanbeige4.3-3B-INT4> to evaluate the dequantized official INT4 weights instead.
For each text: ids.i32, hidden.f32 [44+2, T, H] for short texts, logits.f16 [T, V].
"""
import os, sys, pathlib, json, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, out = sys.argv[1], pathlib.Path(sys.argv[2])
tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
if os.environ.get("INT4"):
    from int4 import Int4
    ck = Int4(os.environ["INT4"])
    for n, p in m.named_parameters():
        b = n.removesuffix(".weight"); p.data.copy_(ck.dequant(b) if ck.quantized(b) else ck.f.get_tensor(n).float())
zmax = {}
for i, l in enumerate(m.model.layers):
    l.mlp.down_proj.register_forward_pre_hook(lambda _m, a, i=i: zmax.__setitem__(i, max(zmax.get(i, 0), a[0].abs().max().item())))
    l.self_attn.q_proj.register_forward_pre_hook(lambda _m, a: zmax.__setitem__("qin", max(zmax.get("qin", 0), a[0].abs().max().item())))
    l.mlp.up_proj.register_forward_pre_hook(lambda _m, a: zmax.__setitem__("gin", max(zmax.get("gin", 0), a[0].abs().max().item())))
    l.self_attn.o_proj.register_forward_pre_hook(lambda _m, a: zmax.__setitem__("oin", max(zmax.get("oin", 0), a[0].abs().max().item())))
caps = []
m.model.embed_tokens.register_forward_hook(lambda _m, _i, o: caps.append(("embed", o)))
for i, l in enumerate(m.model.layers):
    l.register_forward_hook(lambda _m, _i, o, i=i: caps.append((f"layer{i}", o[0])))
m.model.norm.register_forward_hook(lambda _m, _i, o: caps.append(("norm", o)))
for f in sys.argv[3:]:
    f = pathlib.Path(f); d = out / f.stem; d.mkdir(parents=True, exist_ok=True)
    ids = tok(f.read_text(), add_special_tokens=False)["input_ids"][:1024]
    caps.clear()
    with torch.no_grad():
        logits = m(torch.tensor([ids]), use_cache=False).logits[0]
    np.array(ids, np.int32).tofile(d / "ids.i32")
    logits.numpy().astype(np.float16).tofile(d / "logits.f16")
    names = [n for n, _ in caps]
    if len(ids) <= 128:
        torch.stack([o[0] for _, o in caps]).numpy().tofile(d / "hidden.f32")
    (d / "meta.json").write_text(json.dumps({"T": len(ids), "names": names}))
    nll = torch.nn.functional.cross_entropy(logits[:-1], torch.tensor(ids[1:])).item()
    print(f.stem, "T", len(ids), "nll %.4f" % nll, "argmax tail", logits[-3:].argmax(-1).tolist())
    if len(ids) <= 128:
        print("  max|h|:", " ".join(f"{n}={o.abs().max():.0f}" for n, o in caps))
print("max |input|:", {k: round(v, 1) for k, v in zmax.items()})
