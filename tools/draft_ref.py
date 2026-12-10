"""Reference DFlash2 drafter in PyTorch. Measures teacher-forced acceptance on a token stream.
usage: draft_ref.py BF16_DIR DRAFT_DIR INT4_DIR IDS_FILE N_PROMPT"""
import sys, json, numpy as np, torch, torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM
sys.path.insert(0, __file__.rsplit("/", 1)[0]); from int4 import Int4
D = "mps"; base, dd, i4, idf, P0 = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
ids = torch.tensor([int(x) for x in open(idf).read().split()])
m = AutoModelForCausalLM.from_pretrained(base, trust_remote_code=True, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
ck = Int4(i4)
for n, p in m.named_parameters(): b = n.removesuffix(".weight"); p.data.copy_(ck.dequant(b) if ck.quantized(b) else ck.f.get_tensor(n).float())
m.to(D); outs = []
for l in m.model.layers: l.register_forward_hook(lambda _m, _i, o: outs.append(o[0][0].clone()))
with torch.no_grad(): lg = m(ids[None].to(D), use_cache=False).logits[0]
print("target self-agreement", (lg[P0 - 1:-1].argmax(-1).cpu() == ids[P0:]).float().mean().item())
f = safe_open(dd + "/model.safetensors", "pt"); W = {k: f.get_tensor(k).float().to(D) for k in f.keys()}; inv = (1.2e8 ** (-torch.arange(0, 128, 2).float() / 128)).to(D)
emb, head = m.model.embed_tokens.weight, m.lm_head.weight
rms = lambda x, w, e=1e-5: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + e) * w
def rope(x, pos): a = pos[:, None].float() * inv; a = torch.cat([a, a], -1)[:, None]; r = torch.cat([-x[..., 64:], x[..., :64]], -1); return x * a.cos() + r * a.sin()
def conv(x, d, b): o = (b[0] + d[:, 0].repeat_interleave(16, -1)) * x; s = F.pad(x[:-1], (0, 0, 1, 0)); return o + (b[1] + d[:, 1].repeat_interleave(16, -1)) * s
def run(taps_ids, W, tag, off=0):
    ctx = rms(torch.cat([outs[i + off] for i in taps_ids], -1) @ W["fc.weight"].T, W["hidden_norm.weight"]); acc = []; first = []
    for P in range(P0, len(ids) - 8, 5):
        h = emb[torch.tensor([ids[P].item()] + [166143] * 7, device=D)]; pc, pb = torch.arange(P, device=D), torch.arange(P, P + 8, device=D)
        for l in range(5):
            g = lambda n: W[f"layers.{l}.{n}"]; A = "self_attn."
            x = rms(h, g("input_layernorm.weight")); d = (x @ g("attention_conv.kernel_projection.weight").T).view(8, 2, 2, 192); x = conv(x, d[:, 0], g("attention_conv.base_kernel")[0])
            kv = lambda t, p: (rope(rms((t @ g(A + "k_proj.weight").T).view(-1, 8, 128), g(A + "k_norm.weight")), p), (t @ g(A + "v_proj.weight").T).view(-1, 8, 128))
            q = rope(rms((x @ g(A + "q_proj.weight").T).view(8, 48, 128), g(A + "q_norm.weight")), pb); kc, vc = kv(ctx[:P], pc); kb, vb = kv(x, pb)
            K, V = (torch.cat(t).repeat_interleave(6, 1).transpose(0, 1)[None] for t in ((kc, kb), (vc, vb)))
            o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], K, V)[0].transpose(0, 1).reshape(8, -1) @ g(A + "o_proj.weight").T; h = h + conv(o, d[:, 1], g("attention_conv.base_kernel")[1])
            x = rms(h, g("post_attention_layernorm.weight")); d = (x @ g("mlp_conv.kernel_projection.weight").T).view(8, 2, 2, 192); x = conv(x, d[:, 0], g("mlp_conv.base_kernel")[0])
            x = (F.silu(x @ g("mlp.gate_proj.weight").T) * (x @ g("mlp.up_proj.weight").T)) @ g("mlp.down_proj.weight").T; h = h + conv(x, d[:, 1], g("mlp_conv.base_kernel")[1])
        h = rms(h, W["norm.weight"]); u, c = (h[1:] @ head.T).topk(16, -1); z = h[1:] @ W["candidate_selector.hidden_projection.weight"].T; prev = ids[P].item(); n = 0; ok = True
        for i in range(7):
            s = u[i] + (W["candidate_selector.predecessor_codebook"][prev] * z[i] * W["candidate_selector.successor_codebook"][c[i]]).sum(-1); prev = c[i][s.argmax()].item()
            ok = ok and prev == ids[P + 1 + i].item(); n += ok
        acc.append(n + 1)
    print(f"{tag:34s} mean tokens/step {np.mean(acc):.2f}", flush=True)
T = [1, 10, 22, 32, 40]
if len(sys.argv) > 6:   # dump the per-layer residual stream of the first block for tests/draftprobe
    dump = []; _conv = conv; calls = [0]
    _rms = rms
    def rms(x, w, e=1e-5):
        if x.shape == (8, 3072): dump.append(x.cpu())
        return _rms(x, w, e)
    idsf = ids; ids = ids[:P0 + 13]
    with torch.no_grad(): run(T, W, "dump")
    torch.stack(dump).numpy().tofile(sys.argv[6]); print("dumped", len(dump)); sys.exit()
with torch.no_grad():
    run(T, W, "f32, output of layer id"); run(T, W, "f32, input of layer id", -1)
    def q8(w, g=128): x = w.reshape(w.shape[0], -1, g); s = x.abs().amax(-1, keepdim=True) / 127; return ((x / s.clamp_min(1e-9)).round() * s).reshape(w.shape)
    run(T, {k: q8(v) if v.dim() == 2 and "codebook" not in k and "selector" not in k else v for k, v in W.items()}, "8-bit everything"); run(T, {**W, "fc.weight": q8(W["fc.weight"])}, "8-bit fc only")
