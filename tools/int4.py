"""Reader for the official Nanbeige INT4 checkpoint (compressed-tensors pack-quantized)."""

import numpy as np
import torch
from safetensors import safe_open


def unpack(p, bits, n):
    p = p.contiguous().numpy().view(np.uint32)
    per = 32 // bits
    return (
        np.stack([(p >> (bits * i)) & (2**bits - 1) for i in range(per)], -1)
        .reshape(p.shape[0], -1)[:, :n]
        .astype(np.uint8)
    )


class Int4:
    def __init__(self, d):
        self.f = safe_open(f"{d}/model.safetensors", "pt")
        self.keys = set(self.f.keys())

    def quantized(self, base):
        return base + ".weight_packed" in self.keys

    def get(self, base):
        """-> bits, q uint8 [O,I] (unsigned code), scale bf16 tensor [O,G], zp uint8 [O,G] (unsigned code)"""
        rows, cols = self.f.get_tensor(base + ".weight_shape").tolist()
        s = self.f.get_tensor(base + ".weight_scale")
        g = cols // s.shape[1]
        bits = {32: 4, 128: 8}[g]
        q = unpack(self.f.get_tensor(base + ".weight_packed"), bits, cols)
        if base + ".weight_zero_point" in self.keys and bits == 4:
            z = unpack(self.f.get_tensor(base + ".weight_zero_point").T, 4, rows).T
        else:
            z = np.full(s.shape, 2 ** (bits - 1), np.uint8)
        return bits, q, s, z

    def dequant(self, base):
        _, q, s, z = self.get(base)
        x = (
            torch.from_numpy(q.astype(np.float32)).reshape(*s.shape, -1)
            - torch.from_numpy(z.astype(np.float32))[..., None]
        )
        return (x * s.float()[..., None]).reshape(q.shape)
