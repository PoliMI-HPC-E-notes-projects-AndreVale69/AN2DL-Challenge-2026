"""Dependency-free PyTorch port of the SigLIP / SigLIP 2 (fixed-resolution) vision tower, 2026-12-05.

Mirrors transformers' SiglipVisionTransformer (model_type 'siglip', default vision_config: width 768, 12 layers, 12 heads,
MLP 3072, gelu_pytorch_tanh, LayerNorm eps 1e-6, patch 16, image 224 -> 14x14 = 196 tokens, no CLS token) so that the
official google/siglip2-base-patch16-224 safetensors load with strict=True and no transformers/timm dependency in the locked
training env. Pooling = the pretrained multi-head attention-pooling ('MAP') head: one learned probe query attends over the
196 patch tokens. Parity against transformers is checked by check_parity.py in a separate throwaway venv.
"""
import torch
from torch import nn
from torch.nn import functional as F

D, L, H, M, P, S, EPS = 768, 12, 12, 3072, 16, 224, 1e-6


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(D, D) for _ in range(4))

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = (p(x).view(b, n, H, D // H).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        return self.out_proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, D))


class MLP(nn.Module):
    def __init__(self):
        super().__init__(); self.fc1, self.fc2 = nn.Linear(D, M), nn.Linear(M, D)

    def forward(self, x): return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_norm1, self.layer_norm2 = nn.LayerNorm(D, eps=EPS), nn.LayerNorm(D, eps=EPS)
        self.self_attn, self.mlp = Attn(), MLP()

    def forward(self, x):
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class Embeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = nn.Conv2d(3, D, P, P)
        self.position_embedding = nn.Embedding((S // P) ** 2, D)
        self.register_buffer("position_ids", torch.arange((S // P) ** 2), persistent=False)

    def forward(self, x):
        return self.patch_embedding(x).flatten(2).transpose(1, 2) + self.position_embedding(self.position_ids)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__(); self.layers = nn.ModuleList(Block() for _ in range(L))


class MAPHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.probe = nn.Parameter(torch.zeros(1, 1, D))
        self.attention = nn.MultiheadAttention(D, H, batch_first=True)
        self.layernorm = nn.LayerNorm(D, eps=EPS); self.mlp = MLP()

    def forward(self, x):
        h = self.attention(self.probe.expand(x.shape[0], -1, -1), x, x, need_weights=False)[0]
        return (h + self.mlp(self.layernorm(h)))[:, 0]


class SiglipVision(nn.Module):
    """forward(x[B,3,224,224], normalised with mean=std=0.5) -> pooled [B,768] (same as transformers pooler_output)."""

    def __init__(self):
        super().__init__()
        self.embeddings, self.encoder = Embeddings(), Encoder()
        self.post_layernorm = nn.LayerNorm(D, eps=EPS); self.head = MAPHead()

    def tokens(self, x, upto=L):
        z = self.embeddings(x)
        for b in self.encoder.layers[:upto]: z = b(z)
        return z

    def finish(self, z, start):
        for b in self.encoder.layers[start:]: z = b(z)
        return self.head(self.post_layernorm(z))

    def forward(self, x): return self.finish(self.embeddings(x), 0)


def load_vision_state(path):
    """Read only the vision_model.* tensors from the official safetensors file (plain struct/json parser, no dependency)."""
    import json, struct
    import numpy as np
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); base = 8 + n; sd = {}
        for k, v in hdr.items():
            if not k.startswith("vision_model."): continue
            assert v["dtype"] == "F32", (k, v["dtype"]); a, b = v["data_offsets"]; f.seek(base + a)
            sd[k[len("vision_model."):]] = torch.from_numpy(np.frombuffer(f.read(b - a), np.float32).reshape(v["shape"]).copy())
    return sd
