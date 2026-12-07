"""Dependency-free ConvNeXt-Tiny with timm-compatible parameter names.

Used on HP (no timm/torchvision in the locked env) to load the DINOv3 ConvNeXt-Tiny
weights (`convnext_tiny.dinov3_lvd1689m`, sha a7637753...) with strict=True, and checked
against Dell's archived pre-logit features before any training.
"""
import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias, self.eps).permute(0, 3, 1, 2)


class Mlp(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.conv_dw = nn.Conv2d(d, d, 7, padding=3, groups=d)
        self.norm = nn.LayerNorm(d, eps=1e-6)
        self.mlp = Mlp(d)
        self.gamma = nn.Parameter(torch.full((d,), 1e-6))

    def forward(self, x):
        y = self.conv_dw(x).permute(0, 2, 3, 1)
        y = self.mlp(self.norm(y)) * self.gamma
        return x + y.permute(0, 3, 1, 2)


class Stage(nn.Module):
    def __init__(self, cin, cout, depth):
        super().__init__()
        self.downsample = nn.Identity() if cin == cout else nn.Sequential(LayerNorm2d(cin, eps=1e-6), nn.Conv2d(cin, cout, 2, 2))
        self.blocks = nn.Sequential(*[Block(cout) for _ in range(depth)])

    def forward(self, x):
        return self.blocks(self.downsample(x))


class Head(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = LayerNorm2d(d, eps=1e-6)


class ConvNeXtTiny(nn.Module):
    def __init__(self, depths=(3, 3, 9, 3), dims=(96, 192, 384, 768)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, dims[0], 4, 4), LayerNorm2d(dims[0], eps=1e-6))
        cins = (dims[0],) + dims[:-1]
        self.stages = nn.Sequential(*[Stage(i, o, d) for i, o, d in zip(cins, dims, depths)])
        self.norm_pre = nn.Identity()
        self.head = Head(dims[-1])
        self.num_features = dims[-1]

    def pre_logits(self, x):
        x = self.norm_pre(self.stages(self.stem(x)))
        return self.head.norm(x.mean((2, 3), keepdim=True)).flatten(1)


def read_safetensors(path):
    """Minimal reader for the safetensors format (no extra dependency)."""
    import json, struct
    import numpy as np
    raw = open(path, "rb").read()
    n = struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8:8 + n]); body = memoryview(raw)[8 + n:]
    dt = {"F32": np.float32, "F16": np.float16}
    out = {}
    for k, v in head.items():
        if k == "__metadata__": continue
        a, b = v["data_offsets"]
        out[k] = torch.from_numpy(np.frombuffer(body[a:b], dtype=dt[v["dtype"]]).reshape(v["shape"]).copy()).float()
    return out


def load_dinov3(path):
    m = ConvNeXtTiny()
    m.load_state_dict(read_safetensors(path), strict=True)
    return m
