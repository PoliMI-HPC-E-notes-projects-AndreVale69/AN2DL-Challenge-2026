"""Wave 8 residual C4 group-equivariant CNN (ResGC4). All weights randomly initialised.

Extends the existing X58 C4 modules in src/x58/architectures/symmetry.py (LiftC4, GroupConvC4, GroupBN are
imported unchanged, not reimplemented). New here:
  * GroupConv1x1C4  - 1x1 group convolution for projection skips (relative-orientation weight sharing).
  * EquivariantDown - spatial downsampling applied identically to every orientation plane, either
                      ordinary 2x2 max pooling or an anti-aliased "max(3x3, stride 1) -> fixed binomial blur
                      (4-tap [1,3,3,1] outer product) stride 2" operator, implemented independently from the
                      description in Zhang (2019, arXiv:1904.11486). The even 4-tap kernel with symmetric
                      padding 1 samples output o at input centre 2o+0.5, so on even grids the sampling lattice
                      is mapped to itself by quarter turns -> exact C4 equivariance (a 3-tap stride-2 blur would
                      sample at 2o, which a quarter turn maps to an odd index and breaks exactness).
  * ResGC4Block     - post-activation residual block of two 3x3 group convs with shared-over-orientation BN.
  * ResGC4Net       - lift -> 4 residual stages (widths per orientation 16,32,64,64; i.e. half of the
                      Shared C4 encoder widths 32,64,128,128, which matches its parameter count and is within
                      ~1.2x its multiply-accumulates) -> orientation + spatial mean pooling -> dropout -> linear.

Group action (same convention as symmetry.py): T_r f[g,u] = f[g-r, R_-r u]. Feature tensors B x 4 x C x H x W.
Pointwise ReLU and orientation-shared BN commute with the regular-representation permutation, so every
layer is C4-equivariant; the final mean over (orientation, space) is C4-invariant.
References: Cohen & Welling 2016 (arXiv:1602.07576, group convolutions); Weiler & Cesa 2019
(arXiv:1911.08251, general E(2)-steerable CNNs; we use only the C4 regular representation);
Zhang 2019 (arXiv:1904.11486, anti-aliased downsampling). No source code copied from these works.
Reflections are NOT built in (C4 only), by protocol.
"""
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / 'src/x58/architectures'))
from symmetry import LiftC4, GroupConvC4, GroupBN  # noqa: E402  (existing, unchanged)


class GroupConv1x1C4(nn.Module):
    """G->G 1x1 group convolution. W[g,h] = W_base[(h-g) mod 4] (spatial rotation of a 1x1 kernel is trivial)."""
    def __init__(self, cin, cout):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(cout, 4, cin))
        nn.init.kaiming_uniform_(self.weight.view(cout, 4 * cin, 1, 1), a=5 ** .5)

    def forward(self, x):
        b, _, c, h, w = x.shape
        k = torch.cat([torch.cat([self.weight[:, (j - g) % 4] for j in range(4)], dim=1) for g in range(4)], dim=0)
        y = F.conv2d(x.reshape(b, 4 * c, h, w), k[..., None, None])
        return y.reshape(b, 4, self.weight.shape[0], h, w)


class EquivariantDown(nn.Module):
    """Stride-2 spatial downsampling applied to every (orientation, channel) plane identically."""
    def __init__(self, mode):
        super().__init__()
        assert mode in ('max', 'maxblur')
        self.mode = mode
        v = torch.tensor([1., 3., 3., 1.])
        self.register_buffer('kernel', (torch.outer(v, v) / v.sum() ** 2)[None, None], persistent=False)

    def forward(self, x):
        b, g, c, h, w = x.shape
        assert h % 2 == 0 and w % 2 == 0 and h == w, 'exact C4 requires even square maps'
        z = x.reshape(b * g * c, 1, h, w)
        if self.mode == 'max':
            z = F.max_pool2d(z, 2)
        else:
            z = F.max_pool2d(z, 3, stride=1, padding=1)            # centred window: rotation-equivariant
            z = F.conv2d(z, self.kernel, stride=2, padding=1)      # fixed symmetric low-pass, aligned lattice
        return z.reshape(b, g, c, *z.shape[-2:])


class ResGC4Block(nn.Module):
    def __init__(self, cin, cout, down):
        super().__init__()
        self.c1 = GroupConvC4(cin, cout); self.b1 = GroupBN(cout)
        self.c2 = GroupConvC4(cout, cout); self.b2 = GroupBN(cout)
        self.skip = nn.Identity() if cin == cout else nn.Sequential(GroupConv1x1C4(cin, cout), GroupBN(cout))
        self.down = EquivariantDown(down)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return self.down(F.relu(y + self.skip(x)))


class ResGC4Net(nn.Module):
    def __init__(self, widths=(16, 32, 64, 64), down='maxblur', dropout=.3, n_classes=10):
        super().__init__()
        self.lift = LiftC4(3, widths[0]); self.bn = GroupBN(widths[0])
        blocks, prev = [], widths[0]
        for c in widths:
            blocks.append(ResGC4Block(prev, c, down)); prev = c
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(prev, n_classes))

    def features(self, x):                      # B x 3 x H x W -> B x 4 x C x H/16 x W/16 (equivariant)
        return self.blocks(F.relu(self.bn(self.lift(x))))

    def forward(self, x):
        return self.head(self.features(x).mean((1, 3, 4)))


def make(arch):
    """arch: 'resgc4' (anti-aliased, primary) | 'resgc4_max' (ordinary 2x2 max pooling ablation)."""
    if arch == 'resgc4':
        return ResGC4Net(down='maxblur')
    if arch == 'resgc4_max':
        return ResGC4Net(down='max')
    raise ValueError(arch)
