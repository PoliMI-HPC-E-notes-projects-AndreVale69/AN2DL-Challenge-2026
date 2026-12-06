"""Compact Haar, finite-group convolution and multiscale models."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def haar(x):
    """Orthonormal LL, LH, HL, HH on non-overlapping 2x2 cells."""
    if x.shape[-2] % 2 or x.shape[-1] % 2:
        raise ValueError('Haar requires even spatial dimensions')
    a = x[..., ::2, ::2]
    b = x[..., ::2, 1::2]
    c = x[..., 1::2, ::2]
    d = x[..., 1::2, 1::2]
    return tuple(t * .5 for t in (a+b+c+d, a-b+c-d, a+b-c-d, a-b-c+d))


def noise_normalize(x):
    border = torch.cat([x[..., :8, :].flatten(2), x[..., -8:, :].flatten(2),
                        x[..., 8:-8, :8].flatten(2), x[..., 8:-8, -8:].flatten(2)], -1)
    sky = border.median(-1, keepdim=True).values
    sigma = (border - sky).abs().median(-1, keepdim=True).values * 1.4826
    return torch.asinh((x - sky[..., None]) / (3 * sigma[..., None].clamp_min(.01)))


def conv_block(source, target, kernel=3, stride=1):
    return nn.Sequential(nn.Conv2d(source, target, kernel, stride, kernel // 2, bias=False),
                         nn.GroupNorm(4, target), nn.GELU())


class HaarClassifier(nn.Module):
    def __init__(self, levels=1, noise=False):
        super().__init__()
        self.levels = levels
        self.noise = noise
        self.stem = conv_block(3, 16, stride=2)
        self.mix = conv_block(64, 32, 1)
        self.second = conv_block(128, 32, 1) if levels == 2 else nn.Identity()
        self.encoder = nn.Sequential(conv_block(32, 48, stride=2), conv_block(48, 64, stride=2),
                                     conv_block(64, 64), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(64, 10)

    def embed(self, x):
        x = self.stem(noise_normalize(x) if self.noise else x)
        x = self.mix(torch.cat(haar(x), dim=1))
        if self.levels == 2:
            x = self.second(torch.cat(haar(x), dim=1))
        return self.encoder(x)

    def forward(self, x):
        return self.head(self.embed(x))


def action(x, g, rotations=4):
    k = g % rotations
    if k * 4 % rotations == 0:
        r = torch.rot90(x, (k * 4) // rotations, (-2, -1))
    else:
        # grid_sample rotates around the centre with bilinear, zero-padded sampling.
        # The exact finite group acts on orientations; spatial interpolation is approximate.
        theta = 2 * np.pi * k / rotations
        matrix = [[np.cos(theta), -np.sin(theta), 0.],
                  [np.sin(theta), np.cos(theta), 0.]]
        shape = x.shape
        plane = x.float().reshape(-1, 1, *shape[-2:])
        affine = torch.tensor(matrix, device=x.device, dtype=torch.float32)[None]
        grid = F.affine_grid(affine, (1, 1, *shape[-2:]), align_corners=False)
        r = F.grid_sample(plane, grid.expand(len(plane), -1, -1, -1),
                          align_corners=False).reshape(shape).to(x.dtype)
    return r.flip(-1) if g >= rotations else r


def product(a, b, rotations=4):
    """Index for action(a) composed with action(b), where F follows R."""
    af, bf = a // rotations, b // rotations
    return ((-1 if bf else 1) * (a % rotations) + b % rotations) % rotations + rotations * (af ^ bf)


def relative_orientations(g, rotations):
    return [next(h for h in range(2 * rotations) if product(g, h, rotations) == k)
            for k in range(2 * rotations)]


def group_action(x, g, rotations=4):
    return action(x[:, :, relative_orientations(g, rotations)], g, rotations)


class GroupConv(nn.Module):
    """Lift a plane, or convolve over relative dihedral orientations and offsets."""
    def __init__(self, inputs, outputs, lift=False, rotations=4):
        super().__init__()
        self.inputs, self.outputs, self.lift = inputs, outputs, lift
        self.rotations = rotations
        self.order = 2 * rotations
        self.weight = nn.Parameter(torch.empty(outputs, inputs, 1 if lift else self.order, 3, 3))
        nn.init.kaiming_uniform_(self.weight, a=5**.5)
        self.relative = [relative_orientations(g, rotations) for g in range(self.order)]

    def forward(self, x):
        kernels = [action(self.weight if self.lift else self.weight[:, :, self.relative[g]], g, self.rotations)
                   for g in range(self.order)]
        weight = torch.stack(kernels, dim=1).reshape(self.outputs * self.order, -1, 3, 3)
        if not self.lift:
            x = x.flatten(1, 2)
        y = F.conv2d(x, weight, padding=1)
        return y.unflatten(1, (self.outputs, self.order))


def group_pool(x):
    batch, channels, order, side, _ = x.shape
    y = F.avg_pool2d(x.flatten(1, 2), 2)
    return y.reshape(batch, channels, order, side // 2, side // 2)


class GroupClassifier(nn.Module):
    def __init__(self, hybrid=False, rotations=4):
        super().__init__()
        self.rotations = rotations
        self.lift = GroupConv(3, 8, lift=True, rotations=rotations)
        self.group = GroupConv(8, 12, rotations=rotations)
        self.deep = GroupConv(12, 16, rotations=rotations)
        self.head = nn.Linear(80 if hybrid else 16, 10)
        self.haar = HaarClassifier(noise=True) if hybrid else None
        if self.haar is not None:
            self.haar.head = nn.Identity()

    def features(self, x):
        a = F.gelu(self.lift(F.avg_pool2d(x, 4)))
        b = F.gelu(self.group(group_pool(a)))
        return a, b, F.gelu(self.deep(group_pool(b)))

    def forward(self, x):
        z = self.features(x)[-1].mean((2, 3, 4))
        if self.haar is not None:
            z = torch.cat([z, self.haar.embed(x)], dim=1)
        return self.head(z)


def center(x):
    """Use centrally weighted positive above-border flux for a bounded centroid."""
    mono = x.float().mean(1)
    sky = torch.cat([mono[:, 0], mono[:, -1], mono[:, :, 0], mono[:, :, -1]], 1).median(1).values
    grid = torch.linspace(-1, 1, mono.shape[-1], device=x.device)
    y, xcoord = torch.meshgrid(grid, grid, indexing='ij')
    weights = (mono - sky[:, None, None]).clamp_min(0) * torch.exp(-2 * (xcoord**2 + y**2))
    norm = weights.sum((1, 2)).clamp_min(1e-6)
    return torch.stack([(weights * xcoord).sum((1, 2)) / norm, (weights * y).sum((1, 2)) / norm], 1).clamp(-.4, .4)


def polar_grid(x, logarithmic=False, radii=32, angles=64):
    r = torch.linspace(0, .6, radii, device=x.device)
    if logarithmic:
        r = .6 * torch.expm1(3 * r / .6) / np.expm1(3)
    theta = torch.arange(angles, device=x.device) * (2 * torch.pi / angles)
    xy = r[:, None, None] * torch.stack([theta.cos(), theta.sin()], dim=-1)
    return xy[None] + center(x)[:, None, None]


class PolarBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Conv2d(6, 24, 3)
        self.second = nn.Conv2d(24, 32, 3)

    @staticmethod
    def pad(x):
        return F.pad(F.pad(x, (1, 1, 0, 0), mode='circular'), (0, 0, 1, 1), mode='replicate')

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            samples = [F.grid_sample(x, polar_grid(x, log), align_corners=True) for log in (False, True)]
        h = F.gelu(self.first(self.pad(torch.cat(samples, 1))))
        return F.gelu(self.second(self.pad(h))).mean((2, 3))


class ScaleTail(nn.Module):
    def __init__(self, tail, polar=False):
        super().__init__()
        self.original = tail
        self.original.mlp = nn.Identity()
        self.stage2_norm = nn.LayerNorm(384)
        self.polar = PolarBranch() if polar else None
        width = 768 + 384 + (32 if polar else 0)
        self.classifier = nn.Sequential(nn.Linear(width, 256), nn.GELU(),
                                        nn.Dropout(.3), nn.Linear(256, 10))

    def forward(self, h, x):
        parts = [self.original.embed(h), self.stage2_norm(h.mean((2, 3)))]
        if self.polar is not None:
            parts.append(self.polar(x))
        return self.classifier(torch.cat(parts, dim=1))


def paired_objective(a, b, target, weight):
    ce = .5 * (F.cross_entropy(a, target) + F.cross_entropy(b, target))
    log_a, log_b = a.log_softmax(-1), b.log_softmax(-1)
    log_m = torch.logaddexp(log_a, log_b) - np.log(2)
    js = .5 * ((log_a.exp() * (log_a - log_m)).sum(-1)
               + (log_b.exp() * (log_b - log_m)).sum(-1)).mean()
    return ce + weight * js


SPECIAL = np.array([0, 6, 7])


def specialist_probabilities(base, specialist):
    """Reallocate a fixed fraction of mass only if both top classes are in 0/6/7."""
    base = np.asarray(base)
    specialist = np.asarray(specialist)
    if (base.ndim != 2 or base.shape[1] != 10 or specialist.shape != (len(base), 3)
            or not np.isfinite(base).all() or not np.isfinite(specialist).all()
            or np.any(base < 0) or np.any(specialist < 0)
            or not np.allclose(base.sum(1), 1) or not np.allclose(specialist.sum(1), 1)):
        raise ValueError('invalid specialist probability contract')
    out = base.copy()
    top = np.argsort(-base, axis=1, kind='stable')[:, :2]
    selected = np.isin(top, SPECIAL).all(1)
    sub = base[np.ix_(selected, SPECIAL)]
    out[np.ix_(selected, SPECIAL)] = .5 * sub + .5 * sub.sum(1)[:, None] * specialist[selected]
    return out
