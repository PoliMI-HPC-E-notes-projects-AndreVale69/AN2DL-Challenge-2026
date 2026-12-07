"""Multiscale ConvNeXt heads and Cartesian/polar fusion."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model import Foundation
from worker import main

STRESS = ["center_fixed", "center_offset"]


class Pyramid(nn.Module):
    def __init__(self, width, indices, fusion):
        super().__init__()
        self.indices, self.fusion = indices, fusion
        widths = [width // 2 ** (3 - i) for i in indices]
        self.projections = nn.ModuleList(nn.Sequential(nn.Conv2d(n, 96, 1), nn.GroupNorm(8, 96), nn.GELU())
                                         for n in widths)
        if fusion == "weighted":
            self.weights = nn.Parameter(torch.zeros(len(indices)))
        if fusion == "gated":
            self.gate = nn.Linear(96 * len(indices), len(indices))
        if fusion == "attention":
            self.attention = nn.ModuleList(nn.Conv2d(96, 1, 1) for _ in indices)
        side = 5 if fusion == "pyramid" else 1
        width_out = 96 * side * (1 if fusion in {"weighted", "gated"} else len(indices))
        self.head = nn.Sequential(nn.Linear(width_out, 256), nn.GELU(), nn.Dropout(.3), nn.Linear(256, 10))

    def forward(self, stages):
        maps = [proj(stages[i]) for proj, i in zip(self.projections, self.indices, strict=True)]
        if self.fusion == "pyramid":
            vectors = [torch.cat([x.mean((2, 3)), F.adaptive_avg_pool2d(x, 2).flatten(1)], dim=1)
                       for x in maps]
        elif self.fusion == "attention":
            vectors = [(x.flatten(2) * attention(x).flatten(2).softmax(-1)).sum(-1)
                       for x, attention in zip(maps, self.attention, strict=True)]
        else:
            vectors = [x.mean((2, 3)) for x in maps]
        joined = torch.cat(vectors, dim=1)
        if self.fusion == "weighted":
            joined = (torch.stack(vectors, dim=1) * self.weights.softmax(0)[None, :, None]).sum(1)
        if self.fusion == "gated":
            joined = (torch.stack(vectors, dim=1) * self.gate(joined).softmax(1)[:, :, None]).sum(1)
        return self.head(joined)


class Multiscale(Foundation):
    def __init__(self, recipe, backbone=None):
        super().__init__(recipe, backbone)
        self.norm_pre, self.head_norm = nn.Identity(), nn.Identity()
        self.head = Pyramid(self.stages[-1].blocks[-1].conv_dw.out_channels,
                            recipe["stages"], recipe["fusion"])

    def classify(self, stages):
        return self.head(stages)


def robust_center(x):
    """Bound the centroid using background MAD and a central spatial prior."""
    m = x.mean(1)
    border = torch.cat([m[:, 0], m[:, -1], m[:, :, 0], m[:, :, -1]], dim=1)
    sky = border.median(1).values
    sigma = (border - sky[:, None]).abs().median(1).values * 1.4826
    a = torch.linspace(-1, 1, m.shape[-2], device=x.device)
    b = torch.linspace(-1, 1, m.shape[-1], device=x.device)
    yy, xx = torch.meshgrid(a, b, indexing="ij")
    flux = (m - (sky + 2 * sigma)[:, None, None]).clamp_min(0)
    ceiling = flux.flatten(1).amax(1).clip(min=.02, max=.25)
    weights = torch.minimum(flux, ceiling[:, None, None]) * torch.exp(-2 * (xx.square()+yy.square()))
    coordinates = torch.stack((xx, yy), -1)
    return ((weights[..., None]*coordinates).sum((1, 2))
            / weights.sum((1, 2))[:, None].clamp_min(1e-6)).clamp(-.3, .3)


def polar_pixels(pixels, center, scale, logarithmic):
    radius = torch.linspace(0, 1, 32, device=pixels.device)
    if logarithmic:
        radius = torch.expm1(radius * 3) / math.expm1(3)
    angle = torch.arange(64, device=pixels.device) * (2*math.pi/64)
    grid = scale * radius[:, None, None] * torch.stack([angle.cos(), angle.sin()], -1)
    return F.grid_sample(pixels, grid[None]+center[:, None, None], align_corners=True)


class ViewEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(3, 24, 3, stride=2), nn.Conv2d(24, 32, 3, stride=2)])
        self.norms = nn.ModuleList([nn.GroupNorm(4, 24), nn.GroupNorm(4, 32)])

    def forward(self, x, circular):
        for conv, norm in zip(self.convs, self.norms, strict=True):
            x = F.pad(x, (1, 1, 0, 0), mode="circular" if circular else "replicate")
            x = F.pad(x, (0, 0, 1, 1), mode="replicate")
            x = F.gelu(norm(conv(x)))
        return x.mean((-2, -1))


class CartesianPolar(Foundation):
    def __init__(self, recipe, backbone=None):
        super().__init__(recipe, backbone)
        self.cartesian = ViewEncoder()
        self.polar = ViewEncoder() if recipe["encoder"] == "separate" else None
        self.aux = nn.Linear(64, 10)
        self.gate = nn.Linear(64, 1) if recipe["fusion"] == "gated" else None
        self.stress = None

    def set_stress(self, condition):
        self.stress = condition

    def parameter_groups(self):
        groups = super().parameter_groups()
        modules = [self.cartesian, self.polar, self.aux, self.gate]
        groups[-1]["params"].extend(p for module in modules if module is not None for p in module.parameters())
        return groups

    def forward(self, x):
        base = super().forward(x)
        with torch.autocast(x.device.type, enabled=False):
            mean = x.new_tensor(self.info["mean"])[None, :, None, None]
            std = x.new_tensor(self.info["std"])[None, :, None, None]
            pixels = x.float() * std + mean
            center = robust_center(pixels)
            if self.stress == "center_fixed":
                center = center * 0.
            if self.stress == "center_offset":
                center = center + center.new_tensor([.16, -.12])
            views = [polar_pixels(pixels, center, scale, self.recipe["log"])
                     for scale in self.recipe["radii"]]
        encoder = self.cartesian if self.polar is None else self.polar
        cartesian = self.cartesian(F.interpolate(pixels, (64, 64), mode="bilinear", align_corners=False), False)
        polar = torch.stack([encoder(view, self.recipe.get("circular", True)) for view in views]).mean(0)
        joint = torch.cat([cartesian, polar], 1)
        weight = .5 if self.gate is None else self.gate(joint).sigmoid()
        return (1-weight)*base + weight*self.aux(joint)


def factory(recipe):
    if "scratch" in recipe:
        from diagnostics import Scratch
        return Scratch(recipe)
    cls = {"multiscale": Multiscale, "polar": CartesianPolar}.get(recipe.get("type"), Foundation)
    return cls(recipe)


if __name__ == "__main__":
    main(factory)
