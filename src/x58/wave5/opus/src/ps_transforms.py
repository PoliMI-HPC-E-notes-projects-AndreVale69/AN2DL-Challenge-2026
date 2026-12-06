"""Candidate photometric transformation families (numpy, uint8 in -> uint8 out).

Used for (i) forward simulation of corruption signatures on clean TRAINING images,
(ii) Stage B robustness benchmarks, (iii) Stage D training-only augmentation.
Parameters are explicit arguments; nothing here is fitted to test data.
Conventions follow torchvision.transforms.functional (brightness = gain, contrast =
blend with mean grayscale, saturation = blend with grayscale, hue = HSV shift) so the
families are standard, documented operations.
"""
import numpy as np
from scipy import ndimage as ndi

PERMS = {'RGB': (0, 1, 2), 'RBG': (0, 2, 1), 'GRB': (1, 0, 2), 'GBR': (1, 2, 0), 'BRG': (2, 0, 1), 'BGR': (2, 1, 0)}

def _f(x): return x.astype(np.float32) / 255.
def _u(x): return np.clip(np.rint(x * 255.), 0, 255).astype(np.uint8)
def gray(x): return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]

def brightness(img, b): return _u(_f(img) * b)
def contrast(img, c):
    x = _f(img); return _u(c * x + (1 - c) * gray(x).mean())
def saturation(img, s):
    x = _f(img); return _u(s * x + (1 - s) * gray(x)[..., None])
def gamma(img, g, gain=1.0): return _u(gain * _f(img) ** g)
def permute(img, name): return np.ascontiguousarray(img[..., list(PERMS[name])])
def channel_gain(img, gains): return _u(_f(img) * np.asarray(gains, np.float32))
def blur(img, sigma): return _u(ndi.gaussian_filter(_f(img), (sigma, sigma, 0)))

def rgb2hsv(x):
    mx = x.max(-1); mn = x.min(-1); d = mx - mn
    h = np.zeros_like(mx); m = d > 1e-12
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    rr = m & (mx == r); gg = m & (mx == g) & ~rr; bb = m & ~rr & ~gg
    h[rr] = ((g - b)[rr] / d[rr]) % 6; h[gg] = (b - r)[gg] / d[gg] + 2; h[bb] = (r - g)[bb] / d[bb] + 4
    s = np.where(mx > 0, d / np.maximum(mx, 1e-12), 0)
    return h / 6., s, mx
def hsv2rgb(h, s, v):
    i = np.floor(h * 6).astype(int) % 6; f = h * 6 - np.floor(h * 6)
    p = v * (1 - s); q = v * (1 - s * f); t = v * (1 - s * (1 - f))
    c = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    out = np.zeros(h.shape + (3,), np.float32)
    for k in range(6):
        sel = i == k
        for ch in range(3): out[..., ch][sel] = c[k][ch][sel]
    return out
def hue(img, h):
    """h in [-0.5, 0.5] of a full turn (torchvision convention)."""
    H, S, V = rgb2hsv(_f(img)); return _u(hsv2rgb((H + h) % 1.0, S, V))

def apply(img, spec):
    """spec: list of (name, param) applied in order."""
    for name, p in spec:
        img = {'brightness': brightness, 'contrast': contrast, 'saturation': saturation, 'gamma': gamma,
               'permute': permute, 'gain': channel_gain, 'blur': blur, 'hue': hue}[name](img, p)
    return img
