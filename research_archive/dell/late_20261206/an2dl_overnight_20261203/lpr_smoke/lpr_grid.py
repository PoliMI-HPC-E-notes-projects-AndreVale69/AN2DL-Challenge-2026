"""Adaptive-radius log-polar grid (overnight 2026-12-03, Priority 1). Shared by the CPU checks on X58 and the Dell trainer
(training and validation use this one function), so train/inference consistency is by construction.

k11 grid: row i (0..223) samples radius r_i = 1.5 * (128/1.5)**(i/223) about the image centre (127.5, 127.5);
column j samples angle 2*pi*j/224. u = i/223 is linear in log r.

Adaptive grid (ONE variant): log r(u) is a monotone piecewise-linear function through three anchors
    (0, log 1.5), (u0, log g), (1, log 128)
where u0 = log(R_ref/1.5) / log(128/1.5) is the row the training-fold median half-light radius R_ref occupies in the k11 grid,
and g = clip(r50, R_ref/S, R_ref*S) is the galaxy's own half-light radius (existing image-only estimator `morph_r50`,
copied verbatim from kernel17 `morph`). The galaxy's r50 therefore lands on the row of a typical training galaxy's r50.
Identity: g == R_ref reproduces the k11 grid exactly. Endpoints (1.5 px, 128 px) are fixed so the outer field is preserved;
centre, angular sampling and the orientation transforms (circular shift / angle flip) are untouched. Failed measurement
(no component, non-finite, <= 0) -> g = R_ref (original grid). S (bound) is frozen in FROZEN below before any validation result.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates

FROZEN = dict(S=2.0, r_in=1.5, r_out=128.0, n=224)
_rr = np.hypot(*np.mgrid[0:256, 0:256] - 127.5)
_t = 2 * np.pi * np.arange(224) / 224
_u = np.arange(224) / 223


def morph_r50(a):
    """kernel17 morph() verbatim, r50 only (sky from r > 110 px border, gaussian 1.5, 3-sigma component nearest the centre,
    flux-weighted centroid, radius enclosing half the sky-subtracted flux). Returns 0.0 when no component is found."""
    a = a.astype(np.float32); L = a.mean(2); bd = L[_rr > 110]; sky = np.median(bd); nz = 1.4826 * np.median(np.abs(bd - sky)) + 1e-3
    S = ndi.gaussian_filter(L - sky, 1.5); lab, n = ndi.label(S > 3 * nz)
    if n == 0: return 0.
    k = lab[128, 128] if lab[128, 128] else 1 + int(np.argmin(ndi.minimum(_rr, lab, range(1, n + 1))))
    mk = lab == k; w = np.clip(L - sky, 0, None) * mk; tot = w.sum() + 1e-6
    cy, cx = (w * np.mgrid[0:256, 0:256]).reshape(2, -1).sum(1) / tot; r = np.hypot(*(np.mgrid[0:256, 0:256] - np.array([cy, cx])[:, None, None]))
    o = np.argsort(r[mk]); cum = np.cumsum(w[mk][o]); return float(r[mk][o][np.searchsorted(cum, cum[-1] / 2)])


def u_anchor(R_ref):
    return float(np.log(R_ref / FROZEN["r_in"]) / np.log(FROZEN["r_out"] / FROZEN["r_in"]))


def effective_g(r50, R_ref, S=None):
    S = FROZEN["S"] if S is None else S
    if not np.isfinite(r50) or r50 <= 0: return R_ref, True
    return float(np.clip(r50, R_ref / S, R_ref * S)), False


def radii(g, R_ref):
    """Radius per row. g == R_ref gives the k11 radii (to float rounding)."""
    ri, ro = FROZEN["r_in"], FROZEN["r_out"]; u0 = u_anchor(R_ref)
    if g == R_ref: return ri * (ro / ri) ** _u
    lr = np.where(_u <= u0, np.log(ri) + (np.log(g) - np.log(ri)) * _u / u0, np.log(g) + (np.log(ro) - np.log(g)) * (_u - u0) / (1 - u0))
    return np.exp(lr)


def logpolar(a, r):
    """k11 logpolar() with the row radii supplied; bilinear, mode nearest, uint8 rounding (as k11)."""
    LPY = 127.5 + r[:, None] * np.sin(_t)[None]; LPX = 127.5 + r[:, None] * np.cos(_t)[None]
    a = a.astype(np.float32)
    return np.stack([map_coordinates(a[..., c], [LPY, LPX], order=1, mode="nearest") for c in range(3)], -1).clip(0, 255).round().astype(np.uint8)


def k11_logpolar(a):
    """Exact k11 code path, for the identity check."""
    _r = 1.5 * (128 / 1.5) ** (np.arange(224) / 223)
    LPY = 127.5 + _r[:, None] * np.sin(_t)[None]; LPX = 127.5 + _r[:, None] * np.cos(_t)[None]
    a = a.astype(np.float32)
    return np.stack([map_coordinates(a[..., c], [LPY, LPX], order=1, mode="nearest") for c in range(3)], -1).clip(0, 255).round().astype(np.uint8)
