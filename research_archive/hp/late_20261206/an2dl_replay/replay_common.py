"""Paired corruption replay of the deployed ensemble on the strict development folds (Astra 6.2 plan, 2026-12-04).

Shared by every machine (numpy/scipy only). For each held-out galaxy we build deterministic variants of the SAME
image (seeded by id), so all variants stay in the galaxy's safety group / fold:
  clean       the original image
  perm        one non-identity RGB channel permutation, uniform over the 5 (test prevalence ~32 %)
  gamma       gamma g, log-uniform [0.5, 2]
  blur        Gaussian blur sigma 0.75 px (test-measured sigma ~0.7-0.8)
  mixA        the team's a-priori benchmark mixture_A (photometric_shift/src/ps_stageB.py, identical seeds and spec)
  mixT        test-like mixture from the measured prevalences (photometric_shift REPORT.md section 1):
              permutation p .32, gamma-like tone p .30 (log-uniform [0.5, 2]), blur p .24 (sigma U[0.7, 0.8]),
              saturation p .04 (log-uniform [0.5, 2]); families drawn independently per image.
Colour policies use the FROZEN six-order RGB posterior of the deployed pipeline
(final_selective_rgb_20261129/permutation_model.json, sha256 f7fbaa42...; features() is robust.py's verbatim):
  ident       ordinary TTA on the observed image
  soft        deployed rule (HP6/LP/B/L): if argmax order != identity and max posterior >= .80, average the member over
              the orders with posterior >= .01 (renormalised), each order undone; otherwise ident
  hard        K21 rule: same selection, undo only the argmax order
Nothing here is fitted to test data. Transform conventions are photometric_shift/src/ps_transforms.py (verbatim).
"""
import hashlib, json
import numpy as np
from scipy import ndimage as ndi

ORDERS = ("RGB", "RBG", "GRB", "GBR", "BRG", "BGR")
PERMS = {'RGB': (0, 1, 2), 'RBG': (0, 2, 1), 'GRB': (1, 0, 2), 'GBR': (1, 2, 0), 'BRG': (2, 0, 1), 'BGR': (2, 1, 0)}
VARIANTS = ("clean", "perm", "gamma", "blur", "mixA", "mixT")
POLICIES = ("ident", "soft", "hard")


def _f(x): return x.astype(np.float32) / 255.
def _u(x): return np.clip(np.rint(x * 255.), 0, 255).astype(np.uint8)
def gray(x): return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
def saturation(img, s):
    x = _f(img); return _u(s * x + (1 - s) * gray(x)[..., None])
def gamma(img, g, gain=1.0): return _u(gain * _f(img) ** g)
def ps_permute(img, name): return np.ascontiguousarray(img[..., list(PERMS[name])])
def blur(img, sigma): return _u(ndi.gaussian_filter(_f(img), (sigma, sigma, 0)))
def apply(img, spec):
    for name, p in spec:
        img = {'saturation': saturation, 'gamma': gamma, 'permute': ps_permute, 'blur': blur}[name](img, p)
    return img


def seed_of(id_, tag, prefix="rpl"):
    return int.from_bytes(hashlib.sha256(f'{prefix}|{tag}|{id_}'.encode()).digest()[:8], 'little')


def spec(id_, variant):
    if variant == "clean": return []
    if variant == "perm":
        r = np.random.default_rng(seed_of(id_, "perm")); return [('permute', ['RBG', 'GRB', 'GBR', 'BRG', 'BGR'][r.integers(5)])]
    if variant == "gamma":
        r = np.random.default_rng(seed_of(id_, "gamma")); return [('gamma', float(np.exp(r.uniform(np.log(0.5), np.log(2.0)))))]
    if variant == "blur": return [('blur', 0.75)]
    if variant == "mixA":  # identical to ps_stageB.mixture_spec
        r = np.random.default_rng(seed_of(id_, 'mixA', prefix="psB")); s = []
        if r.random() < 0.5: s.append(('gamma', float(np.exp(r.uniform(np.log(0.5), np.log(2.0))))))
        if r.random() < 0.3: s.append(('blur', float(r.uniform(0.5, 1.5))))
        if r.random() < 0.3: s.append(('saturation', float(np.exp(r.uniform(np.log(0.5), np.log(2.0))))))
        if r.random() < 0.5: s.append(('permute', ['RBG', 'GRB', 'GBR', 'BRG', 'BGR'][r.integers(5)]))
        return s
    if variant == "mixT":
        r = np.random.default_rng(seed_of(id_, "mixT")); s = []
        if r.random() < 0.30: s.append(('gamma', float(np.exp(r.uniform(np.log(0.5), np.log(2.0))))))
        if r.random() < 0.24: s.append(('blur', float(r.uniform(0.7, 0.8))))
        if r.random() < 0.04: s.append(('saturation', float(np.exp(r.uniform(np.log(0.5), np.log(2.0))))))
        if r.random() < 0.32: s.append(('permute', ['RBG', 'GRB', 'GBR', 'BRG', 'BGR'][r.integers(5)]))
        return s
    raise ValueError(variant)


def variant(img, id_, v):
    assert img.dtype == np.uint8 and img.shape == (256, 256, 3)
    return apply(img, spec(id_, v))


def permute(pixels, order): return np.ascontiguousarray(pixels[..., ["RGB".index(c) for c in order]])
def inverse(order): return "".join("RGB"[order.index(c)] for c in "RGB")


def features(img):
    a = img[::4, ::4].astype(np.float32) / 255.
    edge = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[8:-8, :8].reshape(-1, 3), a[8:-8, -8:].reshape(-1, 3)])
    centre = a[16:48, 16:48].reshape(-1, 3)
    dx = (a[:, 1:] - a[:, :-1]).reshape(-1, 3)
    covariance = np.cov(dx.T)
    return np.concatenate([np.quantile(edge, [.1, .5, .9], axis=0).ravel(), np.quantile(centre, [.1, .5, .9, .99], axis=0).ravel(),
                           dx.std(0), covariance[np.triu_indices(3, 1)]])


class Posterior:
    def __init__(self, path):
        raw = open(path, 'rb').read(); assert hashlib.sha256(raw).hexdigest().startswith("f7fbaa422313f29f")
        d = json.loads(raw); assert d["orders"] == list(ORDERS) and d["threshold"] == .8
        self.mean, self.scale = np.asarray(d["mean"]), np.asarray(d["scale"]); self.coef, self.b = np.asarray(d["coef"]), np.asarray(d["intercept"])

    def __call__(self, img):
        z = ((features(img) - self.mean) / self.scale) @ self.coef.T + self.b; z = np.exp(z - z.max()); return z / z.sum()


def requests(img, post):
    """Views a member must score for one observed image: list of (order index, array). Index 0 = observed image."""
    k = int(post.argmax()); req = [(0, img)]
    if k != 0 and post[k] >= .8:
        req += [(c, permute(img, inverse(ORDERS[c]))) for c in range(1, 6) if post[c] >= .01]
    return req


def combine(post, scored):
    """scored: dict order index -> (10,) probabilities. Returns (3,10) for POLICIES ident/soft/hard."""
    ident = scored[0]; k = int(post.argmax())
    if not (k != 0 and post[k] >= .8): return np.stack([ident, ident, ident])
    keep = [c for c in range(6) if post[c] >= .01]; w = post[keep] / post[keep].sum()
    soft = sum(wi * scored[c] for wi, c in zip(w, keep))
    return np.stack([ident, soft, scored[k]])
