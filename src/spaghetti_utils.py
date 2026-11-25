"""Shared, dependency-light helpers for the exploratory AN2DL 2026/2027 notebooks.

Only infrastructure that several notebooks need lives here: repository paths, the
decoded-image cache, the fixed validation split, the masked normalized
cross-correlation (NCC) matcher and evaluation helpers. Each method is explained
mathematically in the notebook that introduces it (see 02/03).

Everything generated is written below ``outputs/`` (ignored by Git). The original
dataset under ``data/`` is only ever read.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SEED = 42
CLASSES = list(range(10))
CLASS_NAMES = {
    0: "Spaghetti (irregular)", 1: "Gemelli (merger)", 2: "Gnocchi (round smooth)",
    3: "Ravioli (in-between smooth)", 4: "Penne (cigar smooth)", 5: "Fusilli sbarra (barred spiral)",
    6: "Fusilli stretti (tight spiral)", 7: "Riccioli (loose spiral)", 8: "Linguine (edge-on)",
    9: "Lasagna (edge-on + bulge)",
}
SPLIT_VERSION = "split_v1"
VALIDATION_FOLD = 0  # fold 0 of a 5-fold StratifiedGroupKFold (seed 42) is the held-out validation set


def find_root() -> Path:
    """Locate the repository root (the folder containing CHALLENGE.md) from cwd."""
    for p in (Path.cwd(), *Path.cwd().parents):
        if (p / "CHALLENGE.md").is_file():
            return p
    raise FileNotFoundError("Run from the AN2DL repository or one of its sub-folders.")


ROOT = find_root()
DATA = ROOT / "data"
OUT = ROOT / "outputs"
CACHE = OUT / "cache"
SPLITS = OUT / "splits"
for _d in (CACHE, SPLITS):
    _d.mkdir(parents=True, exist_ok=True)


def read_rgb(path) -> np.ndarray:
    """Decode one PNG as an (H, W, 3) uint8 array."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def load_table(split: str = "train") -> pd.DataFrame:
    """Return the official CSV (train.csv or sample_submission.csv) with file paths."""
    csv = DATA / ("train.csv" if split == "train" else "sample_submission.csv")
    df = pd.read_csv(csv, dtype={"id": "string"})
    df["path"] = [DATA / split / f"{i}.png" for i in df["id"]]
    return df


def load_images(split: str = "train", workers: int = 16) -> np.ndarray:
    """Return all images of a split as a read-only (N, 256, 256, 3) uint8 memmap.

    The first call decodes the PNGs (a few seconds for train) and stores a .npy cache
    in outputs/cache; later calls memory-map it. Row order follows the official CSV.
    """
    cache = CACHE / f"{split}_u8.npy"
    if not cache.exists():
        table = load_table(split)
        with ThreadPoolExecutor(workers) as ex:
            arr = np.stack(list(ex.map(read_rgb, table["path"])))
        np.save(cache, arr)
    return np.load(cache, mmap_mode="r")


def load_split() -> pd.DataFrame:
    """Load the fixed group-aware validation split created by 01_dataset_reading."""
    path = SPLITS / f"{SPLIT_VERSION}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run src/01_dataset_reading.ipynb first.")
    return pd.read_csv(path, dtype={"id": "string"})


# ---------------------------------------------------------------------------
# Masked normalized cross-correlation (Padfield, "Masked object registration in
# the Fourier domain", IEEE TIP 2012). For every shift u it computes the Pearson
# correlation between the template T and the image I restricted to the pixels
# where the (shifted) template mask M_T and the image support M_I overlap:
#
#   n(u)   = sum M_I(x+u) M_T(x)
#   NCC(u) = [ sum I T - (sum I)(sum T)/n ] / sqrt( [sum I^2 - (sum I)^2/n] [sum T^2 - (sum T)^2/n] )
#
# where every sum runs over the overlap. All sums are cross-correlations, computed
# with FFTs. Restricting to the overlap lets an overlay that is partly outside the
# frame still be matched. NCC is invariant to affine intensity changes a*I + b.
# ---------------------------------------------------------------------------
class MaskedNCCMatcher:
    """Batched masked-NCC search over a bank of (template, mask) pairs.

    Parameters
    ----------
    templates : list of (template 2-D float array, mask 2-D bool array, metadata dict)
    image_size : side of the (square) images that will be searched
    min_overlap : minimum fraction of the template mask that must lie inside the image
    """

    def __init__(self, templates, image_size: int, min_overlap: float = 0.5, device: str = "cpu"):
        import torch

        self.torch = torch
        self.dev = torch.device(device)
        self.meta = [m for _, _, m in templates]
        self.H = image_size
        max_side = max(max(t.shape) for t, _, _ in templates)
        self.P = int(2 ** np.ceil(np.log2(image_size + max_side)))  # FFT grid avoids wrap-around
        K, P = len(templates), self.P
        TT = np.zeros((K, P, P), np.float32)
        MM = np.zeros((K, P, P), np.float32)
        for k, (t, m, _) in enumerate(templates):
            TT[k, : t.shape[0], : t.shape[1]] = t * m
            MM[k, : m.shape[0], : m.shape[1]] = m
        TT, MM = torch.from_numpy(TT).to(self.dev), torch.from_numpy(MM).to(self.dev)
        f = torch.fft.rfft2
        self.FT, self.FM = f(TT), f(MM)
        Mi = torch.zeros((P, P), device=self.dev)
        Mi[:image_size, :image_size] = 1
        FMi = f(Mi)
        # Image-independent sums over the overlap.
        self.n = self._corr(FMi, self.FM)
        self.sT = self._corr(FMi, self.FT)
        self.sT2 = self._corr(FMi, f(TT * TT))
        self.area = MM.sum((1, 2))
        self.min_overlap = min_overlap

    def _corr(self, Fa, Fb):
        """Cross-correlation c(u) = sum_x a(x+u) b(x) via the FFT."""
        return self.torch.fft.irfft2(Fa * Fb.conj(), s=(self.P, self.P))

    def match(self, images: np.ndarray, chunk: int = 64):
        """Return per-image best NCC, best template index, row and column of the match.

        images : (B, H, H) float32 grayscale array at the matcher resolution.
        """
        torch = self.torch
        B, H, P = len(images), self.H, self.P
        I = torch.zeros((B, P, P), device=self.dev)
        I[:, :H, :H] = torch.from_numpy(np.ascontiguousarray(images, dtype=np.float32)).to(self.dev)
        FI, FI2 = torch.fft.rfft2(I), torch.fft.rfft2(I * I)
        best = torch.full((B,), -2.0, device=self.dev)
        arg = torch.zeros((B,), dtype=torch.long, device=self.dev)
        pos = torch.zeros((B,), dtype=torch.long, device=self.dev)
        for k0 in range(0, len(self.meta), chunk):
            sl = slice(k0, k0 + chunk)
            sI = self._corr(FI[:, None], self.FM[None, sl])
            sI2 = self._corr(FI2[:, None], self.FM[None, sl])
            sIT = self._corr(FI[:, None], self.FT[None, sl])
            n = self.n[None, sl].clamp_min(1.0)
            sT, sT2 = self.sT[None, sl], self.sT2[None, sl]
            num = sIT - sI * sT / n
            var_i = (sI2 - sI**2 / n).clamp_min(0)
            var_t = (sT2 - sT**2 / n).clamp_min(0)
            ncc = num / torch.sqrt(var_i * var_t).clamp_min(1e-3)
            ok = self.n[None, sl] >= self.min_overlap * self.area[None, sl, None, None]
            ncc = torch.where(ok, ncc, torch.full_like(ncc, -2.0))
            v, idx = ncc.flatten(2).max(2)  # best shift per (image, template)
            vb, kb = v.max(1)
            upd = vb > best
            best = torch.where(upd, vb, best)
            arg = torch.where(upd, kb + k0, arg)
            pos = torch.where(upd, idx.gather(1, kb[:, None])[:, 0], pos)
        # Shift u is the template's top-left corner in image coordinates (negative = outside, wraps).
        row, col = (pos // P).cpu().numpy(), (pos % P).cpu().numpy()
        row = np.where(row > P // 2, row - P, row)
        col = np.where(col > P // 2, col - P, col)
        return best.cpu().numpy(), arg.cpu().numpy(), row, col


def to_gray_small(rgb_batch: np.ndarray, factor: int) -> np.ndarray:
    """Average RGB and box-downsample a (B, H, W, 3) uint8 batch by an integer factor."""
    g = np.asarray(rgb_batch, dtype=np.float32).mean(-1)
    B, H, W = g.shape
    return g.reshape(B, H // factor, factor, W // factor, factor).mean((2, 4))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def classification_report_frame(y_true, y_pred) -> dict:
    """Official metric (weighted F1) plus macro F1, accuracy and per-class F1."""
    from sklearn.metrics import accuracy_score, f1_score

    per_class = f1_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    return {
        "weighted_f1": f1_score(y_true, y_pred, labels=CLASSES, average="weighted", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        **{f"f1_{c}": v for c, v in zip(CLASSES, per_class)},
    }


def bootstrap_ci(y_true, y_pred, metric, n_boot: int = 1000, seed: int = SEED, alpha: float = 0.05):
    """Percentile bootstrap confidence interval of a metric over evaluation images."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        stats.append(metric(y_true[idx], y_pred[idx]))
    return tuple(np.quantile(stats, [alpha / 2, 1 - alpha / 2]))


def wilson_interval(k: int, n: int, z: float = 1.96):
    """Wilson score interval for a binomial proportion k/n (e.g. precision)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return (centre - half, centre + half)


# ---------------------------------------------------------------------------
# Overlay template (estimated in 02_corruption_analysis) and pose -> mask rendering
# ---------------------------------------------------------------------------
TEMPLATE_PATH = CACHE / "overlay_template_v1.npz"
MATCH_FACTOR = 2  # template matching runs on 128 x 128 (box-downsampled by 2)


def load_overlay_template():
    """Return (template_rgb float32 HxWx3, mask bool HxW) at full resolution."""
    if not TEMPLATE_PATH.exists():
        raise FileNotFoundError(f"{TEMPLATE_PATH} missing: run src/02_corruption_analysis.ipynb first.")
    z = np.load(TEMPLATE_PATH)
    return z["template"], z["mask"]


def build_template_bank(template_gray, mask, scales, quarter_turns=(0, 1, 2, 3), flips=(False,),
                        factor: int = MATCH_FACTOR):
    """Rescale/rotate/reflect a grayscale template and its mask for MaskedNCCMatcher."""
    bank = []
    for s in scales:
        h, w = max(4, round(template_gray.shape[0] * s / factor)), max(4, round(template_gray.shape[1] * s / factor))
        t = np.asarray(Image.fromarray(template_gray.astype(np.float32)).resize((w, h), Image.BILINEAR))
        m = np.asarray(Image.fromarray(mask.astype(np.float32)).resize((w, h), Image.BILINEAR)) > 0.5
        for flip in flips:
            tf, mf = (t[:, ::-1], m[:, ::-1]) if flip else (t, m)
            for k in quarter_turns:
                bank.append((np.rot90(tf, k).copy(), np.rot90(mf, k).copy(),
                             {"scale": float(s), "angle": 90 * k, "flip": bool(flip)}))
    return bank


def render_overlay(pose, size: int = 256, factor: int = MATCH_FACTOR, template=None):
    """Render the overlay mask (and RGB foreground) implied by a match pose at full resolution.

    pose: mapping with keys scale, angle (multiple of 90), row, col (top-left at matcher
    resolution) and optionally flip. Returns (mask bool size x size, rgb float32 size x size x 3).
    """
    T, M = template if template is not None else load_overlay_template()
    s, k = float(pose["scale"]), int(pose["angle"]) // 90
    h, w = max(4, round(T.shape[0] * s / factor) * factor), max(4, round(T.shape[1] * s / factor) * factor)
    t = np.stack([np.asarray(Image.fromarray(T[..., c]).resize((w, h), Image.BILINEAR)) for c in range(3)], -1)
    m = np.asarray(Image.fromarray(M.astype(np.float32)).resize((w, h), Image.BILINEAR)) > 0.5
    if pose.get("flip", False):
        t, m = t[:, ::-1], m[:, ::-1]
    t, m = np.rot90(t, k), np.rot90(m, k)
    r0, c0 = int(pose["row"]) * factor, int(pose["col"]) * factor
    out_m = np.zeros((size, size), bool)
    out_t = np.zeros((size, size, 3), np.float32)
    rs, cs = max(r0, 0), max(c0, 0)
    re, ce = min(r0 + m.shape[0], size), min(c0 + m.shape[1], size)
    if re > rs and ce > cs:
        out_m[rs:re, cs:ce] = m[rs - r0:re - r0, cs - c0:ce - c0]
        out_t[rs:re, cs:ce] = t[rs - r0:re - r0, cs - c0:ce - c0]
    return out_m, out_t
