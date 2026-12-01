"""Night 2026-11-29 Dell queue: data/label-handling variants of D2_full (no architecture change).

Each variant is Dell phase2 D2_full exactly (depth 4, seed 42, 12 ep, batch 32, D4, same LR groups, strict
folds 1-4, fold 0 sealed, test never read) with ONE change to how the training labels are used:
  ls10  : cross-entropy with label smoothing 0.1 (labels are noisy on the 0/7 and 6/7 boundaries:
          blinded raters matched the label on only ~45% of *correct* boundary controls).
  cwsqrt: class-weighted CE, w_c proportional to n_c^-0.5 (mean 1 over training rows); class 0 recall is
          50/133 in S-next-3 OOF.
  gain  : photometric gain augmentation (kept for completeness; queued only if the dark-sky probe shows
          a material drop).
Usage: variants.py <variant> [folds...]
"""
import sys, types
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as TF

W = Path(__file__).resolve().parents[1] / "wave11_foundation_optimization_20261128"
sys.path.insert(0, str(W / "phase2/source"))
import worker  # noqa: E402
from core import accelerator, development  # noqa: E402

import os  # noqa: E402
VAR = sys.argv[1]
SEED = int(os.environ.get("SEED_OVERRIDE", "42"))
worker.SEED = SEED  # fit() and run() read SEED from worker globals (recorded in config.json)
OUT = Path(__file__).resolve().parent / (f"jobs/D2_full_{VAR}" if SEED == 42 else f"confirm/D2_full_{VAR}_s{SEED}")
RECIPE = {"depth": 4, "labels": VAR}
GEN = torch.Generator().manual_seed(4242)


def shim(**kw):
    ns = types.SimpleNamespace(**{k: getattr(TF, k) for k in dir(TF) if not k.startswith("__")})
    ns.cross_entropy = lambda logits, y, **k: TF.cross_entropy(logits, y, **{**kw, **k})
    return ns


if VAR == "ls10":
    worker.F = shim(label_smoothing=0.1)
elif VAR == "cwsqrt":
    W_ = None

    def ce(logits, y, **k):
        return TF.cross_entropy(logits, y, weight=W_.to(logits.device), **k)
    ns = shim(); ns.cross_entropy = ce; worker.F = ns
elif VAR == "gain":
    _orig = worker.input_batch

    def gain_batch(pixels, views, info, device, extract):
        if torch.is_grad_enabled():
            x = torch.from_numpy(pixels).float(); n = x.shape[0]
            g = torch.where(torch.rand(n, generator=GEN) < .5, .45 + .55 * torch.rand(n, generator=GEN), torch.ones(n))
            pixels = torch.round(x * g[:, None, None, None]).clamp_(0, 255).to(torch.uint8).numpy()
        return _orig(pixels, views, info, device, extract)
    worker.input_batch = gain_batch
elif VAR == "rot":
    # Galaxies have no preferred orientation: continuous rotation (uniform 0-90 deg on top of the random
    # D4 view, reflection padding of the sky, bilinear) during training only; evaluation unchanged.
    _orig = worker.input_batch

    def rot_batch(pixels, views, info, device, extract):
        x = _orig(pixels, views, info, device, extract)
        if torch.is_grad_enabled():
            n = x.shape[0]
            a = (torch.rand(n, generator=GEN) * (np.pi / 2)).to(x.device)
            c, s = torch.cos(a), torch.sin(a); z = torch.zeros_like(a)
            theta = torch.stack([torch.stack([c, -s, z], 1), torch.stack([s, c, z], 1)], 1)
            grid = TF.affine_grid(theta, x.shape, align_corners=False)
            x = TF.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        return x
    worker.input_batch = rot_batch
elif VAR == "asinh":
    # HP Wave 12 promoted (secondary gate, class-0 +0.040 vs HP's own base). Exact HP formula applied to
    # every 256 px image (train AND evaluation) before the usual crop/resize: arcsinh(3(x-median)/std),
    # global per-image statistics, min-max to uint8.
    _orig_resize = worker.resize

    def asinh_u8(a):
        a = a.astype(np.float64)
        s = np.arcsinh((a - np.median(a)) / (a.std() + 1e-6) * 3)
        return (255 * (s - s.min()) / (np.ptp(s) + 1e-9)).astype(np.uint8)

    worker.resize = lambda pixels, extract: _orig_resize(np.stack([asinh_u8(a) for a in pixels]), extract)
elif VAR in ("res256", "res320"):
    # 2026-11-30 (logbook 29/11 'Image Size'): D2_full bicubic-shrinks the native 256 px cutouts to 224.
    # res256 keeps native pixels (no resampling: thin arms/faint threads preserved); res320 upsamples to test
    # whether a larger feature map (10x10 vs 7x7 at the last stage) helps even without new detail.
    # Train AND evaluation use the same size; everything else is D2_full.
    SIZE = int(VAR[3:])
    worker.resize = lambda pixels, extract: np.stack([np.ascontiguousarray(a) if a.shape[0] == SIZE else extract.FG.crop_resize(a, None, size=SIZE) for a in pixels])
elif VAR in ("cns", "cns256", "cnb"):
    # cnb (2026-11-30 evening): DINOv3 ConvNeXt-Base (timm, revision 8e953102, sha256 afa69ae6...), same recipe;
    # Kaggle T4 3-seed result bag +0.0099 blend, P 1.00 -> extra Dell seeds paired with D2_full s45/s46.
    # 2026-11-30: larger borrowed eyes. DINOv3 ConvNeXt-Small (LVD-1689M, public timm weights, revision
    # 9a0c319a, sha256 d6888643...) in place of ConvNeXt-Tiny; identical head, LR groups (stem + 4 stages),
    # schedule, augmentation, normalisation (ImageNet mean/std from its config). cns256 = native 256 px.
    import json as _json, hashlib as _hl, timm
    from safetensors.torch import load_file
    from model import Foundation
    _ARCH = "convnext_base" if VAR == "cnb" else "convnext_small"
    _WD = Path(__file__).resolve().parents[1] / ("direct_weights_dinov3_base" if VAR == "cnb" else "direct_weights_dinov3_small")
    _ST = _WD / "model.safetensors"
    _SHA = "afa69ae6094b5b04a488" if VAR == "cnb" else "d6888643d396f63c881f"

    def FACTORY(recipe):
        assert _hl.file_digest(_ST.open("rb"), "sha256").hexdigest().startswith(_SHA)
        cfg = _json.loads((_WD / "config.json").read_text()); pc = cfg["pretrained_cfg"]
        bb = timm.create_model(_ARCH, pretrained=False, num_classes=0)
        bb.load_state_dict(load_file(str(_ST)), strict=True)
        net = Foundation(recipe, backbone=bb)
        net.info = dict(mean=pc["mean"], std=pc["std"], interpolation=pc["interpolation"], arch=_ARCH,
                        weights=str(_ST), weights_sha256=_SHA, revision=(_WD / "revision").read_text().strip())
        return net
    if VAR == "cns256":
        worker.resize = lambda pixels, extract: np.stack([np.ascontiguousarray(a) for a in pixels])
elif VAR == "ep24":
    # 2026-11-30 (Astra 6.2 rank 2; logbook 01/12 'don't chain a beast that never ran wild'): 24 epochs instead
    # of 12. Same peak LRs, wd, one-epoch warmup; cosine stretched over the longer run. Fixed endpoint (ep 24).
    worker.EPOCHS = 24
elif VAR == "wd01":
    # 2026-11-30 (Astra 6.2 rank 3; logbook 01/12): AdamW weight decay 0.01 instead of 0.05, all else D2_full.
    _AdamW = torch.optim.AdamW
    torch.optim.AdamW = lambda groups, weight_decay=.05, **k: _AdamW(groups, weight_decay=.01, **k)
elif VAR == "base":
    pass  # unmodified D2_full; used with SEED_OVERRIDE for extra baseline seeds (noise estimate, seed bag)
elif VAR.startswith("combo:"):
    raise SystemExit("combo variants are defined only after single-change verdicts")
else:
    raise SystemExit(f"unknown variant {VAR}")


def main():
    global W_
    folds = [int(a) for a in sys.argv[2:]] or [1, 2, 3, 4]
    m = development()
    with accelerator() as fd:
        for tag, f in [("qualify", 4), *[("fit", f) for f in folds]]:
            if VAR == "cwsqrt":
                n = np.bincount(m[m.fold != f].label.to_numpy(), minlength=10).astype(float)
                w = n ** -.5; w = w / (w * n).sum() * n.sum()  # mean weight 1 over training rows
                W_ = torch.tensor(w, dtype=torch.float32)
            kw = {"factory": FACTORY} if "FACTORY" in globals() else {}
            worker.run(tag, RECIPE, f, OUT / ("qualify" if tag == "qualify" else f"fold{f}"), "xpu", fd, **kw)
            print("DONE", VAR, tag, f, flush=True)


if __name__ == "__main__":
    main()
