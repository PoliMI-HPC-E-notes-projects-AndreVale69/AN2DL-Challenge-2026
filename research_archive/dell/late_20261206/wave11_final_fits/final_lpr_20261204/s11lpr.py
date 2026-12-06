"""Overnight 2026-12-03/04 Priority 1 final fit (prepared 2026-12-04 09:40 CET; run ONLY if the 3-seed strict gate passes).
Exact copy of final_lp_20261201/s10lp.py (deployed S-next-10c LP finals) with ONE change: the log-polar row radii come from the
adaptive-radius grid of ~/an2dl_overnight_20261203/lpr/lpr_grid.py (the same module the strict-fold trainer dell_lpr.py used):
monotone piecewise-linear log-radius map through (0, 1.5 px), (u0, g), (1, 128 px), g = clip(r50, R_ref/2, R_ref*2), failed
r50 -> original k11 grid. R_ref = median r50 (>0) of the final training population, computed once and frozen in R_ref.json.
r50 is image-only (channel mean), so it is invariant to the selective-RGB channel permutations; it is cached per image.
Same centre, angular sampling, D4 hooks, backbone, recipe, exposure (35,748) and updates (1,128); same selective-RGB inference.
Usage: s11lpr.py fit SEED | s11lpr.py infer SEED   (OUT = final_lpr_20261204)"""
import hashlib, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.home() / "an2dl_overnight_20261203/lpr"))
import lpr_grid as G
sys.path.insert(0, str(HERE.parent / "final_lp_20261201"))
import s10lp as B

_cache = {}


def r50_of(img):
    k = hashlib.sha1(img.astype(np.uint16).sum(2).tobytes()).hexdigest()
    if k not in _cache: _cache[k] = G.morph_r50(img)
    return _cache[k]


R_REF = None


def logpolar(img, bx=None, size=224):
    assert bx is None and size == 224 and img.shape == (256, 256, 3) and R_REF is not None
    g, _ = G.effective_g(r50_of(img), R_REF)
    return G.logpolar(img, G.radii(g, R_REF))


def main():
    global R_REF
    cmd, seed = sys.argv[1], int(sys.argv[2])
    B.OUT = HERE
    B.seed_config_orig = B.seed_config
    B.seed_config = lambda config, s: {**B.seed_config_orig(config, s), "view": "logpolar_adaptive_r50_S2",
                                       "authorization": "User 2026-12-03 overnight + 2026-12-04 continuation: adaptive-radius LP final fit"}
    B.torch.set_num_threads(4)
    m, train, template, hp, config = B.prior.preflight()
    rf = HERE / "R_ref.json"
    if not rf.exists():
        assert cmd == "fit", "R_ref must be frozen by a fit run first"
        from PIL import Image
        r = []
        for i in train.id:
            with Image.open(B.ROOT / "data/train" / f"{i}.png") as im: r.append(G.morph_r50(np.asarray(im.convert("RGB"))))
        r = np.array(r); B.C.write(rf, dict(R_ref=float(np.median(r[r > 0])), n=len(r), failed=int((r <= 0).sum()), FROZEN=G.FROZEN))
    R_REF = B.C.read(rf)["R_ref"]; print("R_ref", R_REF, flush=True)
    cfg = B.seed_config(config, seed); cfg["R_ref"] = R_REF
    with B.C.accelerator():
        extract, _ = B.C.historical(); extract.FG.crop_resize = logpolar; extract.d4 = B.lp_d4
        if cmd == "fit": B.fit(train, cfg, extract, seed)
        elif cmd == "infer": B.infer(template, cfg, extract, seed)


if __name__ == "__main__":
    main()
