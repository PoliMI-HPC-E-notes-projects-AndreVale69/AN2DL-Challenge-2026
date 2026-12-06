"""OOF validation (strict folds 1-4, CPU, read-only) of correcting HP6 on RGB-permuted inputs.
For each condition (clean + 5 channel permutations of the held-out images), using the per-fold permutation
helpers already used by S-next-5 validation:
  A (S-next-6 policy): selective (p>=.8, non-identity) soft_conf_tta for D2_full, raw HP6.
  B (proposed):        same D2_full, plus HP6 soft-marginalised over the posterior on the same selection:
                       sum_c post[c] * HP6(order compose(o, inverse(c))), using archived HP6 OOF on every order.
Gate (predeclared): B-A on clean >= -0.002 AND mean over the 5 permutations > 0.
"""
import os, sys, json
from pathlib import Path
ROOT = Path(os.environ["WAVE10_ROOT"]).resolve()
sys.path[:0] = [str(ROOT / "src/wave11_s_next")]
import run as prior
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
C, W, R = prior.C, prior.W, prior.R
OUT = prior.RUN / "final_s_next7_20261130"
V = prior.OUT / "S-next-5_validation"
HPO = ROOT / "outputs/runs/dell/wave12_adaptation_integration_20261128/oof"
ORD = C.ORDERS
m = C.development()
hp = {o: pd.read_csv(HPO / ("HP6.csv" if o == "RGB" else f"HP6__perm_{o}.csv")).set_index("id") for o in ORD}
res = {}
for cond in ("clean_d4", *[f"perm_{o}" for o in ORD[1:]]):
    o = "RGB" if cond == "clean_d4" else cond[5:]
    ys, A, B = [], [], []
    for fold in (1, 2, 3, 4):
        part = m[m.fold == fold].reset_index(drop=True); ids = part.id.to_numpy(str)
        helper = C.read(R.BOOT / f"fold{fold}/permutation_model.json")
        raw = W.read_images(ids, ROOT / "data/train"); obs = R.permute(raw, o)
        post = R.posterior_features(np.stack([R.features(im) for im in obs]), helper)
        sel = (post.max(1) >= .8) & (post.argmax(1) != 0)
        d_soft = pd.read_csv(V / f"fold{fold}/{cond}__soft_conf_tta.csv").set_index("id").loc[ids][C.PC].to_numpy()
        d_orig = pd.read_csv(V / f"fold{fold}/{cond}__original_d4.csv").set_index("id").loc[ids][C.PC].to_numpy()
        d = np.where(sel[:, None], d_soft, d_orig)
        h_raw = hp[o].loc[ids][C.PC].to_numpy()
        bank = np.stack([hp[R.compose(o, R.inverse(c))].loc[ids][C.PC].to_numpy() for c in ORD], 1)  # (n,6,10)
        h_cor = np.where(sel[:, None], np.einsum("nc,nck->nk", post, bank), h_raw)
        ys.append(part.label.to_numpy()); A.append(.5 * h_raw + .5 * d); B.append(.5 * h_cor + .5 * d)
        print(cond, fold, "selected", int(sel.sum()), "of", len(sel), flush=True)
    y = np.concatenate(ys); fa, fb = [f1_score(y, np.concatenate(z).argmax(1), average="weighted") for z in (A, B)]
    res[cond] = dict(A=fa, B=fb, delta=fb - fa)
perm = [res[k]["delta"] for k in res if k != "clean_d4"]
res["gate"] = dict(clean_ok=res["clean_d4"]["delta"] >= -.002, perm_mean=float(np.mean(perm)), passed=bool(res["clean_d4"]["delta"] >= -.002 and np.mean(perm) > 0))
C.write(OUT / "hp6_rgb_validation.json", res); print(json.dumps(res, indent=1))
