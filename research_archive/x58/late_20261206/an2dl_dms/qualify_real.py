"""DMS stage A0, real-data conditional-information check (X58 CPU, 2026-12-05). Fixed before running:
Population: the 2,104 strict development images (folds 1-4; fold 0 never read). Geometry summaries Z are label-free.
B (existing evidence) = log of 13b member OOF probabilities for the two classes of the pair (HP6, TPU ctl bag, LP bag,
    B bag, L bag; 10 features) + confounders C (log total flux, r50, concentration r80/r20, second-moment axis ratio).
Pairs: 6 vs 7 and 0 vs 7 (images whose TRUE label is in the pair).
Model: standardised L2 logistic regression (C=1.0), 5-fold StratifiedGroupKFold by family group, repeated over 5 split seeds.
Compare pooled out-of-split NLL for B, B+Z, and B+N (N = 10 Gaussian noise features, same count as Z).
PASS (gate to spend GPU time; NOT a promotion criterion): for at least one pair,
   dNLL(Z) = NLL(B) - NLL(B+Z) > 0  AND  dNLL(Z) - dNLL(N) > 0 in >= 90% of 1,000 group-bootstrap draws.
Also reported: Z-only AUROC, and Z-only AUROC after residualising Z on C (does geometry only recover brightness/size/shape?).
"""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from dms_targets import dense_targets, summaries
IMG = Path.home() / "AN2DL-Challenge-2026/data/train"
RUNS = Path.home() / "AN2DL-X58/outputs/runs/x58/overnight_20261203"; PORT = Path.home() / "an2dl_reports/architecture_screen_20261205/inputs"
os.environ["OVN_KO"] = str(PORT / "members"); sys.path.insert(0, str(RUNS))


def feat(i):
    a = np.asarray(Image.open(IMG / f"{i}.png").convert("RGB"))
    z = summaries(dense_targets(a))
    g = a.mean(-1).astype(np.float64); g = np.clip(g - np.median(g[:16]), 0, None); yy, xx = np.mgrid[0:256, 0:256] - 127.5
    r = np.hypot(yy, xx).ravel(); o = np.argsort(r); cf = np.cumsum(g.ravel()[o]); tot = cf[-1] + 1e-9
    r20, r50, r80 = (r[o][np.searchsorted(cf, q * tot)] for q in (.2, .5, .8))
    m = g / tot; cxx, cyy, cxy = (m * xx * xx).sum(), (m * yy * yy).sum(), (m * xx * yy).sum()
    ev = np.linalg.eigvalsh([[cxx, cxy], [cxy, cyy]])
    z.update(c_flux=np.log(tot), c_r50=r50, c_conc=np.log((r80 + 1) / (r20 + 1)), c_axis=np.sqrt(max(ev[0], 1e-9) / ev[1]))
    return i, z


if __name__ == "__main__":
    from common import Ref, load_dir, PC
    ref = Ref(); y = ref.y
    cache = HERE / "summaries_dev.csv"
    if not cache.exists():
        with Pool(12) as p: rows = p.map(feat, list(ref.ids), chunksize=8)
        pd.DataFrame({i: z for i, z in rows}).T.loc[ref.ids].to_csv(cache)
    S = pd.read_csv(cache, index_col=0).loc[ref.ids]
    ZC = [c for c in S.columns if not c.startswith("c_")]; CC = [c for c in S.columns if c.startswith("c_")]
    tpu = np.mean([load_dir(PORT / f"out/ctl_s{s}").loc[ref.ids, PC].to_numpy() for s in (42, 43, 44)], 0)
    mem = {"hp6": ref.h, "ctl": tpu, "lp": np.mean(list(ref.lps.values()), 0), "b": ref.b, "l": ref.l}
    out = {}
    for a_, b_ in ((6, 7), (0, 7)):
        sel = np.isin(y, [a_, b_]); yy = (y[sel] == b_).astype(int); grp = ref.grp[sel]
        Bm = np.column_stack([np.log(np.clip(m[sel][:, c], 1e-6, 1)) for m in mem.values() for c in (a_, b_)] + [S.loc[ref.ids[sel], CC].to_numpy()])
        Z = S.loc[ref.ids[sel], ZC].to_numpy(); N = np.random.default_rng(1).normal(size=Z.shape)
        def oos(X):
            P = np.zeros((5, len(yy)))
            for k in range(5):
                for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=k).split(X, yy, grp):
                    sc = StandardScaler().fit(X[tr]); P[k, te] = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr]), yy[tr]).predict_proba(sc.transform(X[te]))[:, 1]
            return P.mean(0)
        pB, pZ, pN = oos(Bm), oos(np.hstack([Bm, Z])), oos(np.hstack([Bm, N]))
        nll = lambda p, ix: -np.mean(yy[ix] * np.log(np.clip(p[ix], 1e-7, 1)) + (1 - yy[ix]) * np.log(np.clip(1 - p[ix], 1e-7, 1)))
        allix = np.arange(len(yy)); ug = np.unique(grp); mem_g = {g: np.flatnonzero(grp == g) for g in ug}; rng = np.random.default_rng(0)
        draws = []
        for _ in range(1000):
            ix = np.concatenate([mem_g[g] for g in rng.choice(ug, len(ug))])
            draws.append((nll(pB, ix) - nll(pZ, ix)) - (nll(pB, ix) - nll(pN, ix)))
        Cm = S.loc[ref.ids[sel], CC].to_numpy(); Zr = Z - LinearRegression().fit(Cm, Z).predict(Cm)
        zonly = oos(Z); zres = oos(Zr); conly = oos(Cm)
        acc = lambda p: float(((p > .5) == yy).mean())
        out[f"{a_}v{b_}"] = dict(n=int(sel.sum()), nll_B=nll(pB, allix), dNLL_Z=nll(pB, allix) - nll(pZ, allix), dNLL_noise=nll(pB, allix) - nll(pN, allix),
                                 P_Z_beats_noise=float(np.mean(np.array(draws) > 0)), acc_B=acc(pB), acc_BZ=acc(pZ),
                                 auroc_Z_only=roc_auc_score(yy, zonly), auroc_Z_resid_on_C=roc_auc_score(yy, zres), auroc_C_only=roc_auc_score(yy, conly),
                                 auroc_B=roc_auc_score(yy, pB), auroc_BZ=roc_auc_score(yy, pZ))
        o = out[f"{a_}v{b_}"]; o["pass"] = bool(o["dNLL_Z"] > 0 and o["P_Z_beats_noise"] >= .9)
    out["GATE_PASS"] = any(v["pass"] for k, v in out.items() if isinstance(v, dict))
    out["class_medians"] = S.assign(y=y).groupby("y")[["pitch_med", "obl_frac", "arm_evid", "cont_obl", "hand"]].median().round(4).to_dict()
    print(json.dumps(out, indent=1, default=float)); json.dump(out, open(HERE / "qualify_real.json", "w"), indent=1, default=float)
