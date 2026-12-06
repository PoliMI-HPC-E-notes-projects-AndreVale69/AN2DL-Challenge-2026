"""Wave 6 Task D real-data diagnostic, exactly as PREREG.md (common probe; B = 10 log-prob features of the 13b members).
Gate per pair (6v7 or 0v7): dNLL(RESID) > 0, P[dNLL(RESID) > dNLL(NOISE)] >= .90, P[dNLL(RESID) > dNLL(SHARP)] >= .80.
Strict development images only (fold 0 sealed, no test images)."""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from w6feats import resid_features, sharp_features
IMG = Path.home() / "AN2DL-Challenge-2026/data/train"
RUNS = Path.home() / "AN2DL-X58/outputs/runs/x58/overnight_20261203"; PORT = Path.home() / "an2dl_reports/architecture_screen_20261205/inputs"
os.environ["OVN_KO"] = str(PORT / "members"); sys.path.insert(0, str(RUNS))


def feat(i):
    a = np.asarray(Image.open(IMG / f"{i}.png").convert("RGB")); z = resid_features(a); z.update(sharp_features(a)); return i, z


if __name__ == "__main__":
    from common import Ref, load_dir, PC
    ref = Ref(); y = ref.y
    cache = HERE / "resid_dev.csv"
    if not cache.exists():
        with Pool(10) as p: rows = p.map(feat, list(ref.ids), chunksize=8)
        pd.DataFrame({i: z for i, z in rows}).T.loc[ref.ids].to_csv(cache)
    S = pd.read_csv(cache, index_col=0).loc[ref.ids]
    RC = [c for c in S.columns if c.startswith("res_")]; SC = [c for c in S.columns if c.startswith("sharp_")]
    tpu = np.mean([load_dir(PORT / f"out/ctl_s{s}").loc[ref.ids, PC].to_numpy() for s in (42, 43, 44)], 0)
    mem = {"hp6": ref.h, "ctl": tpu, "lp": np.mean(list(ref.lps.values()), 0), "b": ref.b, "l": ref.l}
    out = {}
    for a_, b_ in ((6, 7), (0, 7)):
        sel = np.isin(y, [a_, b_]); yy = (y[sel] == b_).astype(int); grp = ref.grp[sel]
        Bm = np.column_stack([np.log(np.clip(m[sel][:, c], 1e-6, 1)) for m in mem.values() for c in (a_, b_)])
        R = S.loc[ref.ids[sel], RC].to_numpy(); Sh = S.loc[ref.ids[sel], SC].to_numpy(); N = np.random.default_rng(1).normal(size=R.shape)
        def oos(X):
            P = np.zeros((5, len(yy)))
            for k in range(5):
                for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=k).split(X, yy, grp):
                    sc = StandardScaler().fit(X[tr]); P[k, te] = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X[tr]), yy[tr]).predict_proba(sc.transform(X[te]))[:, 1]
            return P.mean(0)
        p = {"B": oos(Bm), "RESID": oos(np.hstack([Bm, R])), "NOISE": oos(np.hstack([Bm, N])), "SHARP": oos(np.hstack([Bm, Sh])), "SHARP+RESID": oos(np.hstack([Bm, Sh, R]))}
        nll = lambda q, ix: -np.mean(yy[ix] * np.log(np.clip(q[ix], 1e-7, 1)) + (1 - yy[ix]) * np.log(np.clip(1 - q[ix], 1e-7, 1)))
        allix = np.arange(len(yy)); ug = np.unique(grp); mg = {g: np.flatnonzero(grp == g) for g in ug}; rng = np.random.default_rng(0)
        dn, ds = [], []
        for _ in range(1000):
            ix = np.concatenate([mg[g] for g in rng.choice(ug, len(ug))])
            dn.append(nll(p["NOISE"], ix) - nll(p["RESID"], ix)); ds.append(nll(p["SHARP"], ix) - nll(p["RESID"], ix))
        o = dict(n=int(sel.sum()), nll_B=nll(p["B"], allix))
        for k in ("RESID", "NOISE", "SHARP", "SHARP+RESID"): o[f"dNLL_{k}"] = nll(p["B"], allix) - nll(p[k], allix)
        for k, q in p.items(): o[f"auroc_{k}"] = roc_auc_score(yy, q); o[f"bacc_{k}"] = balanced_accuracy_score(yy, q > .5)
        o["auroc_RESID_only"] = roc_auc_score(yy, oos(R)); o["auroc_SHARP_only"] = roc_auc_score(yy, oos(Sh))
        o["P_resid_gt_noise"] = float(np.mean(np.array(dn) > 0)); o["P_resid_gt_sharp"] = float(np.mean(np.array(ds) > 0))
        o["pass"] = bool(o["dNLL_RESID"] > 0 and o["P_resid_gt_noise"] >= .9 and o["P_resid_gt_sharp"] >= .8)
        out[f"{a_}v{b_}"] = o
    out["D_GATE_PASS"] = any(v["pass"] for v in out.values())
    print(json.dumps(out, indent=1, default=float)); json.dump(out, open(HERE / "qualify_real_d.json", "w"), indent=1, default=float)
