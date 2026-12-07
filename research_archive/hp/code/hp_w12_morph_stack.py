"""CPU test: do classic galaxy morphology statistics add information beyond the S-next-3 blend?

Features (asymmetry, smoothness/clumpiness, concentration, Gini, ellipticity, colour,
faint-light fraction, neighbours) are computed per strict training image. A multinomial
logistic stacker on [log p(S-next-3 OOF)] alone versus [log p + features] is evaluated
leave-one-fold-out over strict folds 1-4 (fit on three folds' out-of-fold rows, score the
fourth). Fixed hyperparameters, no search. Fold 0 / test never read.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "outputs/runs/hp/wave12_morph_stack_20261129"
OOF = ROOT / "outputs/runs/hp/wave11_boundary_rater_20261129/private/snext3_oof_clean_d4.csv"
PC = [f"p{i}" for i in range(10)]


def feats(a):
    a = a.astype(np.float64); L = a.mean(2)
    med = np.median(L); mad = 1.4826 * np.median(np.abs(L - med)) + 1e-6; z = (L - med) / mad
    m1 = ndi.binary_opening(z > 1.5, iterations=1); lab, n = ndi.label(m1)
    c = lab[118:138, 118:138]; ids = c[c > 0]
    if len(ids) == 0:
        return dict(found=0)
    k = np.bincount(ids).argmax(); M = lab == k
    I = np.where(M, np.clip(L - med, 0, None), 0.); tot = I.sum() + 1e-9
    yy, xx = np.indices(L.shape); cy, cx = (I * yy).sum() / tot, (I * xx).sum() / tot
    r = np.hypot(yy - cy, xx - cx); order = np.argsort(r[M]); cum = np.cumsum(I[M][order]) / tot; rr = r[M][order]
    r20, r50, r80 = (rr[np.searchsorted(cum, q)] for q in (.2, .5, .8))
    # moments
    dy, dx = yy - cy, xx - cx; mxx, myy, mxy = (I * dx * dx).sum() / tot, (I * dy * dy).sum() / tot, (I * dx * dy).sum() / tot
    lam = np.linalg.eigvalsh([[mxx, mxy], [mxy, myy]]); ell = 1 - np.sqrt(max(lam[0], 1e-9) / max(lam[1], 1e-9))
    # asymmetry about the centroid (shift so centroid is centre, rotate 180)
    sh = ndi.shift(np.clip(L - med, 0, None), (127.5 - cy, 127.5 - cx), order=1)
    Ms = ndi.shift(M.astype(float), (127.5 - cy, 127.5 - cx), order=0) > .5
    A = np.abs(sh - sh[::-1, ::-1])[Ms | Ms[::-1, ::-1]].sum() / (2 * sh[Ms].sum() + 1e-9)
    sm = ndi.gaussian_filter(sh, max(r50 / 4, 1)); S = np.clip(sh - sm, 0, None)[Ms].sum() / (sh[Ms].sum() + 1e-9)
    v = np.sort(I[M]); nn = len(v); gini = ((2 * np.arange(1, nn + 1) - nn - 1) * v).sum() / (nn * v.sum() + 1e-9)
    R_, G_, B_ = (np.clip(a[..., i] - np.median(a[..., i]), 0, None) for i in range(3))
    inner, outer = M & (r < r50), M & (r >= r50)
    col = lambda m: (B_[m].sum() - R_[m].sum()) / (B_[m].sum() + R_[m].sum() + 1e-9)
    faint = ((z > 1) & (z < 4) & (r < 2 * r80)).sum() / (M.sum() + 1e-9)
    neigh = len(set(np.unique(lab[(r < 3 * r80 + 5)])) - {0, k})
    return dict(found=1, area=np.log1p(M.sum()), r50=np.log1p(r50), conc=5 * np.log10((r80 + 1) / (r20 + 1)), ell=ell, A=A, S=S, gini=gini,
                col_in=col(inner), col_out=col(outer), col_grad=col(outer) - col(inner), faint=np.log1p(faint), neigh=neigh, snr=np.log1p(z[M].mean()))


def main():
    R.mkdir(parents=True, exist_ok=True); fp = R / "features.csv"
    d = pd.read_csv(OOF)
    if not fp.exists():
        rows = []
        for i, id_ in enumerate(d.id):
            with Image.open(ROOT / "data/train" / f"{id_}.png") as im:
                rows.append(dict(id=id_, **feats(np.asarray(im.convert("RGB")))))
            if i % 300 == 0: print("features", i, flush=True)
        pd.DataFrame(rows).fillna(0).to_csv(fp, index=False)
    F = pd.read_csv(fp).set_index("id").loc[d.id].fillna(0)
    lp = np.log(d[PC].to_numpy() + 1e-6); y = d.label.to_numpy(); fo = d.fold.to_numpy(); X2 = np.hstack([lp, F.to_numpy()])
    res = {}; preds = {"snext3_argmax": d[PC].to_numpy().argmax(1)}
    for name, X in (("stack_probs", lp), ("stack_probs+morph", X2)):
        p = np.zeros(len(y), int)
        for f in (1, 2, 3, 4):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)).fit(X[fo != f], y[fo != f])
            p[fo == f] = m.predict(X[fo == f])
        preds[name] = p
    for k, p in preds.items():
        c = f1_score(y, p, average=None, labels=range(10))
        res[k] = dict(wF1=f1_score(y, p, average="weighted"), macro=c.mean(), f1_c0=c[0], f1_c6=c[6], f1_c7=c[7],
                      per_fold=[round(f1_score(y[fo == f], p[fo == f], average="weighted"), 4) for f in (1, 2, 3, 4)])
    # univariate separation of class 0 vs 7 among 0/7 rows
    sub = d.label.isin([0, 7]).to_numpy(); from sklearn.metrics import roc_auc_score
    res["auc_0_vs_7"] = {c: round(roc_auc_score(y[sub] == 0, F.to_numpy()[sub][:, j]), 3) for j, c in enumerate(F.columns)}
    json.dump(res, open(R / "results.json", "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
