"""HP6 s42: weighted F1 per variant for policies ident / soft (deployed) / hard / gbsoft / gbhard, delta vs clean-ident,
paired group bootstrap (fold-stratified) of gbsoft - soft."""
import glob
import numpy as np
from sklearn.metrics import f1_score
zs = [np.load(f"out_hp6/s42_fold{f}.npz") for f in (1, 2, 3, 4)]; gs = [np.load(f"out_hp6/s42_fold{f}_gb.npz") for f in (1, 2, 3, 4)]
y = np.concatenate([z["label"] for z in zs]); g = np.concatenate([z["group"] for z in zs]); fo = np.concatenate([z["fold"] for z in zs])
P = np.concatenate([np.concatenate([z["prob"], q["prob_gb"]], 1) for z, q in zip(zs, gs)], 2)  # (6,5,n,10)
pol = ["ident", "soft", "hard", "gbsoft", "gbhard"]; V = list(zs[0]["variants"]); pred = P.argmax(-1)
w = lambda p, ix=slice(None): f1_score(y[ix], p[ix], average="weighted")
b0 = w(pred[0, 0]); rng = np.random.default_rng(0)
ug = {f: np.unique(g[fo == f]) for f in np.unique(fo)}; gi = {x: np.flatnonzero(g == x) for x in np.unique(g)}
draws = [np.concatenate([gi[x] for f in ug for x in rng.choice(ug[f], len(ug[f]))]) for _ in range(1000)]
print("variant " + " ".join(f"{p:>8}" for p in pol) + "   gbsoft-soft [P>0]")
for vi, v in enumerate(V):
    d = [w(pred[vi, k]) - b0 for k in range(5)]
    bs = np.array([w(pred[vi, 3], ix) - w(pred[vi, 1], ix) for ix in draws])
    print(f"{v:7s} " + " ".join(f"{x:+.4f}" for x in d) + f"   {d[3]-d[1]:+.4f} [{(bs > 0).mean():.2f}]")
