import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, glob
from sklearn.metrics import f1_score
P = [f"p{i}" for i in range(10)]
fx = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("x58_fix/x58_fix_folds*.csv"))])
dec = pd.read_csv("x58_texture/x58_seed43_strict_oof_conditions.csv")
allc = pd.concat([dec[dec.cond == "identity"], fx])
W = {c: g.set_index("id") for c, g in allc.groupby("cond")}
base = W["identity"].join(pd.read_csv("train_modes.csv").set_index("id")); ids = base.index; y = base.label.to_numpy()
pred = {c: W[c].loc[ids][P].to_numpy().argmax(1) for c in W}
assert all(len(W[c]) == 2104 for c in W)
g = base.safety_guard.to_numpy(); fo = base.fold.to_numpy()
fam = {f: np.unique(g[fo == f]) for f in (1, 2, 3, 4)}
idx_of = pd.Series(np.arange(len(base))).groupby(g).apply(np.array).to_dict()
rng = np.random.default_rng(13)
boots = [np.concatenate([np.concatenate([idx_of[x] for x in rng.choice(fam[f], len(fam[f]))]) for f in (1, 2, 3, 4)]) for _ in range(1000)]
def wf(p, ix=slice(None)): return f1_score(y[ix], p[ix], average="weighted")
print("pooled wF1 (2104 strict OOF):")
for c in ["identity", "s0.0_knorm", "s0.0_krenoise", "s0.7", "s0.7_knorm", "s0.7_krenoise", "s1.0", "s1.0_knorm", "s1.0_krenoise"]:
    pf = [wf(pred[c], fo == f) for f in (1, 2, 3, 4)]
    print(f"  {c:15s} {wf(pred[c]):.4f}  folds {np.round(pf, 3)}  macro {f1_score(y, pred[c], average='macro'):.4f}")
for a, b in [("s0.0_krenoise", "identity"), ("s0.0_knorm", "identity"), ("s0.7_krenoise", "s0.7"), ("s0.7_krenoise", "identity"),
             ("s0.7_knorm", "s0.7"), ("s1.0_krenoise", "s1.0"), ("s1.0_krenoise", "identity")]:
    v = np.array([wf(pred[a], ix) - wf(pred[b], ix) for ix in boots])
    print(f"{a:14s} - {b:13s} {wf(pred[a]) - wf(pred[b]):+.4f} [{np.quantile(v, .025):+.4f}, {np.quantile(v, .975):+.4f}]")
print("\nclass-0 F1:", {c: round(f1_score(y == 0, pred[c] == 0), 3) for c in ("identity", "s0.7", "s0.7_krenoise", "s1.0", "s1.0_krenoise")})
print("pred class-7 share %:", {c: round((pred[c] == 7).mean() * 100, 1) for c in ("identity", "s0.7", "s0.7_krenoise", "s1.0", "s1.0_krenoise")})
