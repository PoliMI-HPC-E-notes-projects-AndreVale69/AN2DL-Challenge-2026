import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
P = [f"p{i}" for i in range(10)]
a = pd.read_csv("x58_texture/x58_seed43_strict_oof_conditions.csv")
md = pd.read_csv("train_modes.csv")
conds = list(dict.fromkeys(a.cond))
W = {c: g.set_index("id") for c, g in a.groupby("cond")}
base = W["identity"].join(md.set_index("id")); y = base.label.to_numpy(); ids = base.index
pred = {c: W[c].loc[ids][P].to_numpy().argmax(1) for c in conds}
g = base.safety_guard.to_numpy(); fo = base.fold.to_numpy()
fam = {f: np.unique(g[fo == f]) for f in (1, 2, 3, 4)}
idx_of = pd.Series(np.arange(len(base))).groupby(g).apply(np.array).to_dict()
rng = np.random.default_rng(11); B = 1000
boots = [np.concatenate([np.concatenate([idx_of[x] for x in rng.choice(fam[f], len(fam[f]))]) for f in (1, 2, 3, 4)]) for _ in range(B)]
def wf(p, ix): return f1_score(y[ix], p[ix], average="weighted")
pairs = [("blur", "identity"), ("skyblur", "identity"), ("galblur_oraclenorm", "identity"), ("blur_oraclenorm", "blur"),
         ("skyblur_oraclenorm", "identity"), ("blur_renoise", "identity"), ("blur_renoise", "blur"), ("renoise", "identity")]
for a_, b_ in pairs:
    v = np.array([wf(pred[a_], ix) - wf(pred[b_], ix) for ix in boots])
    print(f"{a_:20s} - {b_:9s} {wf(pred[a_], np.arange(len(y))) - wf(pred[b_], np.arange(len(y))):+.4f}  95% [{np.quantile(v,.025):+.4f}, {np.quantile(v,.975):+.4f}]")
print("\naccuracy by acquisition mode")
for c in conds:
    print(f"{c:20s}", " ".join(f"{m}:{(pred[c][base['mode'].values==m]==y[base['mode'].values==m]).mean():.3f}" for m in "ABC"))
print("\nper-class F1: identity / blur / skyblur / galblur_on / blur_renoise")
for k in range(10):
    print(k, " ".join(f"{f1_score(y==k, pred[c]==k):.2f}" for c in ("identity", "blur", "skyblur", "galblur_oraclenorm", "blur_renoise")))
print("\npredicted mix % identity:", np.round(np.bincount(pred['identity'], minlength=10) / len(y) * 100, 1))
print("predicted mix % skyblur :", np.round(np.bincount(pred['skyblur'], minlength=10) / len(y) * 100, 1))
