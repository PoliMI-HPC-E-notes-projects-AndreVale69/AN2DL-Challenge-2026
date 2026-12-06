"""Decompose the mixture loss (soft policy) by which corruption families each image received, and RGB-detector outcome."""
import sys, glob
import numpy as np
from sklearn.metrics import f1_score
sys.path.insert(0, "/home/andre/an2dl_replay"); import replay_common as RC
out = sys.argv[1]; seed = sys.argv[2]; pol = sys.argv[3] if len(sys.argv) > 3 else "soft"
zs = [np.load(f) for f in sorted(glob.glob(f"{out}/*s{seed}_fold*.npz"))]
ids = np.concatenate([z["ids"] for z in zs]); y = np.concatenate([z["label"] for z in zs])
prob = np.concatenate([z["prob"] for z in zs], 2); post = np.concatenate([z["post"] for z in zs], 2)
V = list(zs[0]["variants"]); P = list(zs[0]["policies"]); pi = P.index(pol)
base = prob[0, 0].argmax(-1); b0 = f1_score(y, base, average="weighted")
for v in ("mixA", "mixT"):
    vi = V.index(v); pred = prob[vi, pi].argmax(-1)
    specs = [RC.spec(i, v) for i in ids]
    fam = np.array(["+".join(sorted(n for n, _ in s)) or "none" for s in specs])
    perm = np.array([next((p for n, p in s if n == "permute"), "RGB") for s in specs])
    k = post[vi].argmax(0); fl = (post[vi].max(0) >= .8) & (k != 0)
    # correct detection: the detected order equals the applied permutation (undo restores RGB)
    det = np.where(fl, np.array(RC.ORDERS)[k], "RGB")
    ok = det == perm
    tot = f1_score(y, pred, average="weighted") - b0
    print(f"== {v} policy {pol}: total dwF1 {tot:+.4f}; permuted {np.mean(perm!='RGB'):.3f}, detector correct on permuted {ok[perm!='RGB'].mean():.3f}, false flags on unpermuted {fl[perm=='RGB'].mean():.3f}")
    # counterfactual: replace predictions of a subset by clean predictions -> contribution of that subset
    def contrib(mask):
        p2 = pred.copy(); p2[mask] = base[mask]; return tot - (f1_score(y, p2, average="weighted") - b0)
    for name, m in [("permuted & detector wrong", (perm != "RGB") & ~ok), ("permuted & detector right", (perm != "RGB") & ok),
                    ("unpermuted & false flag", (perm == "RGB") & fl)] + [(f"family {f}", fam == f) for f in sorted(set(fam))]:
        br = ((base == y) & (pred != y) & m).sum(); fx = ((base != y) & (pred == y) & m).sum()
        print(f"  {name:38s} n={m.sum():4d} contribution {contrib(m):+.4f}  broken {br:3d} fixed {fx:3d}")
    tone = np.array([any(n == "gamma" for n, _ in s) for s in specs]); bl = np.array([any(n == "blur" for n, _ in s) for s in specs])
    sat = np.array([any(n == "saturation" for n, _ in s) for s in specs])
    for name, m in [("any gamma", tone), ("any blur", bl), ("any saturation", sat), ("any permutation", perm != "RGB")]:
        print(f"  {name:38s} n={m.sum():4d} contribution {contrib(m):+.4f}; detector right on permuted within: {ok[m & (perm!='RGB')].mean() if (m & (perm!='RGB')).any() else float('nan'):.3f}")
