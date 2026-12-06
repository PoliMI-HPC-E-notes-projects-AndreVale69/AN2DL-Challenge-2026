"""Score replay npz files: per member (dir) and seed, weighted F1 of every variant x policy, loss vs clean/ident,
paired group bootstrap (fold-stratified, 2000 draws) of the loss, and correct->wrong flips by true class.
Usage: score_replay.py OUTDIR [seeds...]  (folds present are used; report says which)."""
import sys, glob, re
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score

out = Path(sys.argv[1]); seeds = sys.argv[2:]
files = sorted(glob.glob(str(out / "s*_fold*.npz")))
by = {}
for f in files:
    s, k = re.search(r"s(\d+)_fold(\d)", f).groups()
    if seeds and s not in seeds: continue
    by.setdefault(s, []).append(np.load(f))


def wf1(y, p): return f1_score(y, p, average="weighted")


rng = np.random.default_rng(0)
for s, zs in sorted(by.items()):
    V = list(zs[0]["variants"]); Pol = list(zs[0]["policies"])
    y = np.concatenate([z["label"] for z in zs]); g = np.concatenate([z["group"] for z in zs]); fo = np.concatenate([z["fold"] for z in zs])
    prob = np.concatenate([z["prob"] for z in zs], axis=2)  # (6,3,n,10)
    pred = prob.argmax(-1); n = len(y)
    print(f"== seed {s} folds {[int(z['fold'][0]) for z in zs]} n={n}")
    base = pred[0, 0]; b0 = wf1(y, base)
    # group bootstrap indices, stratified by fold
    ug = {f: np.unique(g[fo == f]) for f in np.unique(fo)}
    gi = {gg: np.flatnonzero(g == gg) for gg in np.unique(g)}
    draws = [np.concatenate([gi[x] for f in ug for x in rng.choice(ug[f], len(ug[f]))]) for _ in range(500)]
    print(f"{'variant':6} " + " ".join(f"{p:>22}" for p in Pol))
    for vi, v in enumerate(V):
        row = []
        for pi, p in enumerate(Pol):
            a = wf1(y, pred[vi, pi]); d = a - b0
            bs = np.array([wf1(y[ix], pred[vi, pi][ix]) - wf1(y[ix], base[ix]) for ix in draws])
            row.append(f"{a:.4f} {d:+.4f} [{np.quantile(bs, .05):+.3f},{np.quantile(bs, .95):+.3f}]")
        print(f"{v:6} " + " ".join(f"{r:>22}" for r in row))
    for vi, v in enumerate(V[1:], 1):
        for pi, p in enumerate(Pol):
            if p == "hard" and v not in ("perm", "mixA", "mixT"): continue
            broke = (base == y) & (pred[vi, pi] != y); fixed = (base != y) & (pred[vi, pi] == y)
            cls = np.bincount(y[broke], minlength=10)
            print(f"  flips {v:5} {p:5}: broken {broke.sum():3d} fixed {fixed.sum():3d}  broken by class " + " ".join(f"{c}:{k}" for c, k in enumerate(cls) if k))
    post = np.concatenate([z["post"] for z in zs], axis=2)  # (6,6,n)
    for vi, v in enumerate(V):
        sel = (post[vi].max(0) >= .8) & (post[vi].argmax(0) != 0)
        print(f"  RGB-flagged {v:5}: {sel.mean():.3f}")
