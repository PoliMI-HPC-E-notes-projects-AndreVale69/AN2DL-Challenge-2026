"""Promotion gate for K21 ctl (Dell XPU bf16) replacing the deployed HP6 slot (2026-12-04, written before s43/s44 results).
Per seed and 3-seed bag, variant (a) replace and (b) (HP6+X)/2, strict folds 1-4 vs deployed 10c (0.8498566).
Gate: bag >= +0.003, every paired seed delta > 0, bootstrap P >= 0.90, 3 seeds."""
import os
from pathlib import Path
import numpy as np, pandas as pd
from common import *

K = Path(os.environ.get("K21_OUT", Path.home() / "an2dl_overnight_20261203/k21dell/out")); ARM = os.environ.get("K21_ARM", "ctl"); BASE = os.environ.get("K21_BASE")  # BASE=ctl -> matched arm-vs-ctl comparison
r = Ref()


def load(s, a=None):
    a = a or ARM
    fs = sorted((K / f"{a}_s{s}").glob("fold[1-4].csv"))
    if len(fs) < 4: return None
    t = pd.concat([pd.read_csv(p) for p in fs]).set_index("id"); return t.loc[r.ids, PC].to_numpy()


def rep(name, X, Bh):
    rest = .65 * (np.mean([r.lps[s] for s in (42, 43, 44)], 0) + r.b + r.l) / 3; out = {}
    for v, fn in (("(a) replace", lambda z: z), ("(b) (HP6+X)/2", lambda z: (r.h + z) / 2)):
        Q, R = .35 * fn(X) + rest, .35 * fn(Bh) + rest
        o = r.compare(Q, R); o["folds"] = [wf1(r.y[r.fold == f], Q[r.fold == f]) - wf1(r.y[r.fold == f], R[r.fold == f]) for f in (1, 2, 3, 4)]
        print(f"\n[{name} {v}] folds [1,2,3,4] | n {len(r.y)}\n  blend", fmt(o)); out[v] = o
    return out


S = {s: load(s) for s in (42, 43, 44)}; S = {s: x for s, x in S.items() if x is not None}
BS = {s: load(s, BASE) for s in S} if BASE else {s: r.h for s in S}
print("ARM", ARM, "vs", BASE or "deployed HP6", "| dir", K)
print("deployed reference %.7f | complete seeds %s" % (wf1(r.y, r.R), sorted(S)))
for s, x in S.items(): print(f"  standalone ctl s{s} {wf1(r.y, x):.4f} (HP6 {wf1(r.y, r.h):.4f})")
for s, x in S.items(): rep(f"seed s{s}", x, BS[s])
if len(S) >= 2: rep(f"BAG {ARM} s{'-'.join(map(str, sorted(S)))}", np.mean(list(S.values()), 0), np.mean([BS[s] for s in S], 0))
