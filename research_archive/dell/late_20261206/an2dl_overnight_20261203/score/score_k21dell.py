"""Priority 2 local-fallback scorer (2026-12-04 11:30 CET, written before any ctl/llrd Dell fold result was read).
Mirrors the predeclared score_k21.py formulas on Dell XPU bf16 seed 42 (k21dell): the HP6 slot of deployed 10c
(.35 HP6 + .65 (LP s42-44 + B s42-43 + L s42-44)/3) is (a) replaced by X or (b) set to (HP6 + X)/2.
  M  llrd vs ctl (same backend, matched)  -> isolates full fine-tuning + LLRD   (primary for the mechanism)
  D  llrd vs deployed HP6                  -> what a deployment swap would change
  C  ctl  vs deployed HP6                  -> backend/precision effect alone
Pilot only (1 seed; the 3-seed gate cannot be reached here). Folds = those complete for both arms."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from common import *

K = Path(os.environ.get("OVN_K21", Path.home() / "an2dl_overnight_20261203/k21dell")) / "out"
r = Ref()


def arm(a, s=42):
    fs = sorted((K / f"{a}_s{s}").glob("fold[1-4].csv"))
    if not fs: return None, set()
    t = pd.concat([pd.read_csv(p) for p in fs]).set_index("id"); return t, set(t.fold)


c, fc = arm("ctl"); x, fx = arm("llrd")
print("deployed reference %.7f | HP6 standalone %.4f" % (wf1(r.y, r.R), wf1(r.y, r.h)))
for nm, (cand, fs) in {"ctl": (c, fc), "llrd": (x, fx)}.items():
    if cand is not None:
        sel = np.isin(r.fold, sorted(fs)); print(f"  {nm} folds {sorted(fs)} standalone {wf1(r.y[sel], cand.loc[r.ids[sel], PC].to_numpy()):.4f} vs HP6 {wf1(r.y[sel], r.h[sel]):.4f}")


def full(t): return np.vstack([t.loc[i, PC].to_numpy() if i in t.index else r.h[k] for k, i in enumerate(r.ids)])


def rep(name, X, Bh, folds):
    sel = np.isin(r.fold, sorted(folds)); y = r.y[sel]
    rest = .65 * (np.mean([r.lps[s] for s in (42, 43, 44)], 0) + r.b + r.l)[sel] / 3
    sub = Ref.__new__(Ref); sub.y = y; sub.fold = r.fold[sel]; sub.grp = r.grp[sel]; rng = np.random.default_rng(0)
    by = [(np.unique(sub.grp[sub.fold == f]), {k: np.flatnonzero((sub.fold == f) & (sub.grp == k)) for k in np.unique(sub.grp[sub.fold == f])}) for f in sorted(folds)]
    sub.boots = [np.concatenate([mem[k] for gs, mem in by for k in rng.choice(gs, len(gs))]) for _ in range(2000)]
    for v, fn in (("(a) replace", lambda z: z), ("(b) (HP6+X)/2", lambda z: (r.h[sel] + z) / 2)):
        Q, R = .35 * fn(X[sel]) + rest, .35 * fn(Bh[sel]) + rest
        o = Ref.compare(sub, Q, R); o["folds"] = [wf1(y[sub.fold == f], Q[sub.fold == f]) - wf1(y[sub.fold == f], R[sub.fold == f]) for f in sorted(folds)]
        print(f"\n[{name} {v}] seeds evaluated: 1 (s42) | folds {sorted(folds)} | n {sel.sum()}\n  blend", fmt(o))


if c is not None and x is not None and fc & fx: rep("M llrd vs ctl (Dell matched)", full(x), full(c), fc & fx)
if x is not None: rep("D llrd vs deployed HP6", full(x), r.h, fx)
if c is not None: rep("C ctl vs deployed HP6", full(c), r.h, fc)
