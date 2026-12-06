"""Priority 1 scorer, written 2026-12-04 06:25 CET before any lpr/lpx validation result was seen.
Candidate lpr (adaptive-radius log-polar Tiny, seed 42) replaces LP seed 42 in the deployed 10c blend; HP6 s42, LP s43-44, CNB s42-43,
CNL s42-44 held fixed. Comparisons on the folds where the needed arms are complete (evaluated folds and seed count printed):
  A  lpr(Dell) vs deployed LP s42 (k11, Kaggle T4 fp16)              -> includes the backend change
  B  lpr(Dell) vs lpx(Dell matched k11 control, same bf16 XPU)       -> isolates the transform  (primary when available)
  C  lpx(Dell) vs deployed LP s42                                   -> backend/precision effect alone
Reported: pooled wF1 in blend and standalone, per-fold d, class 0/6/7 P/R, fixed/broken, 6<->7 (tight<->loose) and 0<->7 (disturbed<->loose)
error counts, compact class-6 slice (r50 <= 25th pct of the fold's TRAINING class-6 r50) and large class-6 slice (>= 75th pct),
paired fold-stratified safety-group bootstrap (2000 draws) P(d > 0). Promotion gate (3 seeds) not reachable from one seed: pilot only."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from common import *

LPR = Path(os.environ.get("OVN_LPR", O / "lpr")) / "out"
r = Ref(); r50 = pd.read_csv(LPR.parent / "r50_strict.csv").set_index("id").r50.loc[r.ids].to_numpy()


def arm(name, seed=42):
    d = LPR / f"{name}_s{seed}"; fs = sorted(d.glob("fold[1-4].csv")) if d.exists() else []
    if not fs: return None, set()
    t = pd.concat([pd.read_csv(p) for p in fs]).set_index("id"); return t, set(t.fold)


def slices(sel):
    y = r.y; m = {}
    lo = np.zeros(len(y), bool); hi = np.zeros(len(y), bool)
    for f in (1, 2, 3, 4):
        trv = r50[(r.fold != f) & (y == 6)]; q1, q3 = np.quantile(trv, [.25, .75])
        lo |= (r.fold == f) & (y == 6) & (r50 <= q1); hi |= (r.fold == f) & (y == 6) & (r50 >= q3)
    return {"compact6": lo[sel], "large6": hi[sel]}


def pairerr(y, p, a, b): return int((((y == a) & (p == b)) | ((y == b) & (p == a))).sum())


def report(name, cand, base, folds):
    sel = np.isin(r.fold, sorted(folds)); ids = r.ids[sel]
    C = cand.loc[ids, PC].to_numpy(); Bs = base[sel]
    lps_c = {42: C, 43: r.lps[43][sel], 44: r.lps[44][sel]}; lps_b = {42: Bs, 43: r.lps[43][sel], 44: r.lps[44][sel]}
    h, b, l = r.h[sel], r.b[sel], r.l[sel]
    blend = lambda lps: .35 * h + .65 * (np.mean([lps[s] for s in (42, 43, 44)], 0) + b + l) / 3
    Q, R = blend(lps_c), blend(lps_b); y = r.y[sel]
    sub = Ref.__new__(Ref); sub.y = y; sub.fold = r.fold[sel]; sub.grp = r.grp[sel]
    rng = np.random.default_rng(0); fl = sorted(folds)
    by = [(np.unique(sub.grp[sub.fold == f]), {k: np.flatnonzero((sub.fold == f) & (sub.grp == k)) for k in np.unique(sub.grp[sub.fold == f])}) for f in fl]
    sub.boots = [np.concatenate([mem[k] for gs, mem in by for k in rng.choice(gs, len(gs))]) for _ in range(2000)]
    o = Ref.compare(sub, Q, R, slices(sel)); o["folds"] = [wf1(y[sub.fold == f], Q[sub.fold == f]) - wf1(y[sub.fold == f], R[sub.fold == f]) for f in fl]
    pq, pr = Q.argmax(1), R.argmax(1)
    print(f"\n[{name}] seeds evaluated: 1 (s42) | folds {fl} | n {sel.sum()}")
    print(f"  standalone wF1 {wf1(y, Bs):.4f} -> {wf1(y, C):.4f}")
    print("  blend", fmt(o))
    print(f"  tight<->loose (6<->7) errors {pairerr(y, pr, 6, 7)} -> {pairerr(y, pq, 6, 7)} | disturbed<->loose (0<->7) {pairerr(y, pr, 0, 7)} -> {pairerr(y, pq, 0, 7)}")
    ps, cs = Bs.argmax(1), C.argmax(1)
    for nm, m in slices(sel).items():
        print(f"  standalone {nm}: n {m.sum()} errors {(ps[m] != y[m]).sum()} -> {(cs[m] != y[m]).sum()} | blend errors {(pr[m] != y[m]).sum()} -> {(pq[m] != y[m]).sum()}")
    return o


lpr, fr = arm("lpr"); lpx, fx = arm("lpx")
base_k11 = r.lps[42]
print("deployed reference (all folds) %.7f" % wf1(r.y, r.R))
if lpr is not None: report("A lpr vs deployed LP s42 (k11 T4)", lpr, base_k11, fr)
if lpr is not None and lpx is not None and fr & fx:
    report("B lpr vs lpx (Dell matched control)", lpr, np.vstack([lpx.loc[i, PC].to_numpy() if i in lpx.index else np.full(10, np.nan) for i in r.ids]), fr & fx)
if lpx is not None: report("C lpx (Dell) vs deployed LP s42 (k11 T4)", lpx, base_k11, fx)
