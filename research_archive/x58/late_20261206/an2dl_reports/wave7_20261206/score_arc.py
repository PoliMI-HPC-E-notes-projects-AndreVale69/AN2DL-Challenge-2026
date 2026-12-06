"""[score_arc: identical to score_dms.py except the treated arm is $ARM (H3 arc, PREREG_WAVE7.md)]
DMS scorer (X58, 2026-12-05 ~21:50 CET, written before any dms/dmc fold result was read).
Deployed 13b: .35*(HP6 + TPU ctl s42-44 bag)/2 + .65*(mean(LP s42,s43,s44) + B + L)/3 ; replay must give .85195875.
Per seed s (dms_s / dmc_s from res/<machine> dirs): only LP slot s is swapped.
  MATCHED : LP_s = dms_s vs LP_s = dmc_s (same machine, init, batches, views)      <- primary
  DEPLOYED: LP_s = dms_s vs deployed 13b
BAG (all complete seeds swapped together) for MATCHED and DEPLOYED.
Also: standalone wF1, per-fold deltas, fixed/broken, 0<->7, 6<->7, errors in {0,6,7} vs elsewhere, recovery of the 186
all-five-wrong images, macro F1.
Seed-42 advance rule: MATCHED d > 0 and > 0 on >= 3/4 folds. Seeds 43/44 run speculatively in parallel and count ONLY if
seed 42 passes. Promotion: bag d >= +.003, all 3 per-seed matched deltas > 0, bootstrap P >= .90, and the bag must also beat
deployed 13b.  Usage: score_dms.py [SEEDS]
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
RUNS = Path.home() / "AN2DL-X58/outputs/runs/x58/overnight_20261203"; PORT = Path.home() / "an2dl_reports/architecture_screen_20261205/inputs"
os.environ["OVN_KO"] = str(PORT / "members"); sys.path.insert(0, str(RUNS))
from common import Ref, load_dir, PC, wf1
RES = Path.home() / "an2dl_dms/res"
seeds = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "42,43,44").split(",")]
r = Ref(); y = r.y
def tab(arm, s):
    fs = sorted(RES.glob(f"*/{arm}_s{s}/fold[1-4].csv"))
    return pd.concat([pd.read_csv(p) for p in fs]).set_index("id") if fs else None
TPU = np.mean([load_dir(PORT / f"out/ctl_s{s}").loc[r.ids, PC].to_numpy() for s in (42, 43, 44)], 0)
def blend(lps): return .35 * (r.h + TPU) / 2 + .65 * (np.mean([lps[s] for s in (42, 43, 44)], 0) + r.b + r.l) / 3
B13 = blend(r.lps); assert np.isclose(wf1(y, B13), .8519587465)
fam = np.stack([r.h, TPU, np.mean(list(r.lps.values()), 0), r.b, r.l]).argmax(2); allw = (fam != y).all(0) & (B13.argmax(1) != y)
A = {s: tab(os.environ.get("ARM", "dms"), s) for s in seeds}; C = {s: tab("dmc", s) for s in seeds}
arr = lambda t: np.nan_to_num(t.reindex(r.ids)[PC].to_numpy())

def run(ss, folds):
    sel = np.isin(r.fold, folds); ys = y[sel]
    sub = Ref.__new__(Ref); sub.y = ys; sub.fold = r.fold[sel]; sub.grp = r.grp[sel]; rng = np.random.default_rng(0)
    by = [(np.unique(sub.grp[sub.fold == f]), {k: np.flatnonzero((sub.fold == f) & (sub.grp == k)) for k in np.unique(sub.grp[sub.fold == f])}) for f in folds]
    sub.boots = [np.concatenate([mem[k] for gs, mem in by for k in rng.choice(gs, len(gs))]) for _ in range(2000)]
    spiral = np.isin(ys, [0, 6, 7]); aw = allw[sel]
    def conf(P, a, b): p = P.argmax(1); return int(((ys == a) & (p == b)).sum() + ((ys == b) & (p == a)).sum())
    def line(name, Q, R):
        Q, R = Q[sel], R[sel]; o = Ref.compare(sub, Q, R); eq, er = Q.argmax(1) != ys, R.argmax(1) != ys
        mf = lambda P: f1_score(ys, P.argmax(1), average="macro")
        print(f"[{name}] {o['ref']:.5f} -> {o['cand']:.5f}  d {o['d']:+.5f}  P {o['P']:.3f}  folds " + " ".join(f"{x:+.4f}" for x in o["folds"])
              + f"  fixed {o['fixed']} broken {o['broken']}  0<->7 {conf(R,0,7)}->{conf(Q,0,7)}  6<->7 {conf(R,6,7)}->{conf(Q,6,7)}"
              + f"  err 0/6/7 {er[spiral].sum()}->{eq[spiral].sum()} else {er[~spiral].sum()}->{eq[~spiral].sum()}  all-five-wrong right {(~er & aw).sum()}->{(~eq & aw).sum()}  macroF1 {mf(R):.4f}->{mf(Q):.4f}")
        return o
    print(f"\n=== seeds {ss} | folds {folds} | n {sel.sum()}")
    for s in ss:
        a, c = arr(A[s])[sel], arr(C[s])[sel]
        print(f"  seed {s} standalone: dms {wf1(ys, a):.5f}  dmc {wf1(ys, c):.5f} (d {wf1(ys, a) - wf1(ys, c):+.5f})  deployed k11 {wf1(ys, r.lps[s][sel]):.5f}")
        o = line(f"s{s} MATCHED ", blend({**r.lps, s: arr(A[s])}), blend({**r.lps, s: arr(C[s])}))
        line(f"s{s} DEPLOYED", blend({**r.lps, s: arr(A[s])}), B13)
        pos = sum(x > 0 for x in o["folds"])
        if s == 42: print(f"  SEED-42 ADVANCE RULE: " + ("INCOMPLETE" if len(folds) < 4 else "PASS" if o["d"] > 0 and pos >= 3 else "FAIL") + f" ({pos}/{len(folds)} folds positive)")
    if len(ss) > 1:
        line("BAG MATCHED ", blend({**r.lps, **{s: arr(A[s]) for s in ss}}), blend({**r.lps, **{s: arr(C[s]) for s in ss}}))
        line("BAG DEPLOYED", blend({**r.lps, **{s: arr(A[s]) for s in ss}}), B13)

for s in seeds:
    if A[s] is None or C[s] is None: print(f"seed {s}: no complete pair yet"); continue
    folds = sorted(set(A[s].fold) & set(C[s].fold))
    if folds: run([s], folds)
full = [s for s in seeds if A[s] is not None and C[s] is not None and set(A[s].fold) == set(C[s].fold) == {1, 2, 3, 4}]
if len(full) > 1: run(full, [1, 2, 3, 4])
