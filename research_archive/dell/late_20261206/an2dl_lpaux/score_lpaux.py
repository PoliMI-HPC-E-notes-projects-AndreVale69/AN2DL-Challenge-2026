"""lpaux scorer (2026-12-05 20:14 CET, written before any lpa/lpc fold result was read).
Deployed 13b: .35*(HP6 + TPU ctl s42-44 bag)/2 + .65*(mean(LP s42,s43,s44) + B + L)/3.
For each evaluated seed s, ONLY LP slot s is swapped (other LP slots stay the deployed k11 OOF):
  (1) MATCHED : LP_s = lpa_s  vs  LP_s = lpc_s (Dell matched control, same init/batches/views)   <- primary
  (2) DEPLOYED: LP_s = lpa_s  vs  deployed 13b (k11 lp_s)
Multi-seed (all given seeds swapped together) reported as the bag line.
Reports standalone wF1, blend delta, fold-stratified group-bootstrap P, per-fold deltas, fixed/broken, 0<->7 and 6<->7 and
total errors inside {0,6,7} vs elsewhere.
Seed-42 advance rule: MATCHED delta > 0 overall and > 0 on >= 3 of 4 folds.
Promotion: team rule (3 seeds; delta >= +.003, all per-seed paired deltas > 0, P >= .90)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.home() / "an2dl_overnight_20261203/score"))
from common import Ref, PC, wf1

seeds = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "42").split(",")]
r = Ref(); y = r.y
def tab(d):
    fs = sorted(Path(d).glob("fold[1-4].csv")); return pd.concat([pd.read_csv(p) for p in fs]).set_index("id") if fs else None
A = {s: tab(Path.home() / f"an2dl_lpaux/out/lpa_s{s}") for s in seeds}
C = {s: tab(Path.home() / f"an2dl_lpaux/out/lpc_s{s}") for s in seeds}
done = set.intersection(*[set(A[s].fold) & set(C[s].fold) for s in seeds]); folds = sorted(done)
TPU = np.mean([tab(Path.home() / f"an2dl_siglip/ref/ctl_tpu/ctl_s{s}").loc[r.ids, PC].to_numpy() for s in (42, 43, 44)], 0)
def blend(lps): return .35 * (r.h + TPU) / 2 + .65 * (np.mean([lps[s] for s in (42, 43, 44)], 0) + r.b + r.l) / 3
B13 = blend(r.lps); assert np.isclose(wf1(y, B13), .8519587465)
sel = np.isin(r.fold, folds); ys = y[sel]
arr = lambda t: np.nan_to_num(t.reindex(r.ids)[PC].to_numpy())
for s in seeds:
    for t in (A[s], C[s]):
        m = t.loc[r.ids[sel], ["label", "fold", "group"]]; assert (m.to_numpy() == r.meta[sel].to_numpy()).all()
sub = Ref.__new__(Ref); sub.y = ys; sub.fold = r.fold[sel]; sub.grp = r.grp[sel]; rng = np.random.default_rng(0)
by = [(np.unique(sub.grp[sub.fold == f]), {k: np.flatnonzero((sub.fold == f) & (sub.grp == k)) for k in np.unique(sub.grp[sub.fold == f])}) for f in folds]
sub.boots = [np.concatenate([mem[k] for gs, mem in by for k in rng.choice(gs, len(gs))]) for _ in range(2000)]
spiral = np.isin(ys, [0, 6, 7])
def conf(P, a, b): p = P.argmax(1); return int(((ys == a) & (p == b)).sum() + ((ys == b) & (p == a)).sum())
def line(name, Q, R):
    Q, R = Q[sel], R[sel]; o = Ref.compare(sub, Q, R); eq, er = Q.argmax(1) != ys, R.argmax(1) != ys
    print(f"[{name}] {o['ref']:.5f} -> {o['cand']:.5f}  d {o['d']:+.5f}  P {o['P']:.3f}  folds " + " ".join(f"{x:+.4f}" for x in o["folds"])
          + f"  fixed {o['fixed']} broken {o['broken']}  0<->7 {conf(R,0,7)}->{conf(Q,0,7)}  6<->7 {conf(R,6,7)}->{conf(Q,6,7)}"
          + f"  errors in 0/6/7 {er[spiral].sum()}->{eq[spiral].sum()}, elsewhere {er[~spiral].sum()}->{eq[~spiral].sum()}")
    return o
print(f"lpaux seeds {seeds} | folds {folds} | n {sel.sum()}")
for s in seeds:
    a, c = arr(A[s])[sel], arr(C[s])[sel]; k = r.lps[s][sel]
    print(f"  seed {s} standalone: lpa {wf1(ys, a):.5f}  lpc {wf1(ys, c):.5f} (d {wf1(ys, a) - wf1(ys, c):+.5f})  deployed k11 {wf1(ys, k):.5f}")
    o = line(f"seed {s} MATCHED  LP slot lpa vs lpc", blend({**r.lps, s: arr(A[s])}), blend({**r.lps, s: arr(C[s])}))
    line(f"seed {s} DEPLOYED LP slot lpa vs 13b", blend({**r.lps, s: arr(A[s])}), B13)
    pos = sum(x > 0 for x in o["folds"])
    print(f"  seed {s} advance rule (matched d>0, >=3/4 folds): " + ("INCOMPLETE" if len(folds) < 4 else "PASS" if o["d"] > 0 and pos >= 3 else "FAIL") + f" ({pos}/{len(folds)})")
if len(seeds) > 1:
    line("BAG MATCHED", blend({**r.lps, **{s: arr(A[s]) for s in seeds}}), blend({**r.lps, **{s: arr(C[s]) for s in seeds}}))
    line("BAG DEPLOYED", blend({**r.lps, **{s: arr(A[s]) for s in seeds}}), B13)
