"""Cheap blend-structure variants vs deployed 10c (.35 HP6 + .65 (LP s42-44 + B s42-43 + L s42-44)/3), strict OOF folds 1-4,
fold-stratified group bootstrap (2,000). Members use deployed-like seed counts; lpst (k16/k16b pseudo-label student) s42-45."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy(); fold = T0.loc[ids, "fold"].to_numpy(); grp = T0.loc[ids, "group"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); m = lambda a, s: load(a, s).loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([m(a, s) for s in ss], 0)
lp, b, l, lpl, st, ss = g("lp", (42, 43, 44)), g("cnb", (42, 43)), g("cnl", (42, 43, 44)), g("lpl", (42, 43, 44)), g("lpst", (42, 43, 44, 45)), g("lpss", (42, 43))
rng = np.random.default_rng(0); boots = []
by = [(np.unique(grp[fold == f]), {k: np.flatnonzero((fold == f) & (grp == k)) for k in np.unique(grp[fold == f])}) for f in (1, 2, 3, 4)]
for _ in range(2000): boots.append(np.concatenate([mem[k] for gs, mem in by for k in rng.choice(gs, len(gs))]))
R = .35 * h + .65 * (lp + b + l) / 3
V = {"11c: L->LPL": .35 * h + .65 * (lp + b + lpl) / 3,
     "Lslot=(L+LPL)/2": .35 * h + .65 * (lp + b + (l + lpl) / 2) / 3,
     "4 equal: LP,B,L,LPL": .35 * h + .65 * (lp + b + l + lpl) / 4,
     "LPslot=(LP+ST)/2": .35 * h + .65 * ((lp + st) / 2 + b + l) / 3,
     "LPslot=(LP+ST)/2, LPL": .35 * h + .65 * ((lp + st) / 2 + b + lpl) / 3,
     "5 eq: LP,ST,B,L,LPL": .35 * h + .65 * (lp + st + b + l + lpl) / 5,
     "5 eq + SS": .35 * h + .65 * (lp + st + ss + b + l + lpl) / 6,
     "HP6 .30, 5 eq": .30 * h + .70 * (lp + st + b + l + lpl) / 5}
print(f"ref 10c deployed OOF {wf1(y, R):.4f}")
for k, Q in V.items():
    d = wf1(y, Q) - wf1(y, R); P = np.mean([wf1(y[i], Q[i]) > wf1(y[i], R[i]) for i in boots])
    print(f"{k:24s} {wf1(y, Q):.4f} d {d:+.4f} P {P:.2f} | folds", " ".join(f"{wf1(y[fold == f], Q[fold == f]) - wf1(y[fold == f], R[fold == f]):+.4f}" for f in (1, 2, 3, 4)))
