"""k19: DINOv2 ViT-L/14 HP6-style member (vl6) vs deployed 10c. Strict OOF folds 1-4, deployed bags (LP s42-44, B s42-43, L s42-44),
fold-stratified group bootstrap (2,000). Predeclared candidates: (a) vl6 replaces HP6 in the .35 slot; (b) .35 slot = (HP6 + vl6)/2;
(c) = (b) with LPL replacing L. Gate per candidate: bag d >= .003, all per-seed d > 0 (paired with the same 10c reference), P >= .9, >= 3 seeds."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
from sklearn.metrics import f1_score
S = tuple(int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "42,43,44").split(","))
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy(); fold = T0.loc[ids, "fold"].to_numpy(); grp = T0.loc[ids, "group"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); m = lambda a, s: load(a, s).loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([m(a, s) for s in ss], 0)
lp, b, l, lpl = g("lp", (42, 43, 44)), g("cnb", (42, 43)), g("cnl", (42, 43, 44)), g("lpl", (42, 43, 44))
rng = np.random.default_rng(0); boots = []
by = [(np.unique(grp[fold == f]), {k: np.flatnonzero((fold == f) & (grp == k)) for k in np.unique(grp[fold == f])}) for f in (1, 2, 3, 4)]
for _ in range(2000): boots.append(np.concatenate([mem[k] for gs, mem in by for k in rng.choice(gs, len(gs))]))
R = .35 * h + .65 * (lp + b + l) / 3
print("standalone HP6", round(wf1(y, h), 4), "vl6", [round(wf1(y, m("vl6", s)), 4) for s in S], "vl6 bag", round(wf1(y, g("vl6", S)), 4))
print("class F1 HP6", np.round(f1_score(y, h.argmax(1), average=None), 3)); print("class F1 vl6", np.round(f1_score(y, g("vl6", S).argmax(1), average=None), 3))
C = {"(a) vl6 replaces HP6": lambda v: .35 * v + .65 * (lp + b + l) / 3,
     "(b) .35*(HP6+vl6)/2": lambda v: .35 * (h + v) / 2 + .65 * (lp + b + l) / 3,
     "(c) (b) + LPL for L": lambda v: .35 * (h + v) / 2 + .65 * (lp + b + lpl) / 3}
print(f"ref 10c deployed OOF {wf1(y, R):.4f}")
for k, fn in C.items():
    ps = [wf1(y, fn(m("vl6", s))) - wf1(y, R) for s in S]; Q = fn(g("vl6", S)); d = wf1(y, Q) - wf1(y, R)
    P = np.mean([wf1(y[i], Q[i]) > wf1(y[i], R[i]) for i in boots]); gate = d >= .003 and min(ps) > 0 and P >= .9 and len(S) >= 3
    print(f"{k:22s} per-seed {' '.join(f'{x:+.4f}' for x in ps)} | bag {wf1(y, Q):.4f} d {d:+.4f} P {P:.2f} | folds",
          " ".join(f"{wf1(y[fold == f], Q[fold == f]) - wf1(y[fold == f], R[fold == f]):+.4f}" for f in (1, 2, 3, 4)), "| GATE", "PASS" if gate else "fail")
