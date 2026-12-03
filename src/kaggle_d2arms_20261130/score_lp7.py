"""More LP members via k16/k16b teacher (lpt = plain LP recipe, 12 ep) fold models. 10c ctx: LP slot = lp s42-44 vs mean(lp s42-44 + lpt s42-45).
Also checks lpt ~ lp (standalone). Fold-stratified group bootstrap 2,000."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy(); fold = T0.loc[ids, "fold"].to_numpy(); grp = T0.loc[ids, "group"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); m = lambda a, s: load(a, s).loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([m(a, s) for s in ss], 0)
lp, b, l, lpl = g("lp", (42, 43, 44)), g("cnb", (42, 43)), g("cnl", (42, 43, 44)), g("lpl", (42, 43, 44))
print("standalone lp", [round(wf1(y, m("lp", s)), 4) for s in range(42, 50)], "lpt", [round(wf1(y, m("lpt", s)), 4) for s in range(42, 46)])
rng = np.random.default_rng(0); by = [(np.unique(grp[fold == f]), {k: np.flatnonzero((fold == f) & (grp == k)) for k in np.unique(grp[fold == f])}) for f in (1, 2, 3, 4)]
boots = [np.concatenate([mem[k] for gs, mem in by for k in rng.choice(gs, len(gs))]) for _ in range(2000)]
R = .35 * h + .65 * (lp + b + l) / 3
lp7t = np.mean([m("lp", s) for s in (42, 43, 44)] + [m("lpt", s) for s in (42, 43, 44, 45)], 0)
lp7 = g("lp", range(42, 49))
for k, Q in {"LP3+lpt4 (L)": .35 * h + .65 * (lp7t + b + l) / 3, "LP7 plain (L)": .35 * h + .65 * (lp7 + b + l) / 3,
             "LP3+lpt4 (LPL)": .35 * h + .65 * (lp7t + b + lpl) / 3, "LP3+lpt4 4eq": .35 * h + .65 * (lp7t + b + l + lpl) / 4}.items():
    d = wf1(y, Q) - wf1(y, R); P = np.mean([wf1(y[i], Q[i]) > wf1(y[i], R[i]) for i in boots])
    print(f"{k:16s} {wf1(y, Q):.4f} d {d:+.4f} P {P:.2f} | folds", " ".join(f"{wf1(y[fold == f], Q[fold == f]) - wf1(y[fold == f], R[fold == f]):+.4f}" for f in (1, 2, 3, 4)))
