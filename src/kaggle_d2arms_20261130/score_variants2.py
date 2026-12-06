"""Control for score_variants: is (LP s42-44 + ST s42-45)/2 better than simply more LP seeds (s42-48 / s42-49)? LPL context; also more-LPL-seeds check."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy(); fold = T0.loc[ids, "fold"].to_numpy(); grp = T0.loc[ids, "group"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); m = lambda a, s: load(a, s).loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([m(a, s) for s in ss], 0)
b, lpl3, lpl4 = g("cnb", (42, 43)), g("lpl", (42, 43, 44)), g("lpl", (42, 43, 44, 45))
rng = np.random.default_rng(0); boots = []
by = [(np.unique(grp[fold == f]), {k: np.flatnonzero((fold == f) & (grp == k)) for k in np.unique(grp[fold == f])}) for f in (1, 2, 3, 4)]
for _ in range(2000): boots.append(np.concatenate([mem[k] for gs, mem in by for k in rng.choice(gs, len(gs))]))
B = lambda x, t=lpl3: .35 * h + .65 * (x + b + t) / 3
V = {"LP3": B(g("lp", (42, 43, 44))), "LP7 (42-48)": B(g("lp", range(42, 49))), "LP8 (42-49)": B(g("lp", range(42, 50))),
     "(LP3+ST4)/2": B((g("lp", (42, 43, 44)) + g("lpst", (42, 43, 44, 45))) / 2), "ST4": B(g("lpst", (42, 43, 44, 45))),
     "(LP4+ST4)/2 seed-paired": B((g("lp", (42, 43, 44, 45)) + g("lpst", (42, 43, 44, 45))) / 2), "(LP8+ST4)/2": B((g("lp", range(42, 50)) + g("lpst", (42, 43, 44, 45))) / 2),
     "(LP3+lpt4)/2 [teacher=plain LP rerun]": B((g("lp", (42, 43, 44)) + g("lpt", (42, 43, 44, 45))) / 2)}
R = V["LP7 (42-48)"]
for k, Q in V.items():
    d = wf1(y, Q) - wf1(y, R); P = np.mean([wf1(y[i], Q[i]) > wf1(y[i], R[i]) for i in boots])
    print(f"{k:38s} {wf1(y, Q):.4f} vs LP7 d {d:+.4f} P {P:.2f} | folds", " ".join(f"{wf1(y[fold == f], Q[fold == f]) - wf1(y[fold == f], R[fold == f]):+.4f}" for f in (1, 2, 3, 4)))
