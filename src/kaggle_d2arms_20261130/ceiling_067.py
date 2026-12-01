"""Astra 6.2 (high, 2026-12-01 #1): oracle ceilings on the production-like blend OOF (.35 HP6 + .65 (T8+B6+L8)/3).
Ceilings: fix only 0<->7 errors; all errors internal to {0,6,7}; every error with true class in {0,6,7}. Plus confusion and
how many true-0 rows have low triplet mass (a triplet specialist cannot move those)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
from sklearn.metrics import f1_score, confusion_matrix
T = [load("base", s) for s in range(42, 50)]; ids = T[0].index; y = T[0].loc[ids, "label"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy()
g = lambda a, ss: np.mean([load(a, s).loc[ids, PC].to_numpy() for s in ss], 0)
p = .35 * h + .65 * (g("base", range(42, 50)) + g("cnb", range(42, 48)) + g("cnl", range(42, 50))) / 3; pr = p.argmax(1)
f = lambda q: f1_score(y, q, average="weighted"); base = f(pr); print("blend", round(base, 4))
print("per-class F1", np.round(f1_score(y, pr, average=None), 3)); print("support", np.bincount(y))
cm = confusion_matrix(y, pr); print(pd.DataFrame(cm))
trip = {0, 6, 7}
for name, m in [("0<->7", ((y == 0) & (pr == 7)) | ((y == 7) & (pr == 0))),
                ("inside {0,6,7}", np.isin(y, list(trip)) & np.isin(pr, list(trip)) & (y != pr)),
                ("true in {0,6,7}", np.isin(y, list(trip)) & (y != pr)),
                ("pred in {0,6,7}", np.isin(pr, list(trip)) & (y != pr))]:
    q = pr.copy(); q[m] = y[m]; print(f"oracle fix {name:16s} n={m.sum():4d} wF1 {f(q):.4f} (+{f(q)-base:.4f})")
tm = p[:, [0, 6, 7]].sum(1); z = (y == 0)
print("true-0 rows", z.sum(), "triplet mass <.5:", (z & (tm < .5)).sum(), "| true-0 errors outside triplet:", (z & (pr != 0) & ~np.isin(pr, [6, 7])).sum())
