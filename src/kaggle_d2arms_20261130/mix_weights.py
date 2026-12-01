"""Family-weight check for the D2 member (Astra 6.2 suggestion 1, 2026-12-01): T:B:L = 1:1:1 vs 1:1:2 (predeclared),
plus 0:1:1 / 1:0:1 / 0:0:1 for context. Bags: Tiny base s42-49, cnb s42-47, cnl s42-49. HP6 at 0.35 and nested LOFO weight.
Per-fold wF1 and a paired bootstrap of 1:1:2 vs 1:1:1. OOF folds 1-4 only."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
from nested_weight import nested

T = {s: load("base", s) for s in range(42, 50)}; B = {s: load("cnb", s) for s in range(42, 48)}; L = {s: load("cnl", s) for s in range(42, 50)}
ids = T[42].index; y = T[42].loc[ids, "label"].to_numpy(); fo = T[42].loc[ids, "fold"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy()
bag = lambda D: np.mean([d.loc[ids, PC].to_numpy() for d in D.values()], 0)
t, b, l = bag(T), bag(B), bag(L)
P = {}
for r in [(1, 1, 1), (1, 1, 2), (0, 1, 1), (1, 0, 1), (0, 0, 1), (1, 1, 0)]:
    a = (r[0] * t + r[1] * b + r[2] * l) / sum(r); p = .35 * h + .65 * a; P[r] = p
    n, ws = nested(h, a, y, fo)
    print(r, f"@.35 {wf1(y, p):.4f}", "folds", [round(wf1(y[fo == k], p[fo == k]), 4) for k in (1, 2, 3, 4)], f"nested {n:.4f} w={ws}")
rng = np.random.default_rng(0); A, C = P[(1, 1, 2)], P[(1, 1, 1)]; d = []
for _ in range(1000):
    i = rng.integers(0, len(y), len(y)); d.append(wf1(y[i], A[i]) - wf1(y[i], C[i]))
print("1:1:2 vs 1:1:1 boot mean", f"{np.mean(d):+.4f}", "P>0", f"{np.mean(np.array(d) > 0):.2f}")
