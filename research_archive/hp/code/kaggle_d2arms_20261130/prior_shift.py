"""Doubt 1: label/prior shift between dev and test. Saerens EM + BBSE on deployed-blend probabilities; OOF harmlessness check."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy(); fold = T0.loc[ids, "fold"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); m = lambda a, s: load(a, s).loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([m(a, s) for s in ss], 0)
oof = .35 * h + .65 * (g("lp", (42, 43, 44)) + g("cnb", (42, 43)) + g("cnl", (42, 43, 44))) / 3
pi = np.bincount(y, minlength=10) / len(y)
def em(P, pi, it=200):
    q = pi.copy()
    for _ in range(it):
        A = P * (q / pi); A /= A.sum(1, keepdims=True); q = A.mean(0)
    return q, A
C = np.zeros((10, 10))
for t, p in zip(y, oof.argmax(1)): C[p, t] += 1
C /= len(y)  # joint p(pred, true) on dev
np.set_printoptions(precision=3, suppress=True)
print("dev prior      ", pi)
for name in ("p10c_test.csv", "p11_test.csv"):
    P = pd.read_csv(name).set_index("id")[[f"p{i}" for i in range(10)]].to_numpy()
    q, A = em(P, pi); qhat = np.bincount(P.argmax(1), minlength=10) / len(P)
    w = np.linalg.lstsq(C, qhat, rcond=None)[0]; bb = np.clip(w * pi, 0, None); bb /= bb.sum()
    print(name, "\n  argmax share ", qhat, "\n  mean prob    ", P.mean(0), "\n  EM prior     ", q, "\n  BBSE prior   ", bb,
          "\n  EM labels changed", int((A.argmax(1) != P.argmax(1)).sum()), "of", len(P))
# OOF harmlessness: EM per fold (no true shift between folds) - should be ~0
Q = oof.copy()
for f in (1, 2, 3, 4):
    s = fold == f; Q[s] = em(oof[s], pi)[1]
print("OOF EM-per-fold wF1", round(wf1(y, oof), 4), "->", round(wf1(y, Q), 4), "changed", int((Q.argmax(1) != oof.argmax(1)).sum()))
