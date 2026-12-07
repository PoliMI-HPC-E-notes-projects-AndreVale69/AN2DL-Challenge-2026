"""k16: pseudo-label student (lpst) vs update-matched control (lpsc) vs teacher (lpt) vs production lp, seeds 42-43.
Standalone and as the LP member of .35 HP6 + .65 (LP+B+X)/3 with X = L (10c context) and X = LPL."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
from sklearn.metrics import f1_score
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy(); fold = T0.loc[ids, "fold"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); m = lambda a, s: load(a, s).loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([m(a, s) for s in ss], 0)
b, l, lpl = g("cnb", range(42, 48)), g("cnl", range(42, 50)), g("lpl", range(42, 46)); S = (42, 43)
rng = np.random.default_rng(0); bi = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
print("standalone", {a: [round(wf1(y, m(a, s)), 4) for s in S] for a in ("lp", "lpt", "lpsc", "lpst")})
for a in ("lp", "lpt", "lpsc", "lpst"): print(" class F1", a, np.round(f1_score(y, g(a, S).argmax(1), average=None), 3))
for ctx, third in (("10c ctx LP+B+L", l), ("LP+B+LPL", lpl)):
    B = lambda x: .35 * h + .65 * (x + b + third) / 3
    for a, r in (("lpst", "lpsc"), ("lpst", "lp"), ("lpsc", "lp"), ("lpt", "lp")):
        ps = [wf1(y, B(m(a, s))) - wf1(y, B(m(r, s))) for s in S]; Q, R = B(g(a, S)), B(g(r, S)); d = wf1(y, Q) - wf1(y, R)
        P = np.mean([wf1(y[i], Q[i]) > wf1(y[i], R[i]) for i in bi])
        print(f"{ctx:15s} {a} vs {r}: per-seed {' '.join(f'{x:+.4f}' for x in ps)} | bag2 {wf1(y, R):.4f}->{wf1(y, Q):.4f} d {d:+.4f} P {P:.2f} | folds",
              " ".join(f"{wf1(y[fold == f], Q[fold == f]) - wf1(y[fold == f], R[fold == f]):+.4f}" for f in (1, 2, 3, 4)))
