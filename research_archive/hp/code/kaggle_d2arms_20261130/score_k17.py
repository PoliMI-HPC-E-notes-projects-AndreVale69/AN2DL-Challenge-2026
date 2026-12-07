"""k17: group-DRO (lpd) log-polar Tiny vs paired lp seeds 42-44, as the LP member of
(a) incumbent .35 HP6 + .65 (LP+B+L)/3 and (b) new .35 HP6 + .65 (LP+B+LPL)/3. Per-seed paired deltas, 3-seed bag delta, P, 0/7 & 6/7 moves."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy(); fold = T0.loc[ids, "fold"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); m = lambda a, s: load(a, s).loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([m(a, s) for s in ss], 0)
b, l, lpl = g("cnb", range(42, 48)), g("cnl", range(42, 50)), g("lpl", range(42, 46)); S = (42, 43, 44)
rng = np.random.default_rng(0); bi = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
print("standalone", {a: [round(wf1(y, m(a, s)), 4) for s in S] for a in ("lp", "lpd")})
for ctx, third in (("incumbent LP+B+L", l), ("new LP+B+LPL", lpl)):
    B = lambda x: .35 * h + .65 * (x + b + third) / 3
    for a in ("lpd",):
        ps = [wf1(y, B(m(a, s))) - wf1(y, B(m("lp", s))) for s in S]; Q, R = B(g(a, S)), B(g("lp", S)); d = wf1(y, Q) - wf1(y, R)
        P = np.mean([wf1(y[i], Q[i]) > wf1(y[i], R[i]) for i in bi]); q, r = Q.argmax(1), R.argmax(1)
        mv = lambda t, p: f"{t}->{p} {((r == p) & (y == t) & (q == t)).sum()}fix/{((q == p) & (y == t) & (r == t)).sum()}new"
        print(f"{ctx:18s} {a}: per-seed {' '.join(f'{x:+.4f}' for x in ps)} | bag3 {wf1(y, R):.4f}->{wf1(y, Q):.4f} d {d:+.4f} P {P:.2f} | folds",
              " ".join(f"{wf1(y[fold == f], Q[fold == f]) - wf1(y[fold == f], R[fold == f]):+.4f}" for f in (1, 2, 3, 4)), "|", mv(7, 0), mv(0, 7), mv(6, 7), mv(7, 6))
from sklearn.metrics import f1_score
for ctx, third in (("new LP+B+LPL", lpl),):
    B = lambda x: .35 * h + .65 * (x + b + third) / 3
    for a in ("lp", "lpd"):
        print(ctx, a, "per-class F1", np.round(f1_score(y, B(g(a, S)).argmax(1), average=None), 3))
import json
print({s: [json.load(open(f"kaggle_out/out/lpd_s{s}/fold{f}.json")).get("n_adverse") for f in (1,2,3,4)] for s in S})
