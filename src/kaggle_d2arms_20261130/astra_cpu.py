"""Astra 6.2 (high, 2026-12-01) CPU checks on cached OOF, folds 1-4.
#1 deployed-count replay: T bag of 5, B 2 seeds, L 2 seeds (thirds), then +2 B vs +2 L (matched random draws).
#5 arithmetic vs log pooling of HP6 and D2 at w=.35 on the deployed-count blend."""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
T = {s: load("base", s) for s in range(42, 50)}; B = {s: load("cnb", s) for s in range(42, 48)}; L = {s: load("cnl", s) for s in range(42, 50)}
ids = T[42].index; y = T[42].loc[ids, "label"].to_numpy(); fo = T[42].loc[ids, "fold"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy()
g = lambda D, ss: np.mean([D[s].loc[ids, PC].to_numpy() for s in ss], 0)
rng = np.random.default_rng(0); res = {"base": [], "+2B": [], "+2L": [], "+2B_log": [], "log": []}
def blend(t, b, l, log=False):
    d = (t + b + l) / 3
    if log: return .35 * np.log(np.clip(h, 1e-8, 1)) + .65 * np.log(np.clip(d, 1e-8, 1))
    return .35 * h + .65 * d
for _ in range(200):
    ts = rng.choice(list(T), 5, replace=False); bs = rng.permutation(list(B)); ls = rng.permutation(list(L))
    t = g(T, ts); b2 = g(B, bs[:2]); l2 = g(L, ls[:2]); b4 = g(B, bs[:4]); l4 = g(L, ls[:4])
    s0 = wf1(y, blend(t, b2, l2)); res["base"].append(s0)
    res["+2B"].append(wf1(y, blend(t, b4, l2)) - s0); res["+2L"].append(wf1(y, blend(t, b2, l4)) - s0)
    res["log"].append(wf1(y, blend(t, b2, l2, True)) - s0)
for k, v in res.items():
    v = np.array(v) if v else np.array([np.nan])
    print(f"{k:6s} median {np.median(v):+.4f} mean {v.mean():+.4f} q10 {np.quantile(v,.1):+.4f} q90 {np.quantile(v,.9):+.4f} P>0 {np.mean(v>0):.2f}")
# full bags, log vs arithmetic, per fold
t, b, l = g(T, T), g(B, B), g(L, L); A = blend(t, b, l); G = blend(t, b, l, True)
print("full bags arith", round(wf1(y, A), 4), "log", round(wf1(y, G), 4), "per-fold Δ", [round(wf1(y[fo==k], G[fo==k]) - wf1(y[fo==k], A[fo==k]), 4) for k in (1,2,3,4)])
