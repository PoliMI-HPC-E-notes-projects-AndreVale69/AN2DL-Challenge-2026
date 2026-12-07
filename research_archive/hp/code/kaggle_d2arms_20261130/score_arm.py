"""Generic new-member scorer (predeclared 2026-12-01, Astra 6.2 xhigh review). Usage: score_arm.py <arm>
P0 = .35 HP6 + .65 (T8+B6+L8)/3. Integrations of the arm X (single seed per-seed Δ, and seed bag):
 prod4   : .35 HP6 + .65 (T+B+L+X)/4
 trip    : keep P0 mass on {0,6,7}; within-triplet conditional = ½ P0 + ½ X
 pairgate: only rows whose P0 top-2 is {0,7} or {0,3}: within-pair conditional = ½ P0 + ½ X (pair mass kept)
Reports wF1 Δ, rescues/harms vs P0 on 0<->7, 6<->7, 0<->3, and bootstrap P. Gate: bag Δ ≥ .003, all seeds > 0, P ≥ .9."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
arm = sys.argv[1]; D = Path(__file__).resolve().parent / "kaggle_out/out"
seeds = sorted(int(p.split("_s")[1]) for p in glob.glob(str(D / f"{arm}_s*")) if len(glob.glob(p + "/fold*.csv")) == 4)
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([load(a, s).loc[ids, PC].to_numpy() for s in ss], 0)
t, b, l = g("base", range(42, 50)), g("cnb", range(42, 48)), g("cnl", range(42, 50)); P0 = .35 * h + .65 * (t + b + l) / 3; p0 = P0.argmax(1)
X = {s: load(arm, s).loc[ids, PC].to_numpy() for s in seeds}; Xb = np.mean(list(X.values()), 0)
def cond_mix(q, x, cols, rows):
    q = q.copy(); m = q[np.ix_(rows, cols)].sum(1, keepdims=True); c0 = q[np.ix_(rows, cols)] / m; c1 = x[np.ix_(rows, cols)]; c1 = c1 / c1.sum(1, keepdims=True)
    q[np.ix_(rows, cols)] = m * (.5 * c0 + .5 * c1); return q
top2 = np.sort(np.argsort(-P0, 1)[:, :2], 1)
def prod4(x): return .35 * h + .65 * (t + b + l + x) / 4
def trip(x): return cond_mix(P0, x, [0, 6, 7], np.arange(len(y)))
def pairgate(x):
    q = P0
    for pr in ([0, 7], [0, 3]):
        r = np.flatnonzero((top2 == pr).all(1)); q = cond_mix(q, x, pr, r)
    return q
base = wf1(y, P0); rng = np.random.default_rng(0); bi = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
print(arm, "seeds", seeds, "| P0", round(base, 4), "| X standalone", [round(wf1(y, X[s]), 4) for s in seeds], "| Tiny paired", [round(wf1(y, load('base', s).loc[ids, PC].to_numpy()), 4) for s in seeds])
pairs = {"0<->7": (0, 7), "6<->7": (6, 7), "0<->3": (0, 3)}
for name, fn in (("prod4", prod4), ("trip", trip), ("pairgate", pairgate)):
    ps = [wf1(y, fn(X[s])) - base for s in seeds]; Q = fn(Xb); q = Q.argmax(1); db = wf1(y, Q) - base
    P = np.mean([wf1(y[i], Q[i]) - wf1(y[i], P0[i]) > 0 for i in bi])
    rh = " ".join(f"{k} +{((q == y) & (p0 != y) & np.isin(y, v)).sum()}/-{((q != y) & (p0 == y) & np.isin(y, v)).sum()}" for k, v in pairs.items())
    print(f"{name:8s} per-seed {' '.join(f'{x:+.4f}' for x in ps)} | bag {db:+.4f} | P {P:.2f} | {rh} | {'PASS' if db >= .003 and min(ps) > 0 and P >= .9 else 'FAIL'}")
