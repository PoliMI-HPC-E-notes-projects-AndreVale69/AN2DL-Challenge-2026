"""k11 log-polar member scorer (predeclared 2026-12-01).
(a) production: P0 = .35 HP6 + .65 (T8+B6+L8)/3 vs P1 = .35 HP6 + .65 (T8+B6+L8+LP)/4 with LP = single seed (per-seed Δ) and LP bag.
(b) triplet specialist: keep P0's total mass on {0,6,7}; replace its conditional triplet distribution by ½ P0-cond + ½ LP-cond.
(c) standalone LP vs paired Tiny base seed. Gate as usual on the production context: bag Δ ≥ +.003, all per-seed Δ > 0, P ≥ .9."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
from sklearn.metrics import f1_score
D = Path(__file__).resolve().parent / "kaggle_out/out"
seeds = sorted(int(p.split("_s")[1]) for p in glob.glob(str(D / "lp_s*")) if len(glob.glob(p + "/fold*.csv")) == 4)
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([load(a, s).loc[ids, PC].to_numpy() for s in ss], 0)
t, b, l = g("base", range(42, 50)), g("cnb", range(42, 48)), g("cnl", range(42, 50)); P0 = .35 * h + .65 * (t + b + l) / 3
LP = {s: load("lp", s).loc[ids, PC].to_numpy() for s in seeds}; LPbag = np.mean(list(LP.values()), 0); TR = [0, 6, 7]
def prod(x): return .35 * h + .65 * (t + b + l + x) / 4
def trip(x):
    q = P0.copy(); m = P0[:, TR].sum(1, keepdims=True); c0 = P0[:, TR] / m; c1 = x[:, TR] / x[:, TR].sum(1, keepdims=True); q[:, TR] = m * (.5 * c0 + .5 * c1); return q
base = wf1(y, P0); rng = np.random.default_rng(0); bi = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
print("seeds", seeds, "| P0", round(base, 4), "| LP standalone", [round(wf1(y, LP[s]), 4) for s in seeds], "vs Tiny", [round(wf1(y, load('base', s).loc[ids, PC].to_numpy()), 4) for s in seeds])
for name, fn in (("prod 1/4", prod), ("triplet ½", trip)):
    ps = [wf1(y, fn(LP[s])) - base for s in seeds]; Q = fn(LPbag); db = wf1(y, Q) - base
    P = np.mean([wf1(y[i], Q[i]) - wf1(y[i], P0[i]) > 0 for i in bi])
    f = f1_score(y, Q.argmax(1), average=None); f0 = f1_score(y, P0.argmax(1), average=None)
    print(f"{name:10s} per-seed {' '.join(f'{x:+.4f}' for x in ps)} | bag {db:+.4f} | P {P:.2f} | ΔF1 c0 {f[0]-f0[0]:+.3f} c6 {f[6]-f0[6]:+.3f} c7 {f[7]-f0[7]:+.3f} | {'PASS' if db >= .003 and min(ps) > 0 and P >= .9 else 'FAIL'}")
