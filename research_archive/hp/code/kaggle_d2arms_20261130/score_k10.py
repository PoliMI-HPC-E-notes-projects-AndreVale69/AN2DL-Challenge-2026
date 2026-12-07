"""k10 scorer (Astra 6.2 #3/#4). Paired within-run: each variant v in {lep8,lswa,lc224,lc288,mix288=½l12+½lc288,mix224=½l12+½lc224}
vs l12 from the same (seed, fold) run. Two contexts at HP6 .35: (a) single L member: .35h+.65·L; (b) production-like
D2 = (T bag s42-49 + B bag s42-47 + L)/3. Per-seed Δ, bag Δ (mean over seeds), ΔNLL, paired bootstrap P on the bag.
Gate (predeclared): ≥3 seeds, bag Δ ≥ +.003 in context (b), every per-seed Δ > 0, P ≥ .9."""
import sys, glob, os
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
D = Path(__file__).resolve().parent / "kaggle_out/out"
seeds = sorted(int(p.split("_s")[1]) for p in glob.glob(str(D / "lc288_s*")) if len(glob.glob(p + "/fold*.csv")) == 4)
T = [load("base", s) for s in range(42, 50)]; ids = T[0].index; y = T[0].loc[ids, "label"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy()
t = np.mean([d.loc[ids, PC].to_numpy() for d in T], 0); b = np.mean([load("cnb", s).loc[ids, PC].to_numpy() for s in range(42, 48)], 0)
V = {v: {s: load(v, s).loc[ids, PC].to_numpy() for s in seeds} for v in ("l12", "lep8", "lswa", "lc224", "lc288")}
V["mix288"] = {s: (V["l12"][s] + V["lc288"][s]) / 2 for s in seeds}; V["mix224"] = {s: (V["l12"][s] + V["lc224"][s]) / 2 for s in seeds}
nll = lambda p: -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)))
ctx = dict(a=lambda L: .35 * h + .65 * L, b=lambda L: .35 * h + .65 * (t + b + L) / 3)
print("seeds", seeds, "| l12 standalone", [round(wf1(y, V["l12"][s]), 4) for s in seeds])
rng = np.random.default_rng(0); bi = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
for c, f in ctx.items():
    base = {s: f(V["l12"][s]) for s in seeds}; bagb = f(np.mean([V["l12"][s] for s in seeds], 0))
    for v in ("lep8", "lswa", "lc224", "lc288", "mix224", "mix288"):
        ps = [wf1(y, f(V[v][s])) - wf1(y, base[s]) for s in seeds]
        bag = f(np.mean([V[v][s] for s in seeds], 0)); db = wf1(y, bag) - wf1(y, bagb)
        P = np.mean([wf1(y[i], bag[i]) - wf1(y[i], bagb[i]) > 0 for i in bi])
        dn = nll(bag) - nll(bagb); ok = len(seeds) >= 3 and db >= .003 and min(ps) > 0 and P >= .9
        print(f"ctx {c} {v:6s} per-seed {' '.join(f'{x:+.4f}' for x in ps)} | bag {db:+.4f} | ΔNLL {dn:+.4f} | P {P:.2f} | {'PASS' if ok and c == 'b' else ('pass-a' if ok else 'FAIL')}")
