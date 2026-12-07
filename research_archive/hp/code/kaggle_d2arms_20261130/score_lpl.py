"""k14 log-polar ConvNeXt-L (lpl) in production context. Paired vs L (cnl) seeds 42-45 and blends; deployed counts replay too."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy(); fold = T0.loc[ids, "fold"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); m = lambda a, s: load(a, s).loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([m(a, s) for s in ss], 0)
S = range(42, 46); lp, b, l, lpl = g("lp", range(42, 50)), g("cnb", range(42, 48)), g("cnl", range(42, 50)), g("lpl", S)
print("standalone lpl seeds", [round(wf1(y, m("lpl", s)), 4) for s in S], "bag", round(wf1(y, lpl), 4), "| cnl same seeds", [round(wf1(y, m("cnl", s)), 4) for s in S], "| lp bag", round(wf1(y, lp), 4))
B = lambda *fs: .35 * h + .65 * np.mean(fs, 0)
base = B(lp, b, l); rng = np.random.default_rng(0); bi = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
def rep(name, Q):
    d = wf1(y, Q) - wf1(y, base); P = np.mean([wf1(y[i], Q[i]) > wf1(y[i], base[i]) for i in bi])
    print(f"{name:28s} {wf1(y, Q):.4f} d {d:+.4f} P {P:.2f} folds", " ".join(f"{wf1(y[fold == f], Q[fold == f]) - wf1(y[fold == f], base[fold == f]):+.4f}" for f in (1, 2, 3, 4)))
print("base LP+B+L", round(wf1(y, base), 4))
rep("LP+B+LPL (L->LPL)", B(lp, b, lpl)); rep("LP+LPL+L (B->LPL)", B(lp, lpl, l)); rep("LP+B+L+LPL quarters", B(lp, b, l, lpl)); rep("LP+LPL", B(lp, lpl)); rep("LPL+B+L (LP->LPL)", B(lpl, b, l))
print("per-seed L->LPL replacement:", " ".join(f"{wf1(y, B(lp, b, m('lpl', s))) - wf1(y, B(lp, b, m('cnl', s))):+.4f}" for s in S))
print("per-seed add as 4th:", " ".join(f"{wf1(y, B(lp, b, l, m('lpl', s))) - wf1(y, base):+.4f}" for s in S))
# deployed counts: LP 42-44, B 42-43, L 42-44
dep = B(g("lp", range(42, 45)), g("cnb", (42, 43)), g("cnl", range(42, 45))); print("deployed incumbent", round(wf1(y, dep), 4), "| deployed + LPL(42-43) quarters", round(wf1(y, B(g("lp", range(42, 45)), g("cnb", (42, 43)), g("cnl", range(42, 45)), g("lpl", (42, 43)))), 4),
      "| deployed L->LPL(42-44)", round(wf1(y, B(g("lp", range(42, 45)), g("cnb", (42, 43)), g("lpl", range(42, 45)))), 4))
