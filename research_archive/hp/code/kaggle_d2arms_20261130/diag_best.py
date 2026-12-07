"""Diagnostics of the current best OOF blend P = .35 HP6 + .65 (LP8 + B6 + L8)/3 (for Astra xhigh brief, 2026-12-01)."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
from sklearn.metrics import f1_score, confusion_matrix
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy(); fold = T0.loc[ids, "fold"].to_numpy() if "fold" in T0 else None
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([load(a, s).loc[ids, PC].to_numpy() for s in ss], 0)
lp, b, l, t = g("lp", range(42, 50)), g("cnb", range(42, 48)), g("cnl", range(42, 50)), g("base", range(42, 50))
P = .35 * h + .65 * (lp + b + l) / 3; p = P.argmax(1); e = p != y
print("wF1", round(wf1(y, P), 4), "acc", round(1 - e.mean(), 4), "errors", e.sum(), "/", len(y))
print("per-class F1", np.round(f1_score(y, p, average=None), 3).tolist(), "support", np.bincount(y).tolist())
cm = confusion_matrix(y, p); off = [(cm[i, j], i, j) for i in range(10) for j in range(10) if i != j]
print("top confusions (n true->pred):", sorted(off, reverse=True)[:12])
if fold is not None: print("per-fold wF1", [round(wf1(y[fold == f], P[fold == f]), 4) for f in sorted(set(fold))])
mem = {"HP6": h, "LP": lp, "B": b, "L": l, "T": t}
allwrong = np.all([m.argmax(1) != y for m in mem.values()], 0); print("errors where all 5 members wrong", (allwrong & e).sum())
c = P.max(1); print("errors by confidence >.95/.8-.95/.5-.8/<.5", [(e & (c > .95)).sum(), (e & (c > .8) & (c <= .95)).sum(), (e & (c > .5) & (c <= .8)).sum(), (e & (c <= .5)).sum()])
o = np.argsort(-P, 1); print("top-2 acc", round(np.mean((o[:, :2] == y[:, None]).any(1)), 4), "top-3", round(np.mean((o[:, :3] == y[:, None]).any(1)), 4))
for k, m in mem.items(): print("member", k, "wF1", round(wf1(y, m), 4))
