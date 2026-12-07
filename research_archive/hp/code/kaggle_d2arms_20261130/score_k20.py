"""k20 (Astra #7 exp. 1): HP6 recipe at 252 px (hp252) vs matched 224 px control (hp224), both TPU bf16, seeds 42-44.
Predeclared candidate: hp252 replaces the .35 HP6 slot of deployed 10c (LP s42-44, B s42-43, L s42-44 fixed).
Gate vs deployed 10c: bag d >= .003, all per-seed d > 0, fold-stratified group bootstrap P >= .9, >= 3 seeds.
Control: hp252 vs hp224 in the same slot (exposes backend/seed-count effects). Also reports hp224 vs production HP6 (backend check)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
from sklearn.metrics import f1_score
S = tuple(int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "42,43,44").split(","))
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy(); fold = T0.loc[ids, "fold"].to_numpy(); grp = T0.loc[ids, "group"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); m = lambda a, s: load(a, s).loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([m(a, s) for s in ss], 0)
lp, b, l = g("lp", (42, 43, 44)), g("cnb", (42, 43)), g("cnl", (42, 43, 44))
rng = np.random.default_rng(0); by = [(np.unique(grp[fold == f]), {k: np.flatnonzero((fold == f) & (grp == k)) for k in np.unique(grp[fold == f])}) for f in (1, 2, 3, 4)]
boots = [np.concatenate([mem[k] for gs, mem in by for k in rng.choice(gs, len(gs))]) for _ in range(2000)]
B = lambda v: .35 * v + .65 * (lp + b + l) / 3; R = B(h)
print("standalone HP6", round(wf1(y, h), 4), {a: [round(wf1(y, m(a, s)), 4) for s in S] for a in ("hp224", "hp252")})
for a in ("hp224", "hp252"): print("class F1", a, np.round(f1_score(y, g(a, S).argmax(1), average=None), 3))


def cmp(name, Q, Rr, ps):
    d = wf1(y, Q) - wf1(y, Rr); P = np.mean([wf1(y[i], Q[i]) > wf1(y[i], Rr[i]) for i in boots]); gate = d >= .003 and min(ps) > 0 and P >= .9 and len(S) >= 3
    print(f"{name:30s} per-seed {' '.join(f'{x:+.4f}' for x in ps)} | {wf1(y, Rr):.4f}->{wf1(y, Q):.4f} d {d:+.4f} P {P:.2f} | folds",
          " ".join(f"{wf1(y[fold == f], Q[fold == f]) - wf1(y[fold == f], Rr[fold == f]):+.4f}" for f in (1, 2, 3, 4)), "| GATE", "PASS" if gate else "fail")


cmp("CAND hp252 replaces HP6 vs 10c", B(g("hp252", S)), R, [wf1(y, B(m("hp252", s))) - wf1(y, R) for s in S])
cmp("control hp224 replaces HP6", B(g("hp224", S)), R, [wf1(y, B(m("hp224", s))) - wf1(y, R) for s in S])
cmp("hp252 vs hp224 (paired)", B(g("hp252", S)), B(g("hp224", S)), [wf1(y, B(m("hp252", s))) - wf1(y, B(m("hp224", s))) for s in S])
