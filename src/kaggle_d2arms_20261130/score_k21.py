"""k21 scorer, predeclared 2026-12-03 before any k21 result. Arms (TPU, seeds 42-44): ctl, llrd, llrdta, llrdtals (see kernel21/run.py).
For each non-control arm X: the HP6 slot of deployed 10c (.35 HP6 + .65 (LP s42-44 + B s42-43 + L s42-44)/3) is (a) replaced by bag(X) or
(b) set to (HP6 + bag(X))/2. Gate vs deployed 10c (standard): bag d >= .003, every per-seed d > 0 (single seed of X in the same formula),
fold-stratified group bootstrap (2,000) P >= .9, 3 seeds. Also reported: X vs ctl standalone per seed (mechanism, not gate)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
D = Path(__file__).resolve().parent / "dl_k21/out"; S = (42, 43, 44)
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy(); fold = T0.loc[ids, "fold"].to_numpy(); grp = T0.loc[ids, "group"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([load(a, s).loc[ids, PC].to_numpy() for s in ss], 0)
lp, b, l = g("lp", (42, 43, 44)), g("cnb", (42, 43)), g("cnl", (42, 43, 44))
def arm(a, s):
    fs = [D / f"{a}_s{s}/fold{f}.csv" for f in (1, 2, 3, 4)]
    if not all(p.exists() for p in fs): return None
    t = pd.concat([pd.read_csv(p) for p in fs]).set_index("id"); assert t.index.is_unique and set(ids) <= set(t.index); return t.loc[ids, PC].to_numpy()
rng = np.random.default_rng(0); by = [(np.unique(grp[fold == f]), {k: np.flatnonzero((fold == f) & (grp == k)) for k in np.unique(grp[fold == f])}) for f in (1, 2, 3, 4)]
boots = [np.concatenate([mem[k] for gs, mem in by for k in rng.choice(gs, len(gs))]) for _ in range(2000)]
B = lambda v: .35 * v + .65 * (lp + b + l) / 3; R = B(h); print(f"ref 10c {wf1(y, R):.4f} | HP6 standalone {wf1(y, h):.4f}")
A = {a: {s: v for s in S if (v := arm(a, s)) is not None} for a in ("ctl", "llrd", "llrdta", "llrdtals")}
for a, d in A.items(): print(f"{a:9s} standalone", {s: round(wf1(y, v), 4) for s, v in d.items()}, "bag", round(wf1(y, np.mean(list(d.values()), 0)), 4) if d else "-",
                             "| vs ctl", {s: round(wf1(y, v) - wf1(y, A['ctl'][s]), 4) for s, v in d.items() if s in A["ctl"]})
for a in ("llrd", "llrdta", "llrdtals"):
    for nm, fn in (("(a) replace", lambda v: B(v)), ("(b) (HP6+X)/2", lambda v: B((h + v) / 2))):
        if len(A[a]) < 3: print(a, nm, "incomplete", sorted(A[a])); continue
        ps = [wf1(y, fn(A[a][s])) - wf1(y, R) for s in S]; Q = fn(np.mean([A[a][s] for s in S], 0)); dd = wf1(y, Q) - wf1(y, R)
        P = np.mean([wf1(y[i], Q[i]) > wf1(y[i], R[i]) for i in boots]); gate = dd >= .003 and min(ps) > 0 and P >= .9
        print(f"{a:9s} {nm:14s} per-seed {' '.join(f'{x:+.4f}' for x in ps)} | {wf1(y, R):.4f}->{wf1(y, Q):.4f} d {dd:+.4f} P {P:.2f} | folds",
              " ".join(f"{wf1(y[fold == f], Q[fold == f]) - wf1(y[fold == f], R[fold == f]):+.4f}" for f in (1, 2, 3, 4)), "| GATE", "PASS" if gate else "fail")
