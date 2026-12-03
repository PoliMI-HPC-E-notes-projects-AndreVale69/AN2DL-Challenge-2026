"""Strict deployed-bag scorer (Astra #6): candidate LP-member arm vs reference arm, paired seeds, in
  10c context: .35 HP6 + .65 (X + B s42-43 + L s42-44)/3   and   LPL context: .35 HP6 + .65 (X + B s42-43 + LPL s42-44)/3.
Bootstrap: 2,000 resamples of whole groups ('group' column) within each fold (fold-stratified).
Usage: score_strict.py <cand arm> <ref arm> <seeds, e.g. 42,43,44,45>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
cand, ref, S = sys.argv[1], sys.argv[2], tuple(int(s) for s in sys.argv[3].split(","))
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy(); fold = T0.loc[ids, "fold"].to_numpy(); grp = T0.loc[ids, "group"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); m = lambda a, s: load(a, s).loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([m(a, s) for s in ss], 0)
b, l, lpl = g("cnb", (42, 43)), g("cnl", (42, 43, 44)), g("lpl", (42, 43, 44))
rng = np.random.default_rng(0); idx_by = []
for f in (1, 2, 3, 4):
    rows = np.flatnonzero(fold == f); gs = np.unique(grp[rows]); members = {k: rows[grp[rows] == k] for k in gs}; idx_by.append((gs, members))
boots = []
for _ in range(2000):
    parts = []
    for gs, mem in idx_by: parts += [mem[k] for k in rng.choice(gs, len(gs))]
    boots.append(np.concatenate(parts))
print("standalone", {a: [round(wf1(y, m(a, s)), 4) for s in S] for a in (cand, ref)})
for ctx, third in (("10c ctx (L)", l), ("LPL ctx", lpl)):
    B = lambda x: .35 * h + .65 * (x + b + third) / 3
    ps = [wf1(y, B(m(cand, s))) - wf1(y, B(m(ref, s))) for s in S]; Q, R = B(g(cand, S)), B(g(ref, S)); d = wf1(y, Q) - wf1(y, R)
    P = np.mean([wf1(y[i], Q[i]) > wf1(y[i], R[i]) for i in boots])
    gate = d >= .003 and min(ps) > 0 and P >= .9 and len(S) >= 3
    print(f"{ctx:12s} {cand} vs {ref}: per-seed {' '.join(f'{x:+.4f}' for x in ps)} | bag{len(S)} {wf1(y, R):.4f}->{wf1(y, Q):.4f} d {d:+.4f} P {P:.2f} | folds",
          " ".join(f"{wf1(y[fold == f], Q[fold == f]) - wf1(y[fold == f], R[fold == f]):+.4f}" for f in (1, 2, 3, 4)), "| GATE", "PASS" if gate else "fail")
