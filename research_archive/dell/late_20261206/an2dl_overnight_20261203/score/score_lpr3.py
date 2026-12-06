"""Priority 1 multi-seed scorer (2026-12-04 08:10 CET, written before any s43/s44 lpr/lpx result was seen).
Same blend, slices, bootstrap and reporting as score_lpr.py (imported helpers), extended to seed bags:
  per-seed  : lpr_s vs lpx_s in LP slot s (other two LP slots = deployed k11), matched Dell backend -> paired seed delta
  B-bag     : LP slots s42-44 all lpr vs all lpx (Dell matched control)       -> primary like-for-like transform test
  A-bag     : LP slots s42-44 all lpr vs deployed k11 LP s42-44               -> what a deployment swap would change
Only seeds with all four strict folds complete for both arms are used; the evaluated seed count is printed."""
import numpy as np
from score_lpr import r, arm, slices, pairerr, Ref, wf1, fmt, PC

seeds = []
C, X = {}, {}
for s in (42, 43, 44):
    a, fa = arm("lpr", s); b, fb = arm("lpx", s)
    if a is not None and b is not None and fa == fb == {1, 2, 3, 4}:
        seeds.append(s); C[s] = a.loc[r.ids, PC].to_numpy(); X[s] = b.loc[r.ids, PC].to_numpy()
print("\n=== multi-seed | complete seeds:", seeds)
y = r.y; h, b, l = r.h, r.b, r.l
blend = lambda lps: .35 * h + .65 * (np.mean([lps[s] for s in (42, 43, 44)], 0) + b + l) / 3
rng = np.random.default_rng(0)
by = [(np.unique(r.grp[r.fold == f]), {k: np.flatnonzero((r.fold == f) & (r.grp == k)) for k in np.unique(r.grp[r.fold == f])}) for f in (1, 2, 3, 4)]
r.boots = [np.concatenate([mem[k] for gs, mem in by for k in rng.choice(gs, len(gs))]) for _ in range(2000)]
allm = np.ones(len(y), bool)


def rep(name, lc, lb, nseed):
    Q, R = blend(lc), blend(lb); o = Ref.compare(r, Q, R, slices(allm))
    o["folds"] = [wf1(y[r.fold == f], Q[r.fold == f]) - wf1(y[r.fold == f], R[r.fold == f]) for f in (1, 2, 3, 4)]
    pq, pr = Q.argmax(1), R.argmax(1)
    print(f"\n[{name}] seeds evaluated: {nseed} | folds [1,2,3,4] | n {len(y)}")
    print("  blend", fmt(o))
    print(f"  tight<->loose (6<->7) {pairerr(y, pr, 6, 7)} -> {pairerr(y, pq, 6, 7)} | disturbed<->loose (0<->7) {pairerr(y, pr, 0, 7)} -> {pairerr(y, pq, 0, 7)}")
    for nm, m in slices(allm).items(): print(f"  blend {nm}: n {m.sum()} errors {(pr[m] != y[m]).sum()} -> {(pq[m] != y[m]).sum()}")
    return o


for s in seeds:
    print(f"  standalone s{s}: lpx {wf1(y, X[s]):.4f} lpr {wf1(y, C[s]):.4f} k11 {wf1(y, r.lps[s]):.4f}")
    rep(f"per-seed s{s}: lpr vs lpx in slot {s}", {**r.lps, s: C[s]}, {**r.lps, s: X[s]}, 1)
if len(seeds) == 3:
    rep("B-bag lpr s42-44 vs lpx s42-44 (Dell matched)", C, X, 3)
    rep("A-bag lpr s42-44 vs deployed k11 LP s42-44", C, dict(r.lps), 3)
    mc, mx = np.mean([C[s] for s in seeds], 0), np.mean([X[s] for s in seeds], 0)
    print(f"  standalone LP bag: k11 {wf1(y, np.mean([r.lps[s] for s in seeds], 0)):.4f} lpx {wf1(y, mx):.4f} lpr {wf1(y, mc):.4f}")
    sl = slices(allm)
    for nm, m in sl.items(): print(f"  standalone bag {nm}: lpx err {(mx.argmax(1)[m] != y[m]).sum()} lpr err {(mc.argmax(1)[m] != y[m]).sum()} (n {m.sum()})")
