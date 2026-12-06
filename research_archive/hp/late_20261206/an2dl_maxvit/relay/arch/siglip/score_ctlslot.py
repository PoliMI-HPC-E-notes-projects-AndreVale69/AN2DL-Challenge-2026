"""ctl-slot scorer for architecture candidates (2026-12-05; written before any SigLIP 2 / MaxViT fold result was read).
Usage: score_ctlslot.py ARM_ROOT ARM [SEEDS]   e.g. ~/an2dl_siglip/out sig 42   |  ~/an2dl_siglip/mxv mxv 42,43,44
Primary formula (fixed in advance): 13b form .35*(HP6 + X)/2 + .65*(LP s42-44 + B s42-43 + L s42-44)/3,
i.e. 17.5 % HP6 + 17.5 % candidate + 65 % existing ConvNeXts. No weight search.
 (1) MATCHED: X = candidate bag vs X = Dell ctl bag of the same seeds (k21dell/out/ctl_s*), same folds.
 (2) DEPLOYED: X = candidate bag vs X = deployed TPU ctl s42-44 bag (= 13b; replay must give .85195875 on all 4 folds).
Reports: standalone wF1, blend wF1 delta, fold-stratified group-bootstrap P(delta>0), per-fold deltas, fixed/broken,
0<->7 (disturbed<->loose spiral) and 6<->7 (tight<->loose spiral) confusions, complementarity vs 13b errors.
Seed-42 advance rule (predeclared): MATCHED delta > 0 overall and > 0 on >= 3 of 4 folds.
Promotion (team standard, after 3 seeds): delta >= +0.003, positive per-seed paired deltas for all 3 seeds, P >= 0.90."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.home() / "an2dl_overnight_20261203/score"))
from common import Ref, PC, wf1

root, arm = Path(sys.argv[1]).expanduser(), sys.argv[2]
seeds = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "42").split(",")]
r = Ref()
def tab(d):
    fs = {int(p.stem[-1]): p for p in Path(d).glob("fold[1-4].csv")}
    return (pd.concat([pd.read_csv(p) for p in fs.values()]).set_index("id") if fs else None), set(fs)
CAND = {s: tab(root / f"{arm}_s{s}") for s in seeds}
DCTL = {s: tab(Path.home() / f"an2dl_overnight_20261203/k21dell/out/ctl_s{s}") for s in seeds}
TPU = {s: tab(Path.home() / f"an2dl_siglip/ref/ctl_tpu/ctl_s{s}")[0] for s in (42, 43, 44)}
folds = sorted(set.intersection(*[CAND[s][1] for s in seeds], *[DCTL[s][1] for s in seeds]))
assert folds, "no complete fold"
A = lambda t: t.loc[r.ids, PC].to_numpy()
for s in seeds:
    for t in (CAND[s][0], DCTL[s][0]):
        m = t.loc[r.ids[np.isin(r.fold, folds)], ["label", "fold", "group"]]; assert (m.to_numpy() == r.meta[np.isin(r.fold, folds)].to_numpy()).all()
TB = np.mean([A(TPU[s]) for s in (42, 43, 44)], 0)
rest = .65 * (np.mean([r.lps[s] for s in (42, 43, 44)], 0) + r.b + r.l) / 3
slot = lambda X: .35 * (r.h + X) / 2 + rest
B13 = slot(TB); assert np.isclose(wf1(r.y, B13), .8519587465), wf1(r.y, B13)

sel = np.isin(r.fold, folds); y = r.y[sel]
def S(full): return full[sel] if full.shape[0] == len(r.ids) else full
def bagf(D):
    return np.mean([np.nan_to_num(D[s][0].reindex(r.ids)[PC].to_numpy()) for s in seeds], 0)
XC, XD = bagf(CAND), bagf(DCTL)
sub = Ref.__new__(Ref); sub.y = y; sub.fold = r.fold[sel]; sub.grp = r.grp[sel]; rng = np.random.default_rng(0)
by = [(np.unique(sub.grp[sub.fold == f]), {k: np.flatnonzero((sub.fold == f) & (sub.grp == k)) for k in np.unique(sub.grp[sub.fold == f])}) for f in folds]
sub.boots = [np.concatenate([mem[k] for gs, mem in by for k in rng.choice(gs, len(gs))]) for _ in range(2000)]
def conf(P, a, b): p = P.argmax(1); return int(((y == a) & (p == b)).sum() + ((y == b) & (p == a)).sum())
def line(name, Q, R):
    o = Ref.compare(sub, Q, R)
    print(f"[{name}] {o['ref']:.5f} -> {o['cand']:.5f}  d {o['d']:+.5f}  P {o['P']:.3f}  folds " + " ".join(f"{x:+.4f}" for x in o["folds"])
          + f"  fixed {o['fixed']} broken {o['broken']}  0<->7 {conf(R,0,7)}->{conf(Q,0,7)}  6<->7 {conf(R,6,7)}->{conf(Q,6,7)}")
    return o

print(f"{arm} seeds {seeds} | folds {folds} | n {sel.sum()}")
for s in seeds:
    c, d_ = S(np.nan_to_num(CAND[s][0].reindex(r.ids)[PC].to_numpy())), S(np.nan_to_num(DCTL[s][0].reindex(r.ids)[PC].to_numpy()))
    print(f"  seed {s}: standalone {arm} {wf1(y, c):.5f}  Dell ctl {wf1(y, d_):.5f}  (d {wf1(y, c) - wf1(y, d_):+.5f})"
          + (f" | matched blend d {wf1(y, S(slot(np.nan_to_num(CAND[s][0].reindex(r.ids)[PC].to_numpy())))) - wf1(y, S(slot(np.nan_to_num(DCTL[s][0].reindex(r.ids)[PC].to_numpy())))):+.5f}" if len(seeds) > 1 else ""))
print(f"  bag standalone {arm} {wf1(y, S(XC)):.5f}  Dell ctl {wf1(y, S(XD)):.5f}  deployed TPU ctl {wf1(y, S(TB)):.5f}")
o1 = line("1 MATCHED  ctl-slot: cand vs Dell ctl same seeds", S(slot(XC)), S(slot(XD)))
o2 = line("2 DEPLOYED ctl-slot: cand vs 13b (TPU ctl s42-44)", S(slot(XC)), S(B13))
bad = S(B13).argmax(1) != y; cr = S(XC).argmax(1) == y
fam = np.stack([S(m) for m in (r.h, TB, np.mean(list(r.lps.values()), 0), r.b, r.l)]).argmax(2); allw = (fam != y).all(0) & bad
print(f"  complementarity: 13b errors {bad.sum()}, cand right alone on {(bad & cr).sum()}, of which all-five-wrong {(allw & cr).sum()} (of {allw.sum()})")
pos = sum(x > 0 for x in o1["folds"])
print(f"  seed-advance rule (matched d>0 and >=3/4 folds positive): {'PASS' if o1['d'] > 0 and pos >= 3 and len(folds) == 4 else 'FAIL' if len(folds) == 4 else 'INCOMPLETE'} ({pos}/{len(folds)} folds positive)")
