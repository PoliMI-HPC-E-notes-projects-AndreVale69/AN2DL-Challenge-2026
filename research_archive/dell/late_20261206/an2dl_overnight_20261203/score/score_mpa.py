"""MPA pilot scorer (2026-12-05, stage 4; written before any adapted-classifier fold result was read).
Matched pair on Dell XPU bf16, seed 42, folds 1-4, identical K21 ctl recipe; only the initial weights differ:
  ctl = official DINOv2 ViT-B/14 (k21dell/out_save/ctl_s42, bit-identical to the original Dell OOF)
  mpa = same checkpoint after masked-patch adaptation on 14,729 unlabeled competition images (an2dl_mpa_20261205/out/mpa_s42)
Inside 13b form: .35 * (HP6 + X)/2 + .65 * (LP s42-44 + B s42-43 + L s42-44)/3, i.e. only the 17.5 % K21 share changes.
Also (a) X replaces HP6 and standalone. Reports pooled wF1 delta, fold-stratified group-bootstrap P, per-fold deltas, fixes/breaks,
and the 0<->7 and 6<->7 confusions. Promotion to seeds 43/44 only if the (b) delta is positive overall and in >= 3 of 4 folds."""
import os
from pathlib import Path
import numpy as np, pandas as pd
from common import *

r = Ref()
def arm(d):
    fs = sorted(Path(d).glob("fold[1-4].csv"))
    return (pd.concat([pd.read_csv(p) for p in fs]).set_index("id"), {int(p.stem[-1]) for p in fs}) if fs else (None, set())
c, fc = arm(Path.home() / "an2dl_overnight_20261203/k21dell/out_save/ctl_s42")
x, fx = arm(Path.home() / "an2dl_mpa_20261205/out/mpa_s42")
folds = sorted(fc & fx); assert folds, "no complete fold pair"
sel = np.isin(r.fold, folds); y = r.y[sel]
C = c.loc[r.ids[sel], PC].to_numpy(); X = x.loc[r.ids[sel], PC].to_numpy(); H = r.h[sel]
rest = .65 * (np.mean([r.lps[s] for s in (42, 43, 44)], 0) + r.b + r.l)[sel] / 3
sub = Ref.__new__(Ref); sub.y = y; sub.fold = r.fold[sel]; sub.grp = r.grp[sel]; rng = np.random.default_rng(0)
by = [(np.unique(sub.grp[sub.fold == f]), {k: np.flatnonzero((sub.fold == f) & (sub.grp == k)) for k in np.unique(sub.grp[sub.fold == f])}) for f in folds]
sub.boots = [np.concatenate([mem[k] for gs, mem in by for k in rng.choice(gs, len(gs))]) for _ in range(2000)]
def conf(P, a, b): p = P.argmax(1); return int(((y == a) & (p == b)).sum() + ((y == b) & (p == a)).sum())
print(f"MPA pilot | folds {folds} | n {sel.sum()} | standalone ctl {wf1(y, C):.4f} mpa {wf1(y, X):.4f} (d {wf1(y, X) - wf1(y, C):+.4f})")
for v, fn in (("(b) 13b slot (HP6+X)/2", lambda z: (H + z) / 2), ("(a) replace HP6", lambda z: z)):
    Q, R = .35 * fn(X) + rest, .35 * fn(C) + rest
    o = Ref.compare(sub, Q, R)
    print(f"\n[{v}] mpa vs ctl\n  blend", fmt(o))
    print(f"  confusions ctl->mpa: 0<->7 {conf(R, 0, 7)} -> {conf(Q, 0, 7)} | 6<->7 {conf(R, 6, 7)} -> {conf(Q, 6, 7)}")
print(f"\nstandalone confusions ctl->mpa: 0<->7 {conf(C, 0, 7)} -> {conf(X, 0, 7)} | 6<->7 {conf(C, 6, 7)} -> {conf(X, 6, 7)}")
