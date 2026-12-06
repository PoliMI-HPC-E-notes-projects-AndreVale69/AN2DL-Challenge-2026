"""Mirror TTA gate (logbook 05/12), written before any mirrored prediction was read. Inference only, strict folds 1-4, n = 2,104.
Members re-predicted by their saved fold models: HP6 s42 (deployed; HP, FP32) and K21 ctl s42/s43/s44 (Dell XPU bf16).
C4 = 4 rotations (deployed). D4 = C4 of the image + C4 of its left-right mirror (8 views, probability mean).
13b structure: .35 * (HP6 + ctl_s)/2 + .65 * (LP s42-44 + B s42-43 + L s42-44)/3 (ConvNeXt/LP already D4).
Per ctl seed s: base = HP6 C4 + ctl_s C4; candidates: both D4 (primary), only HP6 D4, only ctl D4.
Gate (team): bag delta >= +0.003, every paired seed delta > 0, bootstrap P >= .90."""
import os
from pathlib import Path
import numpy as np, pandas as pd
from common import *

r = Ref(); pos = {i: k for k, i in enumerate(r.ids)}; n = len(r.ids)
def hp6(seed):
    C, D = np.full((n, 10), np.nan), np.full((n, 10), np.nan)
    for f in (1, 2, 3, 4):
        z = np.load(Path.home() / f"an2dl_d4/hp6/hp6_s{seed}_fold{f}.npz"); ix = [pos[i] for i in z["ids"]]
        L = z["logits"].astype(np.float64); P = np.exp(L - L.max(-1, keepdims=True)); P /= P.sum(-1, keepdims=True)
        C[ix] = P[:, :4].mean(1); D[ix] = P.mean(1)
    assert not np.isnan(C).any(); return C, D
def ctl(seed):
    C, D = np.full((n, 10), np.nan), np.full((n, 10), np.nan)
    for f in (1, 2, 3, 4):
        z = np.load(Path.home() / f"an2dl_d4/out/ctl_s{seed}/fold{f}.npz"); ix = [pos[i] for i in z["ids"]]
        C[ix] = z["c4"]; D[ix] = (z["c4"] + z["mirror"]) / 2
    assert not np.isnan(C).any(); return C, D
rest = .65 * (np.mean([r.lps[s] for s in (42, 43, 44)], 0) + r.b + r.l) / 3
HC, HD = hp6(42); print(f"HP6 s42 C4 repro vs archived: max {np.abs(HC - r.h).max():.2e} | standalone C4 {wf1(r.y, HC):.4f} D4 {wf1(r.y, HD):.4f}")
for s in (43, 44):
    if (Path.home() / f"an2dl_d4/hp6/hp6_s{s}_fold4.npz").exists():
        c, d = hp6(s); print(f"HP6 s{s} standalone C4 {wf1(r.y, c):.4f} D4 {wf1(r.y, d):.4f} (d {wf1(r.y, d) - wf1(r.y, c):+.4f})")
CT = {s: ctl(s) for s in (42, 43, 44) if (Path.home() / f"an2dl_d4/out/ctl_s{s}/fold4.npz").exists()}
for s, (c, d) in CT.items(): print(f"ctl s{s} standalone C4 {wf1(r.y, c):.4f} D4 {wf1(r.y, d):.4f} (d {wf1(r.y, d) - wf1(r.y, c):+.4f})")
for name, h, cflag in (("BOTH mirrored", HD, 1), ("HP6 only", HD, 0), ("ctl only", HC, 1)):
    per = []
    for s, (c, d) in CT.items():
        Q, R = .35 * (h + (d if cflag else c)) / 2 + rest, .35 * (HC + c) / 2 + rest; per.append(wf1(r.y, Q) - wf1(r.y, R))
    cb = np.mean([c for c, _ in CT.values()], 0); db = np.mean([d for _, d in CT.values()], 0)
    o = r.compare(.35 * (h + (db if cflag else cb)) / 2 + rest, .35 * (HC + cb) / 2 + rest)
    print(f"\n[{name}] seeds {list(CT)} per-seed d {' '.join(f'{x:+.4f}' for x in per)}\n  bag", fmt(o))
    print("  GATE", "PASS" if o["d"] >= .003 and all(x > 0 for x in per) and o["P"] >= .9 else "FAIL")
