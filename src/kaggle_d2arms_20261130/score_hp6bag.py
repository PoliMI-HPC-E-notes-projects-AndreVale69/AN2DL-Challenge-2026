"""HP6 seed bag (2026-12-03), predeclared before any new-seed result. Production 10c uses a single HP6 model (seed 42).
New strict OOF seeds: 43/44 = exact production trainer (src/hp_wave5_seed.py, HP CUDA, prefix cache);
45/46 = same recipe on Dell XPU (src/dell_hp6_seed.py, on-the-fly prefix). Candidates (HP6 slot weight .35 unchanged; LP s42-44,
B s42-43, L s42-44 fixed):
  (A) HP6 slot = mean(HP6 s42, s43, s44)      (B) HP6 slot = mean(HP6 s42..s46, all available)
Gate vs deployed 10c: bag d >= .003, fold-stratified group bootstrap (2,000) P >= .9, >= 3 of 4 folds d >= 0, >= 3 seeds in the bag.
(Per-seed d > 0 is replaced by the fold criterion: a seed bag has no paired single-seed arm.) Reported: each new seed standalone and
as a single-seed swap (noise reference)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
H = Path(__file__).resolve().parents[1]
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy(); fold = T0.loc[ids, "fold"].to_numpy(); grp = T0.loc[ids, "group"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([load(a, s).loc[ids, PC].to_numpy() for s in ss], 0)
lp, b, l = g("lp", (42, 43, 44)), g("cnb", (42, 43)), g("cnl", (42, 43, 44))


def seed(s):
    fs = [H / f"wave5/train_s{s}/six_block/fold{f}/probabilities.csv" for f in (1, 2, 3, 4)]
    if not all(p.exists() for p in fs): fs = [H / f"dell_hp6_seeds/hp6x_s{s}/fold{f}.csv" for f in (1, 2, 3, 4)]
    if not all(p.exists() for p in fs): return None
    t = pd.concat([pd.read_csv(p) for p in fs]).set_index("id"); assert t.index.is_unique and set(ids) <= set(t.index); return t.loc[ids, PC].to_numpy()


hs = {42: h, **{s: v for s in (43, 44, 45, 46) if (v := seed(s)) is not None}}
rng = np.random.default_rng(0); by = [(np.unique(grp[fold == f]), {k: np.flatnonzero((fold == f) & (grp == k)) for k in np.unique(grp[fold == f])}) for f in (1, 2, 3, 4)]
boots = [np.concatenate([mem[k] for gs, mem in by for k in rng.choice(gs, len(gs))]) for _ in range(2000)]
B = lambda v: .35 * v + .65 * (lp + b + l) / 3; R = B(h)
print("seeds", sorted(hs), "| standalone", {s: round(wf1(y, v), 4) for s, v in hs.items()}, "| single-seed swap d", {s: round(wf1(y, B(v)) - wf1(y, R), 4) for s, v in hs.items()})
for name, ss in (("(A) HP6 bag 42-44", (42, 43, 44)), ("(B) HP6 bag all", tuple(sorted(hs)))):
    if not set(ss) <= set(hs) or len(ss) < 3: print(name, "not available"); continue
    hb = np.mean([hs[s] for s in ss], 0); Q = B(hb); d = wf1(y, Q) - wf1(y, R); P = np.mean([wf1(y[i], Q[i]) > wf1(y[i], R[i]) for i in boots])
    fd = [wf1(y[fold == f], Q[fold == f]) - wf1(y[fold == f], R[fold == f]) for f in (1, 2, 3, 4)]
    gate = d >= .003 and P >= .9 and sum(x >= 0 for x in fd) >= 3
    print(f"{name:20s} seeds {ss} standalone {wf1(y, hb):.4f} | 10c {wf1(y, R):.4f}->{wf1(y, Q):.4f} d {d:+.4f} P {P:.2f} | folds", " ".join(f"{x:+.4f}" for x in fd), "| GATE", "PASS" if gate else "fail")
