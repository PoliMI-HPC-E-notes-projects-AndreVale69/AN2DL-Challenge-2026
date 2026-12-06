"""Promotion gate for the tone-robust log-polar ConvNeXt-T arms (lpaug, lpcons) against the matched control (regen-lp,
identical recipe without the photometric augmentation). Clean strict OOF, folds 1-4. The LP slot of the 10c blend is
replaced; HP6/B/L use their replayed clean/deployed predictions. LP slot uses ordinary TTA (the CSVs) for every arm, so the
comparison is paired. Gate: blend delta >= +0.003, every paired seed delta > 0, bootstrap P(delta>0) >= .90."""
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
RR = "/home/andre/an2dl_regen"
exec(open(f"{RR}/replay/score_blend.py").read().split("M = {k")[0])  # ids, y, g, fo, pos, member()
M = {k: member(v) for k, v in MEMBERS.items()}
def csv(arm, s):
    P = np.zeros((len(ids), 10)); seen = 0
    for f in (1, 2, 3, 4):
        d = pd.read_csv(f"{RR}/{'dl_lp/out/lp' if arm == 'ctl' else 'dl_lptone/out/' + arm}_s{s}/fold{f}.csv")
        ix = [pos[i] for i in d["id"]]; P[ix] = d[[f"p{c}" for c in range(10)]].values; seen += len(ix)
    assert seen == len(ids); return P
w = lambda p, ix=slice(None): f1_score(y[ix], p[ix], average="weighted")
rng = np.random.default_rng(0); ug = {f: np.unique(g[fo == f]) for f in np.unique(fo)}; gi = {x: np.flatnonzero(g == x) for x in np.unique(g)}
draws = [np.concatenate([gi[x] for f in ug for x in rng.choice(ug[f], len(ug[f]))]) for _ in range(2000)]
other = lambda lp: (.35 * M["HP6"][0, 1] + .65 * (lp + M["B"][0, 1] + M["L"][0, 1]) / 3).argmax(-1)
S = (42, 43, 44); C = {(a, s): csv(a, s) for a in ("ctl", "lpaug", "lpcons") for s in S}
print("standalone LP wF1:", {f"{a}{s}": round(w(C[a, s].argmax(-1)), 4) for (a, s) in C})
print("LP-slot original replay (deployed clean) blend:", round(w(other(M["LP"][0, 1])), 5))
for a in ("lpaug", "lpcons"):
    base = other(np.mean([C["ctl", s] for s in S], 0)); arm = other(np.mean([C[a, s] for s in S], 0))
    bs = np.array([w(arm, ix) - w(base, ix) for ix in draws])
    seeds = [w(other(C[a, s]).copy()) - w(other(C["ctl", s])) for s in S]
    print(f"{a}: bag blend ctl {w(base):.5f} arm {w(arm):.5f} d {w(arm) - w(base):+.4f} P {np.mean(bs > 0):.2f} | per-seed d {' '.join(f'{d:+.4f}' for d in seeds)}"
          f" | standalone bag d {w(np.mean([C[a, s] for s in S], 0).argmax(-1)) - w(np.mean([C['ctl', s] for s in S], 0).argmax(-1)):+.4f}")
