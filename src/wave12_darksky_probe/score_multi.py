"""Multi-seed paired scorer (2026-11-30). Strict OOF folds 1-4, fold 0 sealed, test never read.

For every arm with >=1 complete seed, compare against the D2_full baseline at the SAME seeds:
  per-seed paired delta of the HP6 blend (0.5/0.5 and the S-next-7 weights 0.35 HP6 / 0.65 D2),
  and the seed-bag delta (mean prob over the arm's seeds vs mean prob over the same baseline seeds),
  with a group bootstrap P(delta>0) for the bag. Predeclared gate for promotion to a final fit:
  bag delta (0.35/0.65) >= +0.003, every seed delta > 0, bootstrap P >= 0.9, >= 3 seeds.
  Blend NLL (lower is better) is reported as a continuous, less noisy secondary signal; a wF1 pass with a
  worse bag NLL is flagged for review.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

H = Path(__file__).resolve().parent
W = H.parents[0] / "wave11_foundation_optimization_20261128"
PC = [f"p{i}" for i in range(10)]
BASE = {42: W / "phase2/jobs/D2_full", 43: W / "next_refinement_20261129/jobs/full224_seed43",
        44: W / "next_refinement_20261129/jobs/full224_seed44", 45: H / "confirm/D2_full_base_s45", 46: H / "confirm/D2_full_base_s46"}
ARMS = {"res256": {42: H / "jobs/D2_full_res256", 43: H / "confirm/D2_full_res256_s43", 44: H / "confirm/D2_full_res256_s44"},
        "res256_replicate": {42: W / "next_refinement_20261129/jobs/full256_seed42"}}
for v in ("cns", "cnb", "wd01", "ep24", "res320", "ls10", "rot"):
    ARMS[v] = {42: H / f"jobs/D2_full_{v}", **{s: H / f"confirm/D2_full_{v}_s{s}" for s in (43, 44, 45, 46)}}
hp6 = pd.read_csv(H.parents[0] / "wave12_adaptation_integration_20261128/oof/HP6.csv").set_index("id")


def done(d):
    return all((d / f"fold{f}/completion.json").exists() for f in (1, 2, 3, 4))


def oof(d):
    fr = pd.concat([pd.read_csv(d / f"fold{f}/clean_d4.csv") for f in (1, 2, 3, 4)]).set_index("id")
    return fr.loc[hp6.index]


ref = oof(BASE[42]); y = ref.label.to_numpy(); grp = ref.group.to_numpy(); fo = ref.fold.to_numpy()
H6 = hp6[PC].to_numpy()
wf = lambda p: f1_score(y, p.argmax(1), average="weighted")
nll = lambda p: float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-7, 1)).mean())
cf = lambda p, c: f1_score(y, p.argmax(1), average=None, labels=range(10), zero_division=0)[c]
ug = np.unique(grp); idx = {g: np.flatnonzero(grp == g) for g in ug}
rng = np.random.default_rng(0); BOOT = [np.concatenate([idx[g] for g in rng.choice(ug, len(ug))]) for _ in range(1000)]
P = {s: oof(d)[PC].to_numpy() for s, d in BASE.items() if done(d)}
out, rows = {}, []
for arm, seeds in ARMS.items():
    S = sorted(s for s, d in seeds.items() if done(d) and s in P)
    if not S:
        continue
    A = {s: oof(seeds[s])[PC].to_numpy() for s in S}
    per = {s: dict(alone=wf(A[s]) - wf(P[s]), b50=wf(.5 * A[s] + .5 * H6) - wf(.5 * P[s] + .5 * H6),
                   b35=wf(.65 * A[s] + .35 * H6) - wf(.65 * P[s] + .35 * H6),
                   nll=nll(.65 * A[s] + .35 * H6) - nll(.65 * P[s] + .35 * H6)) for s in S}
    a, b = np.mean([A[s] for s in S], 0), np.mean([P[s] for s in S], 0)
    qa, qb = (.65 * a + .35 * H6).argmax(1), (.65 * b + .35 * H6).argmax(1)
    ds = np.array([f1_score(y[i], qa[i], average="weighted") - f1_score(y[i], qb[i], average="weighted") for i in BOOT])
    bag = wf(.65 * a + .35 * H6) - wf(.65 * b + .35 * H6)
    gate = len(S) >= 3 and bag >= .003 and all(per[s]["b35"] > 0 for s in S) and (ds > 0).mean() >= .9
    out[arm] = dict(seeds=S, per_seed=per, bag_b35=bag, bag_alone=wf(a) - wf(b), bag_wF1=wf(.65 * a + .35 * H6),
                    base_bag_wF1=wf(.65 * b + .35 * H6), boot_p=float((ds > 0).mean()),
                    c0=cf(.65 * a + .35 * H6, 0) - cf(.65 * b + .35 * H6, 0), c7=cf(.65 * a + .35 * H6, 7) - cf(.65 * b + .35 * H6, 7),
                    gate=bool(gate), bag_b50=wf(.5 * a + .5 * H6) - wf(.5 * b + .5 * H6), bag_nll=nll(.65 * a + .35 * H6) - nll(.65 * b + .35 * H6))
    rows.append(f"| {arm} | {','.join(map(str, S))} | " + " ".join(f"{per[s]['b35']:+.4f}" for s in S) +
                f" | {np.mean([per[s]['alone'] for s in S]):+.4f} | {bag:+.4f} | {out[arm]['bag_b50']:+.4f} | " + " ".join(f"{per[s]['nll']:+.3f}" for s in S) + f" | {out[arm]['bag_nll']:+.4f} | {(ds > 0).mean():.2f} | {out[arm]['c0']:+.3f} | {out[arm]['c7']:+.3f} | {'PASS' if gate else ('FAIL' if len(S) >= 3 else 'pending')} |")
txt = ("| arm | seeds | per-seed Δ blend(.35/.65) | mean Δ standalone | bag Δ blend | bag Δ 50/50 | per-seed ΔNLL | bag ΔNLL | boot P>0 | c0 Δ | c7 Δ | gate |\n"
       "|---|---|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(rows) +
       f"\n\nBaseline per-seed blend(.35/.65): " + ", ".join(f"s{s} {wf(.65 * P[s] + .35 * H6):.4f}" for s in sorted(P)) + "\n")
json.dump(out, open(H / "multi_results.json", "w"), indent=1, default=float)
open(H / "MULTI.md", "w").write(txt); print(txt)
