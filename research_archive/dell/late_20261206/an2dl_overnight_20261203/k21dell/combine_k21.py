"""S-next-11 candidate (2026-12-04): deployed S-next-10c with the HP6 slot replaced by the K21 ctl final-fit seed bag.
  p = 0.35 * mean(ctl s42..s44 final, Dell XPU bf16) + 0.65 * (mean LP s42-44 + mean B s42-43 + mean L s42-44)/3
The 0.65 part is taken from the deployed 10c probabilities: rest = (p10c - 0.35 * HP6_rgb), checked against the member files.
OOF evidence (strict folds 1-4, variant (a) replace): see score/score_k21gate.py output.
Usage: combine_k21.py "42 43 44"
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
PC = [f"p{i}" for i in range(10)]
B = Path.home() / "university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/dell/wave11_foundation_optimization_20261128"
K = Path.home() / "an2dl_overnight_20261203/k21dell"
ids = pd.read_csv(Path.home() / "hp6dell/data/sample_submission.csv").id


def probs(p):
    t = pd.read_csv(p).set_index("id").loc[ids, PC].to_numpy(np.float64)
    assert t.shape == (14736, 10) and np.isfinite(t).all() and np.allclose(t.sum(1), 1, atol=1e-3), p
    return t


p10 = probs(B / "final_lp_20261201/S-next-10_LP42-43-44_B42-43_L42-43-44/probabilities.csv")
hp6 = probs(B / "final_s_next7_20261130/hp6_rgb_probabilities.csv")
lp = np.mean([probs(B / f"final_lp_20261201/d2_s{s}_probabilities.csv") for s in (42, 43, 44)], 0)
cb = np.mean([probs(B / f"final_cnb_20261130/d2_s{s}_probabilities.csv") for s in (42, 43)], 0)
cl = np.mean([probs(B / f"final_cnl_20261130/d2_s{s}_probabilities.csv") for s in (42, 43, 44)], 0)
rest = .65 * (lp + cb + cl) / 3
err = np.abs(.35 * hp6 + rest - p10).max(); print("10c rebuild max abs err", err); assert err < 1e-5
seeds = [int(s) for s in sys.argv[1].split()]; SRC = sys.argv[2] if len(sys.argv) > 2 else "dell"
if SRC == "tpu":  # Kaggle K21 (TPU v5e-8): 4 fold models per seed, test probabilities in test_ids.csv order
    T = Path.home() / "an2dl_overnight_20261203/score/kaggle/dl_k21/out"; tid = pd.read_csv(T / "test_ids.csv").id
    ctl = np.mean([pd.DataFrame(np.load(T / f"ctl_s{s}/test_fold{f}.npy").astype(np.float64), index=tid).loc[ids].to_numpy() for s in seeds for f in (1, 2, 3, 4)], 0)
    assert ctl.shape == (14736, 10) and np.allclose(ctl.sum(1), 1, atol=1e-3)
else:
    ctl = np.mean([probs(K / f"final/ctl_s{s}/test.csv") for s in seeds], 0)
VAR = sys.argv[3] if len(sys.argv) > 3 else "a"  # a: ctl replaces HP6; b: slot = (HP6 + ctl)/2
p = .35 * (ctl if VAR == "a" else (hp6 + ctl) / 2) + rest
tag = "S-next-13_k21ctl" + "-".join(map(str, seeds)) + "_" + SRC + "_" + VAR; q = K / "submit" / tag; q.mkdir(parents=True, exist_ok=True)
pd.DataFrame(p, columns=PC).assign(id=ids)[["id", *PC]].to_csv(q / "probabilities.csv", index=False)
sub = pd.DataFrame({"id": ids, "label": p.argmax(1)}); sub.to_csv(q / "submission.csv", index=False)
info = dict(variant=VAR, formula=".35*mean(k21 ctl %s s%s) + .65*(LP42-44 + B42-43 + L42-44)/3" % ("TPU 4-fold ensemble" if SRC == "tpu" else "Dell final fit", seeds), n=len(sub),
            changed_vs_10c=int((p.argmax(1) != p10.argmax(1)).sum()),
            argmax_agree_ctl_vs_hp6=float((ctl.argmax(1) == hp6.argmax(1)).mean()),
            class_counts=np.bincount(p.argmax(1), minlength=10).tolist(), class_counts_10c=np.bincount(p10.argmax(1), minlength=10).tolist())
json.dump(info, open(q / "provenance.json", "w"), indent=1); print(json.dumps(info, indent=1)); print("OUT", q)
