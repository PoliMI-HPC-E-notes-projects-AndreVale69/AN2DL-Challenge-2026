"""Mirror-TTA leaderboard pair (2026-12-05, user request "submit just to see"; this pair FAILED the OOF gate: ctl-only mirror -0.0014).
13b layout with the TPU ctl ensemble replaced by the saved Dell ctl fold models (same recipe, OOF bit-identical):
  p = .35 * (HP6_final + ctl_dellfolds)/2 + .65 * (LP42-44 + B42-43 + L42-44)/3
  C4: ctl = mean over available fold models of the rotation-only TTA (the matched control)
  D4: ctl = mean over the same models of (C4 + mirrored C4)/2
Usage: combine_d4.py   (uses every out/ctl_s*/test_fold*.npz present)
"""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
PC = [f"p{i}" for i in range(10)]
B = Path.home() / "university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/dell/wave11_foundation_optimization_20261128"
ids = pd.read_csv(Path.home() / "hp6dell/data/sample_submission.csv").id


def probs(p):
    t = pd.read_csv(p).set_index("id").loc[ids, PC].to_numpy(np.float64)
    assert t.shape == (14736, 10) and np.isfinite(t).all() and np.allclose(t.sum(1), 1, atol=1e-3), p
    return t


p10 = probs(B / "final_lp_20261201/S-next-10_LP42-43-44_B42-43_L42-43-44/probabilities.csv")
hp6 = probs(B / "final_s_next7_20261130/hp6_rgb_probabilities.csv")
rest = .65 * (np.mean([probs(B / f"final_lp_20261201/d2_s{s}_probabilities.csv") for s in (42, 43, 44)], 0)
              + np.mean([probs(B / f"final_cnb_20261130/d2_s{s}_probabilities.csv") for s in (42, 43)], 0)
              + np.mean([probs(B / f"final_cnl_20261130/d2_s{s}_probabilities.csv") for s in (42, 43, 44)], 0)) / 3
assert np.abs(.35 * hp6 + rest - p10).max() < 1e-5
files = sorted(glob.glob(str(Path.home() / "an2dl_d4/out/ctl_s*/test_fold*.npz"))); assert files
c4, mi = [], []
for f in files:
    z = np.load(f); t = pd.Index(z["ids"])
    c4.append(pd.DataFrame(z["c4"], index=t).loc[ids].to_numpy(np.float64)); mi.append(pd.DataFrame(z["mirror"], index=t).loc[ids].to_numpy(np.float64))
c4, mi = np.mean(c4, 0), np.mean(mi, 0); d4 = (c4 + mi) / 2
# the deployed 13b (TPU ctl) for reference
s13b = pd.read_csv(Path.home() / "an2dl_overnight_20261203/k21dell/submit/S-next-13_k21ctl42-43-44_tpu_b/submission.csv").set_index("id").loc[ids, "label"].to_numpy()
info = dict(models=[f.split("out/")[1] for f in files], mirror_vs_c4_ctl_argmax_changed=int((c4.argmax(1) != mi.argmax(1)).sum()))
for tag, ctl in (("C4", c4), ("D4", d4)):
    p = .35 * (hp6 + ctl) / 2 + rest; lab = p.argmax(1)
    q = Path.home() / "an2dl_d4/submit" / f"S-d4pair_{tag}_n{len(files)}"; q.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(p, columns=PC).assign(id=ids)[["id", *PC]].to_csv(q / "probabilities.csv", index=False)
    pd.DataFrame({"id": ids, "label": lab}).to_csv(q / "submission.csv", index=False)
    info[tag] = dict(dir=str(q), changed_vs_13b=int((lab != s13b).sum()), changed_vs_10c=int((lab != p10.argmax(1)).sum()), class_counts=np.bincount(lab, minlength=10).tolist())
info["D4_vs_C4_changed"] = int(((.35 * (hp6 + d4) / 2 + rest).argmax(1) != (.35 * (hp6 + c4) / 2 + rest).argmax(1)).sum())
json.dump(info, open(Path.home() / "an2dl_d4/submit/d4pair_info.json", "w"), indent=1); print(json.dumps(info, indent=1))
