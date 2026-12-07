"""S-next-11 combiner (no upload): as S-next-10 but the ConvNeXt-L third is LOG-POLAR ConvNeXt-L (final_lpl_20261201).
OOF k14: L->LPL in the blend bag +.0029 (.8538->.8568), per-seed +.0042 +.0019 +.0063 +.0016, P .85, deployed replay +.0032.
Usage: s11combine.py LP_SEEDS B_SEEDS LPL_SEEDS
Previous header:

  p = 0.35*HP6_rgb + 0.65*(mean_LP + mean_B + mean_L)/3   (same selective-RGB test inference for every member)
OOF (strict folds 1-4, Kaggle T4 bags: LP 8 seeds, B 6, L 8): T+B+L .8466 -> LP+B+L .8538 (+.0072, paired bootstrap P 1.00,
folds +.0053/+.0136/+.0075/+.0022; nested LOFO HP6 weight .8543). LP vs T replacement 8 paired seeds: +.0133 -.0034 +.0157
+.0106 +.0169 +.0088 +.0093 +.0155 (bag +.0120, P .98, NLL better 8/8; formal gate FAIL because s43 < 0, reported).
Usage: s10combine.py "42" "42 43" "42 43 44"  (LP seeds, ConvNeXt-B seeds, ConvNeXt-L seeds)
"""
import os, sys, json
from pathlib import Path
ROOT = Path(os.environ["WAVE10_ROOT"]).resolve()
sys.path[:0] = [str(ROOT / "src/wave11_s_next")]
import run as prior
import numpy as np, pandas as pd
from dell_wave4_contract import checked_probs
from submission_validation import validate
C = prior.C
S7 = prior.RUN / "final_s_next7_20261130"; OB = prior.RUN / "final_cnb_20261130"; OL = prior.RUN / "final_cnl_20261130"; OP = prior.RUN / "final_lp_20261201"; OLP = prior.RUN / "final_lpl_20261201"
ids = pd.read_csv(ROOT / "data/sample_submission.csv").id
hp_rgb = checked_probs(S7 / "hp6_rgb_probabilities.csv", ids)
ps, bs, ls = ([int(a) for a in x.split()] for x in sys.argv[1:4])
lp = np.mean([checked_probs(OP / f"d2_s{s}_probabilities.csv", ids) for s in ps], 0)
base = np.mean([checked_probs(OB / f"d2_s{s}_probabilities.csv", ids) for s in bs], 0)
large = np.mean([checked_probs(OLP / f"d2_s{s}_probabilities.csv", ids) for s in ls], 0)
p = .35 * hp_rgb + .65 * (lp + base + large) / 3
ref = checked_probs(OP / "S-next-10_LP42-43-44_B42-43_L42-43-44/probabilities.csv", ids)  # S-next-10c (public 0.8688)
tag = "S-next-11_LP" + "-".join(map(str, ps)) + "_B" + "-".join(map(str, bs)) + "_LPL" + "-".join(map(str, ls)); q = OLP / tag; q.mkdir(exist_ok=True)
pd.DataFrame(p, columns=C.PC).assign(id=ids)[["id", *C.PC]].to_csv(q / "probabilities.csv", index=False)
pd.DataFrame({"id": ids, "label": p.argmax(1)}).to_csv(q / "submission.csv", index=False)
v = validate(q / "submission.csv", q / "probabilities.csv"); C.write(q / "validation.json", v)
info = dict(weights=[.35] + [.65 / 3] * 3, members=["HP6_rgb", f"mean log-polar ConvNeXt-T s{ps}", f"mean ConvNeXt-B s{bs}", f"mean log-polar ConvNeXt-L s{ls}"], **v,
            changed_vs_snext10c=int((ref.argmax(1) != p.argmax(1)).sum()), class_counts=np.bincount(p.argmax(1), minlength=10).tolist(),
            class_counts_snext10c=np.bincount(ref.argmax(1), minlength=10).tolist())
C.write(q / "provenance.json", info); print(json.dumps(info, indent=1)); print("OUT", q)
