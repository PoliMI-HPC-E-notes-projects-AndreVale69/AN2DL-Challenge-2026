"""S-next-9 combiner (no upload). D2 member = equal thirds of three DINOv3 ConvNeXt final bags (same selective-RGB
inference as S-next-7):  p = 0.35*HP6_rgb + 0.65*(mean_T + mean_B + mean_L)/3
OOF (strict folds 1-4, T4 6 paired seeds per arm): 6T .8386, T+B .8423, 6L .8438, T+B+L .8467 (best at HP6=.35; nested
LOFO weight .8453 with w in .30-.35, so .35 kept). ConvNeXt-L vs T replacement: per-seed +.0070 -.0000 +.0123 +.0072
+.0157 +.0130, NLL better 6/6 (gate: P .88, s43 0.0000 -> formal FAIL, reported). Usage: s9combine.py "42" "42 43"
(ConvNeXt-B seeds, ConvNeXt-L seeds)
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
S7 = prior.RUN / "final_s_next7_20261130"; OUT = prior.RUN / "final_cnb_20261130"; OUTL = prior.RUN / "final_cnl_20261130"; SEL = prior.RUN / "final_selective_rgb_20261129"
ids = pd.read_csv(ROOT / "data/sample_submission.csv").id
hp_raw = checked_probs(prior.H / "inference/probabilities.csv", ids)
mix6 = checked_probs(SEL / "probabilities.csv", ids)
ordinary = checked_probs(prior.OUT / "S-next-1/probabilities.csv", ids)
with np.load(SEL / "posterior_scan.npz", allow_pickle=False) as a: post = a["posterior"]
sel = (post.max(1) >= .8) & (post.argmax(1) != 0)
d42 = 2 * mix6 - hp_raw
C.check(np.abs(d42[~sel] - ordinary[~sel]).max() < 1e-5 and d42.min() > -1e-5, "seed-42 reconstruction")
d42 = np.clip(d42, 0, None); d42 /= d42.sum(1, keepdims=True)
hp_rgb = checked_probs(S7 / "hp6_rgb_probabilities.csv", ids)
tiny = np.mean([d42] + [checked_probs(S7 / f"d2_s{s}_probabilities.csv", ids) for s in (43, 44, 45, 46)], 0)
bs = [int(a) for a in sys.argv[1].split()]; ls = [int(a) for a in sys.argv[2].split()]
base = np.mean([checked_probs(OUT / f"d2_s{s}_probabilities.csv", ids) for s in bs], 0)
large = np.mean([checked_probs(OUTL / f"d2_s{s}_probabilities.csv", ids) for s in ls], 0)
p = .35 * hp_rgb + .65 * (tiny + base + large) / 3
s7 = checked_probs(S7 / "S-next-7/probabilities.csv", ids)
C.check(np.abs(.35 * hp_rgb + .65 * tiny - s7).max() < 1e-6, "S-next-7 reproduction")
s8 = checked_probs(OUT / "S-next-8_cnb42/probabilities.csv", ids)
q = OUTL / ("S-next-9_B" + "-".join(map(str, bs)) + "_L" + "-".join(map(str, ls))); q.mkdir(exist_ok=True)
pd.DataFrame(p, columns=C.PC).assign(id=ids)[["id", *C.PC]].to_csv(q / "probabilities.csv", index=False)
pd.DataFrame({"id": ids, "label": p.argmax(1)}).to_csv(q / "submission.csv", index=False)
v = validate(q / "submission.csv", q / "probabilities.csv"); C.write(q / "validation.json", v)
info = dict(weights=[.35] + [.65 / 3] * 3, members=["HP6_rgb", "mean ConvNeXt-T s42-46", f"mean ConvNeXt-B s{bs}", f"mean ConvNeXt-L s{ls}"], **v,
            changed_vs_snext7=int((s7.argmax(1) != p.argmax(1)).sum()), changed_vs_snext8a=int((s8.argmax(1) != p.argmax(1)).sum()),
            class_counts=np.bincount(p.argmax(1), minlength=10).tolist())
C.write(q / "provenance.json", info); print(json.dumps(info, indent=1))
