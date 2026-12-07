"""S-next-8 combiner (no upload). D2 member = equal mix of the S-next-7 ConvNeXt-T final bag (s42-46, selective RGB)
and the ConvNeXt-B final bag (seeds given on the command line, same inference):
    p = 0.35*HP6_rgb + 0.65*(0.5*mean_T + 0.5*mean_B)
OOF evidence (strict folds 1-4, T4 paired seeds 42-47): T+B pair beats T+T' pair on 6/6 seeds (mean +0.0026);
3T+3B beats 6T on 95% of the 20 seed splits (mean +0.0022); 12-model T+B 0.8423 vs 6T 0.8386, NLL 0.489 vs 0.510.
HP6 weight 0.35 unchanged (no new weight search). Usage: s8combine.py 42 [43 44]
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
S7 = prior.RUN / "final_s_next7_20261130"; OUT = prior.RUN / "final_cnb_20261130"; SEL = prior.RUN / "final_selective_rgb_20261129"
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
seeds = [int(a) for a in sys.argv[1:]]
base = np.mean([checked_probs(OUT / f"d2_s{s}_probabilities.csv", ids) for s in seeds], 0)
p = .35 * hp_rgb + .65 * (.5 * tiny + .5 * base)
s7 = checked_probs(S7 / "S-next-7/probabilities.csv", ids)
C.check(np.abs(.35 * hp_rgb + .65 * tiny - s7).max() < 1e-6, "S-next-7 reproduction")
q = OUT / ("S-next-8_cnb" + "-".join(map(str, seeds))); q.mkdir(exist_ok=True)
pd.DataFrame(p, columns=C.PC).assign(id=ids)[["id", *C.PC]].to_csv(q / "probabilities.csv", index=False)
pd.DataFrame({"id": ids, "label": p.argmax(1)}).to_csv(q / "submission.csv", index=False)
v = validate(q / "submission.csv", q / "probabilities.csv"); C.write(q / "validation.json", v)
cnb_only = .35 * hp_rgb + .65 * base
info = dict(weights=[.35, .65 * .5, .65 * .5], members=["HP6_rgb", "mean ConvNeXt-T s42-46", f"mean ConvNeXt-B s{seeds}"], **v,
            changed_vs_snext7=int((s7.argmax(1) != p.argmax(1)).sum()), cnb_only_changed_vs_snext7=int((s7.argmax(1) != cnb_only.argmax(1)).sum()),
            class_counts=np.bincount(p.argmax(1), minlength=10).tolist())
C.write(q / "provenance.json", info); print(json.dumps(info, indent=1))
