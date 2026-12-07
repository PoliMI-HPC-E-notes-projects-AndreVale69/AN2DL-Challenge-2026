"""Combine S-next-7 candidates (no upload).
  S-next-6b: 0.50*HP6_rgb + 0.50*D2(s42, selective RGB)          -- isolates the validated HP6 RGB correction
  S-next-7 : 0.35*HP6_rgb + 0.65*mean_s D2(s, selective RGB), s in 42..46  (nested-OOF weight 0.30-0.35)
D2 seed 42 (selective) is reconstructed exactly from S-next-6: p = 2*mix - HP6_raw, checked against S-next-1 on
unselected rows. Usage: combine.py 6b | 7
"""
import os, sys, json
from pathlib import Path
ROOT = Path(os.environ["WAVE10_ROOT"]).resolve()
sys.path[:0] = [str(ROOT / "src/wave11_s_next")]
import run as prior
import numpy as np, pandas as pd
from dell_wave4_contract import checked_probs
from submission_validation import validate
C, F = prior.C, prior.F
OUT = prior.RUN / "final_s_next7_20261130"; SEL = prior.RUN / "final_selective_rgb_20261129"
t = pd.read_csv(ROOT / "data/sample_submission.csv"); ids = t.id
hp_raw = checked_probs(prior.H / "inference/probabilities.csv", ids)
mix6 = checked_probs(SEL / "probabilities.csv", ids)
ordinary = checked_probs(prior.OUT / "S-next-1/probabilities.csv", ids)
with np.load(SEL / "posterior_scan.npz", allow_pickle=False) as a: post = a["posterior"]
sel = (post.max(1) >= .8) & (post.argmax(1) != 0)
d42 = 2 * mix6 - hp_raw
C.check(np.abs(d42[~sel] - ordinary[~sel]).max() < 1e-5 and d42.min() > -1e-5, "seed-42 reconstruction")
d42 = np.clip(d42, 0, None); d42 /= d42.sum(1, keepdims=True)
hp_rgb = checked_probs(OUT / "hp6_rgb_probabilities.csv", ids)
C.check(np.array_equal(hp_rgb[~sel], hp_raw[~sel]), "HP6 changed outside selection")
which = sys.argv[1]
if which == "6b":
    p, extra = .5 * hp_rgb + .5 * d42, dict(weights=[.5, .5], members=["HP6_rgb", "D2_s42_selective"])
else:
    seeds = [d42] + [checked_probs(OUT / f"d2_s{s}_probabilities.csv", ids) for s in (43, 44, 45, 46)]
    bag = np.mean(seeds, 0); p, extra = .35 * hp_rgb + .65 * bag, dict(weights=[.35, .65], members=["HP6_rgb", "mean D2_s42..46_selective"])
q = OUT / f"S-next-{which}"; q.mkdir(exist_ok=True)
pd.DataFrame(p, columns=C.PC).assign(id=ids)[["id", *C.PC]].to_csv(q / "probabilities.csv", index=False)
pd.DataFrame({"id": ids, "label": p.argmax(1)}).to_csv(q / "submission.csv", index=False)
v = validate(q / "submission.csv", q / "probabilities.csv"); C.write(q / "validation.json", v)
prev = mix6.argmax(1); now = p.argmax(1)
info = dict(**extra, **v, changed_vs_snext6=int((prev != now).sum()), changed_in_selected=int((prev != now)[sel].sum()), selected=int(sel.sum()))
C.write(q / "provenance.json", info); print(json.dumps(info, indent=1))
