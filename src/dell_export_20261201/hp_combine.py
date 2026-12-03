"""HP-side blend combiner (Dell off 2026-12-02): p = .35 HP6_rgb + .65 (mean LP + mean B + mean THIRD)/3, argmax.
THIRD = 'L' (ConvNeXt-L finals, final_cnl_20261130) or 'LPL' (log-polar ConvNeXt-L finals, final_lpl_20261201).
Same formula as Dell s10combine.py / s11combine.py; self-check: rebuilding 10c must reproduce sha 1b8b4df9.
Usage: hp_combine.py "<LP seeds>" "<B seeds>" "<THIRD seeds>" L|LPL [extra_member_csv:weight_within_LP]"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd

E = Path(__file__).resolve().parent; R = E / "outputs/runs/dell/wave11_foundation_optimization_20261128"
ids = pd.read_csv(E / "data/sample_submission.csv").id; PC = [f"p{i}" for i in range(10)]


def probs(p):
    t = pd.read_csv(p); assert list(t.id) == list(ids), p
    a = t[PC].to_numpy(np.float64); assert a.shape == (14736, 10) and np.isfinite(a).all() and np.allclose(a.sum(1), 1, atol=1e-4), p
    return a


ps, bs, ts = ([int(a) for a in x.split()] for x in sys.argv[1:4]); third = sys.argv[4]
hp = probs(R / "final_s_next7_20261130/hp6_rgb_probabilities.csv")
lp = np.mean([probs(R / f"final_lp_20261201/d2_s{s}_probabilities.csv") for s in ps], 0)
b = np.mean([probs(R / f"final_cnb_20261130/d2_s{s}_probabilities.csv") for s in bs], 0)
td = {"L": "final_cnl_20261130", "LPL": "final_lpl_20261201"}[third]
t = np.mean([probs(R / f"{td}/d2_s{s}_probabilities.csv") for s in ts], 0)
p = .35 * hp + .65 * (lp + b + t) / 3
tag = f"S-{third}_LP{'-'.join(map(str, ps))}_B{'-'.join(map(str, bs))}_{third}{'-'.join(map(str, ts))}"; q = E / "hp_submissions" / tag; q.mkdir(parents=True, exist_ok=True)
sub = pd.DataFrame({"id": ids, "label": p.argmax(1)}); sub.to_csv(q / "submission.csv", index=False)
pd.DataFrame(p, columns=PC).assign(id=ids)[["id", *PC]].to_csv(q / "probabilities.csv", index=False)
ref = pd.read_csv(R / "final_lp_20261201/S-next-10_LP42-43-44_B42-43_L42-43-44/submission.csv")
sha = hashlib.sha256(open(q / "submission.csv", "rb").read()).hexdigest()
info = dict(tag=tag, sha256=sha, changed_vs_10c=int((ref.label.to_numpy() != sub.label.to_numpy()).sum()), class_counts=np.bincount(p.argmax(1), minlength=10).tolist())
json.dump(info, open(q / "provenance.json", "w"), indent=1); print(json.dumps(info)); print("OUT", q)
