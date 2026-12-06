"""Wave 6 submission builder (2026-12-06). Rebuilds deployed 13b exactly from member test probabilities, then swaps ONE slot with the
fold-model ensemble of a new model, exactly as in its strict-OOF evaluation:
  13b    = .35*(HP6 + TPUctl[s42-44, 12 fold models])/2 + .65*(LP[s42-44] + B[s42-43] + L[s42-44])/3
  ctl    : TPUctl bag -> X                (SigLIP / MaxViT trials)
  lpbag  : LP bag (3 seeds) -> mean of X  (DMS 3-seed bag; exploratory)
  lp42   : LP s42 inside the LP bag -> X  (LP-aux, DMS s42)
X = mean over given run dirs of test_fold{1..4}.npy (rows in <run_dir>/../test_ids.csv order, i.e. frozen test_rgb_order.csv).
Usage: combine_w6.py TAG {ctl|lpbag|lp42} RUN_DIR [RUN_DIR ...]
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
PC = [f"p{i}" for i in range(10)]
B = Path.home() / "university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/dell/wave11_foundation_optimization_20261128"
K = Path.home() / "an2dl_overnight_20261203"
ids = pd.read_csv(Path.home() / "hp6dell/data/sample_submission.csv").id
RO = pd.read_csv(Path.home() / "hp6dell/inputs/test_rgb_order.csv").id


def probs(p):
    t = pd.read_csv(p).set_index("id").loc[ids, PC].to_numpy(np.float64)
    assert t.shape == (14736, 10) and np.isfinite(t).all() and np.allclose(t.sum(1), 1, atol=1e-3), p
    return t


def foldens(rd):
    rd = Path(rd); tid = pd.read_csv(rd.parent / "test_ids.csv").id if (rd.parent / "test_ids.csv").exists() else RO
    assert (tid.values == RO.values).all()
    t = np.mean([np.load(rd / f"test_fold{f}.npy").astype(np.float64) for f in (1, 2, 3, 4)], 0)
    t = pd.DataFrame(t, index=tid).loc[ids].to_numpy(); assert t.shape == (14736, 10) and np.allclose(t.sum(1), 1, atol=1e-3), rd
    return t


hp6 = probs(B / "final_s_next7_20261130/hp6_rgb_probabilities.csv")
lps = {s: probs(B / f"final_lp_20261201/d2_s{s}_probabilities.csv") for s in (42, 43, 44)}
cb = np.mean([probs(B / f"final_cnb_20261130/d2_s{s}_probabilities.csv") for s in (42, 43)], 0)
cl = np.mean([probs(B / f"final_cnl_20261130/d2_s{s}_probabilities.csv") for s in (42, 43, 44)], 0)
tid = pd.read_csv(K / "score/kaggle/dl_k21/out/test_ids.csv").id
tpu = np.mean([pd.DataFrame(np.load(K / f"score/kaggle/dl_k21/out/ctl_s{s}/test_fold{f}.npy").astype(np.float64), index=tid).loc[ids].to_numpy()
               for s in (42, 43, 44) for f in (1, 2, 3, 4)], 0)


def blend(ctl, lp): return .35 * (hp6 + ctl) / 2 + .65 * (lp + cb + cl) / 3


p13b = blend(tpu, np.mean(list(lps.values()), 0))
ref = probs(K / "k21dell/submit/S-next-13_k21ctl42-43-44_tpu_b/probabilities.csv"); err = np.abs(p13b - ref).max()
print("13b rebuild max abs err", err); assert err < 1e-5
tag, mode, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
X = np.mean([foldens(d) for d in dirs], 0)
if mode == "ctl": p = blend(X, np.mean(list(lps.values()), 0))
elif mode == "lpbag": p = blend(tpu, X)
elif mode == "lp42": p = blend(tpu, np.mean([X, lps[43], lps[44]], 0))
else: raise SystemExit("mode")
q = Path.home() / "an2dl_dms/submit" / tag; q.mkdir(parents=True, exist_ok=True)
pd.DataFrame(p, columns=PC).assign(id=ids)[["id", *PC]].to_csv(q / "probabilities.csv", index=False)
sub = pd.DataFrame({"id": ids, "label": p.argmax(1)}); sub.to_csv(q / f"{tag}.csv", index=False)
info = dict(tag=tag, mode=mode, run_dirs=dirs, n=len(sub), changed_vs_13b=int((p.argmax(1) != p13b.argmax(1)).sum()),
            new_model_alone_agree_13b=float((X.argmax(1) == p13b.argmax(1)).mean()),
            class_counts=np.bincount(p.argmax(1), minlength=10).tolist(), class_counts_13b=np.bincount(p13b.argmax(1), minlength=10).tolist())
json.dump(info, open(q / "provenance.json", "w"), indent=1); print(json.dumps(info)); print("OUT", q / f"{tag}.csv")
