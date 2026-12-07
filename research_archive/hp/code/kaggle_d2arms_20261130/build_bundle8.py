"""bundle8 for k18 (Astra 6.2 high #5/#6 soft-label ensemble-teacher student).
For seed s in (42, 43) and strict outer fold f in 1-4: teacher = equal mean of
  HP6 fold-f checkpoint test probabilities (X58 hp_x58_hp6_fold_test, 4 rotations, RGB-order corrected)  and
  k16 'lpt' seed-s fold-f test probabilities (log-polar ConvNeXt-T trained on folds != f, 4 views, same RGB correction).
Neither teacher saw fold-f labels. The 7 verified dev->test copies are masked for every fold.
Keep max prob >= .80; soft target q = normalize(p ** (1 / 1.5)). Saves idx (row in bundle7 order) and q per (seed, fold).
Usage: build_bundle8.py <x58 dir> <k16 dir> <out dir>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

X, K, O = map(Path, sys.argv[1:4]); O.mkdir(parents=True, exist_ok=True)
ids = pd.read_csv(K / "test_ids.csv").id.tolist(); assert len(ids) == 14736
DUP = {f"test_{n}" for n in ("00753", "01502", "13619", "13366", "03484", "10439", "01385")}; dup = np.array([i in DUP for i in ids]); assert dup.sum() == 7
T, info = 1.5, {}
for f in (1, 2, 3, 4):
    hx = pd.read_csv(X / f"fold{f}/test_ids.csv").id.tolist(); assert hx == ids, "id order"
    H = np.load(X / f"fold{f}/test_probs.npy").astype(np.float64); assert H.shape == (14736, 10) and np.allclose(H.sum(1), 1, atol=1e-3)
    for s in (42, 43):
        L = np.load(K / f"lpt_s{s}/test_fold{f}.npy").astype(np.float64); assert L.shape == (14736, 10)
        P = (H / H.sum(1, keepdims=True) + L / L.sum(1, keepdims=True)) / 2
        keep = np.flatnonzero((P.max(1) >= .80) & ~dup)
        q = P[keep] ** (1 / T); q /= q.sum(1, keepdims=True)
        np.savez_compressed(O / f"soft_s{s}_f{f}.npz", idx=keep.astype(np.int32), q=q.astype(np.float32))
        info[f"s{s}_f{f}"] = dict(kept=int(len(keep)), per_class=np.bincount(P[keep].argmax(1), minlength=10).tolist(),
                                  agree_hp6_lpt=round(float((H.argmax(1) == L.argmax(1)).mean()), 4))
json.dump(dict(T=T, threshold=.80, masked_dups=sorted(DUP), stats=info), open(O / "BUNDLE8_INFO.json", "w"), indent=1)
print(json.dumps(info))
