"""Fold-wise (out-of-fold) GB six-order posteriors for every replay variant of the 2,104 strict images.
For fold f the detector is fitted on the other three strict folds only (label-free synthetic order targets; same
augmentation and hyper-parameters as detector_test_diff.py). Output gb_post_oof.npz: ids, fold, post (6 variants, n, 6)."""
import sys
import numpy as np, pandas as pd
from PIL import Image
from joblib import Parallel, delayed
sys.path.insert(0, "/home/andre/an2dl_replay"); import replay_common as RC
from sklearn.ensemble import HistGradientBoostingClassifier
ROOT = "/home/andre/AN2DL-HP-foundation/data"
W5 = "/home/andre/AN2DL-HP-foundation/outputs/runs/hp/wave5/train/six_block"
d = pd.concat([pd.read_csv(f"{W5}/fold{f}/probabilities.csv")[["id", "fold"]] for f in (1, 2, 3, 4)]).reset_index(drop=True)
ids = d.id.tolist(); assert len(ids) == 2104


def load(p):
    with Image.open(p) as im: return np.asarray(im.convert("RGB"))


def aug_spec(id_, k):
    r = np.random.default_rng(RC.seed_of(id_, f"detaug{k}", prefix="det")); s = []
    if r.random() < 0.5: s.append(('gamma', float(np.exp(r.uniform(np.log(0.5), np.log(2.0))))))
    if r.random() < 0.4: s.append(('blur', float(r.uniform(0.5, 1.5))))
    if r.random() < 0.3: s.append(('saturation', float(np.exp(r.uniform(np.log(0.5), np.log(2.0))))))
    return s


def feats(id_):
    a = load(f"{ROOT}/train/{id_}.png"); X = []
    for k, o in enumerate(RC.ORDERS):
        for rep in range(2):
            X.append(RC.features(RC.apply(RC.permute(a, o), aug_spec(id_, 2 * k + rep)) if rep else RC.permute(a, o)))
    E = np.array([RC.features(RC.variant(a, id_, v)) for v in RC.VARIANTS])
    return np.array(X), E


R = Parallel(n_jobs=3)(delayed(feats)(i) for i in ids)
TR = np.stack([r[0] for r in R]); EV = np.stack([r[1] for r in R])  # (n,12,27), (n,6,27)
post = np.zeros((6, len(ids), 6), np.float32)
for f in (1, 2, 3, 4):
    tr = (d.fold != f).to_numpy(); te = ~tr
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=.1, random_state=0).fit(
        TR[tr].reshape(-1, TR.shape[-1]), np.tile(np.repeat(np.arange(6), 2), tr.sum()))
    for vi in range(6): post[vi, te] = gb.predict_proba(EV[te, vi])
    print("fold", f, flush=True)
np.savez_compressed("/home/andre/an2dl_replay/gb_post_oof.npz", ids=np.array(ids), fold=d.fold.to_numpy(), post=post)
k = post.argmax(-1); fl = (post.max(-1) >= .8) & (k != 0)
print("flag rate per variant", dict(zip(RC.VARIANTS, fl.mean(1).round(3))))
