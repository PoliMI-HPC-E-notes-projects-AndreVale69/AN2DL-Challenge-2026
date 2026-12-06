"""Fit the photometric-augmented GB six-order detector on all 2,104 strict development images (fold 0 never read; label-free:
targets are synthetic channel orders), save it, and count real-test images where its decision differs from the frozen
deployed detector. No class labels, no test fitting."""
import sys, glob, pickle
import numpy as np, pandas as pd
from PIL import Image
from joblib import Parallel, delayed
sys.path.insert(0, "/home/andre/an2dl_replay"); import replay_common as RC
from sklearn.ensemble import HistGradientBoostingClassifier
ROOT = "/home/andre/AN2DL-HP-foundation/data"
W5 = "/home/andre/AN2DL-HP-foundation/outputs/runs/hp/wave5/train/six_block"
ids = pd.concat([pd.read_csv(f"{W5}/fold{f}/probabilities.csv")[["id"]] for f in (1, 2, 3, 4)]).id.tolist(); assert len(ids) == 2104


def load(p):
    with Image.open(p) as im: return np.asarray(im.convert("RGB"))


def aug_spec(id_, k):
    r = np.random.default_rng(RC.seed_of(id_, f"detaug{k}", prefix="det")); s = []
    if r.random() < 0.5: s.append(('gamma', float(np.exp(r.uniform(np.log(0.5), np.log(2.0))))))
    if r.random() < 0.4: s.append(('blur', float(r.uniform(0.5, 1.5))))
    if r.random() < 0.3: s.append(('saturation', float(np.exp(r.uniform(np.log(0.5), np.log(2.0))))))
    return s


def train_feats(id_):
    a = load(f"{ROOT}/train/{id_}.png"); X = []
    for k, o in enumerate(RC.ORDERS):
        for rep in range(2):
            img = RC.apply(RC.permute(a, o), aug_spec(id_, 2 * k + rep)) if rep else RC.permute(a, o)
            X.append(RC.features(img))
    return np.array(X)


X = np.concatenate(Parallel(n_jobs=3)(delayed(train_feats)(i) for i in ids)); y = np.tile(np.repeat(np.arange(6), 2), len(ids))
gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=.1, random_state=0).fit(X, y)
pickle.dump(gb, open("/home/andre/an2dl_replay/detector_gb.pkl", "wb"))
test = pd.read_csv(f"{ROOT}/sample_submission.csv").id.tolist()
FT = np.array(Parallel(n_jobs=3)(delayed(lambda i: RC.features(load(f"{ROOT}/test/{i}.png")))(i) for i in test))
fr = RC.Posterior("/home/andre/an2dl_replay/permutation_model.json")
z = ((FT - fr.mean) / fr.scale) @ fr.coef.T + fr.b; z = np.exp(z - z.max(1, keepdims=True)); P0 = z / z.sum(1, keepdims=True)
P1 = gb.predict_proba(FT)
def dec(P): k = P.argmax(1); return np.where((P.max(1) >= .8) & (k != 0), k, 0)
d0, d1 = dec(P0), dec(P1)
print("test n", len(test), "frozen flagged", (d0 > 0).sum(), "GB flagged", (d1 > 0).sum(), "decisions differ", (d0 != d1).sum(),
      "newly flagged", ((d0 == 0) & (d1 > 0)).sum(), "unflagged", ((d0 > 0) & (d1 == 0)).sum(), "order changed", ((d0 > 0) & (d1 > 0) & (d0 != d1)).sum())
print("order counts frozen", np.bincount(d0, minlength=6), "GB", np.bincount(d1, minlength=6))
np.savez_compressed("/home/andre/an2dl_replay/test_detector.npz", id=np.array(test), post_frozen=P0, post_gb=P1)
