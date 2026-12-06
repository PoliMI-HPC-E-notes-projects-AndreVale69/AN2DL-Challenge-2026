"""Out-of-fold test of a photometric-augmented six-order RGB detector (label-free; class labels never used).
For each strict fold f: fit StandardScaler+LogisticRegression on features of images from the other strict folds, each
under all 6 orders x a random photometric draw (gamma/blur/saturation, family = mixture_A's, seeds disjoint from the
replay); evaluate on fold-f replay variants (mixA, mixT, perm, gamma) vs the frozen deployed detector.
Fold 0 is never read."""
import sys, glob, hashlib, json
import numpy as np, pandas as pd
from PIL import Image
from joblib import Parallel, delayed
sys.path.insert(0, "/home/andre/an2dl_regen/replay")
src = open("/home/andre/an2dl_regen/replay/common_cnn.py").read()
ns = {"PERMUTATION_MODEL_JSON": open("/home/andre/an2dl_regen/replay/permutation_model.json").read()}; exec(src, ns)
IMG = "/home/andre/AN2DL-Challenge-2026/data/train"
d = pd.concat([pd.read_csv(f)[["id", "fold"]] for f in sorted(glob.glob("/home/andre/an2dl_regen/dl_cnb/out/cnb_s42/fold*.csv"))])
assert len(d) == 2104 and set(d.fold) == {1, 2, 3, 4}


def load(i):
    with Image.open(f"{IMG}/{i}.png") as im: return np.asarray(im.convert("RGB"))


def aug_spec(id_, k):
    r = np.random.default_rng(ns["seed_of"](id_, f"detaug{k}", prefix="det")); s = []
    if r.random() < 0.5: s.append(('gamma', float(np.exp(r.uniform(np.log(0.5), np.log(2.0))))))
    if r.random() < 0.4: s.append(('blur', float(r.uniform(0.5, 1.5))))
    if r.random() < 0.3: s.append(('saturation', float(np.exp(r.uniform(np.log(0.5), np.log(2.0))))))
    return s


def train_feats(id_):
    a = load(id_); X = []
    for k, o in enumerate(ns["ORDERS"]):
        for rep in range(2):
            img = ns["apply"](ns["permute"](a, o), aug_spec(id_, 2 * k + rep)) if rep else ns["permute"](a, o)
            X.append(ns["features"](img))
    return np.array(X)


def eval_feats(id_):
    a = load(id_); out = {}
    for v in ("perm", "gamma", "blur", "mixA", "mixT", "clean"):
        s = ns["spec"](id_, v); out[v] = (ns["features"](ns["apply"](a, s)), next((p for n, p in s if n == "permute"), "RGB"))
    return out


ids = d.id.tolist()
TR = dict(zip(ids, Parallel(n_jobs=10)(delayed(train_feats)(i) for i in ids)))
EV = dict(zip(ids, Parallel(n_jobs=10)(delayed(eval_feats)(i) for i in ids)))
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
frozen = ns["Posterior"]()
res = {}
for f in (1, 2, 3, 4):
    tr = d[d.fold != f].id; te = d[d.fold == f].id
    X = np.concatenate([TR[i] for i in tr]); y = np.tile(np.repeat(np.arange(6), 2), len(tr))
    sc = StandardScaler().fit(X); lr = LogisticRegression(C=1., max_iter=2000).fit(sc.transform(X), y)
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=.1, random_state=0).fit(X, y)
    for v in ("clean", "perm", "gamma", "blur", "mixA", "mixT"):
        F = np.array([EV[i][v][0] for i in te]); truth = np.array([EV[i][v][1] for i in te])
        for name, P in (("frozen", None), ("aug_lr", lr.predict_proba(sc.transform(F))), ("aug_gb", gb.predict_proba(F))):
            if name == "frozen":
                z = ((F - frozen.mean) / frozen.scale) @ frozen.coef.T + frozen.b; z = np.exp(z - z.max(1, keepdims=True)); P = z / z.sum(1, keepdims=True)
            k = P.argmax(1); fl = (P.max(1) >= .8) & (k != 0); det = np.where(fl, np.array(ns["ORDERS"])[k], "RGB")
            r = res.setdefault((v, name), [0, 0, 0, 0])
            pm = truth != "RGB"; r[0] += (det == truth)[pm].sum(); r[1] += pm.sum(); r[2] += fl[~pm].sum(); r[3] += (~pm).sum()
    print("fold", f, "done", flush=True)
print("detector  variant  correct-on-permuted  false-flag-on-unpermuted")
for (v, name), r in sorted(res.items()):
    print(f"{name:7s} {v:6s} {r[0]}/{r[1]} = {r[0]/max(r[1],1):.3f}   {r[2]}/{r[3]} = {r[2]/max(r[3],1):.3f}")
