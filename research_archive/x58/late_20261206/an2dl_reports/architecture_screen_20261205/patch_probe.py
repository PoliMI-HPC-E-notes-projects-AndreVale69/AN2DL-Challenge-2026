"""Fixed low-rank second-order patch readout, compared with a first-order readout."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import normalize

runs = Path.home() / "AN2DL-X58/outputs/runs/x58/overnight_20261203"
portfolio = Path(os.environ.get("PORTFOLIO", Path(__file__).parent / "inputs"))
os.environ["OVN_KO"] = str(portfolio / "members")
sys.path.insert(0, str(runs))
from common import Ref, load_dir

ref = Ref()
hp = Path.home() / "hp_port/outputs/runs/hp"
prefix = Path.home() / "tmp/hp6-diagnostic-20261127/outputs/runs/hp/wave4/prefix_base_blocks6_224_c4"
prefix_meta = json.loads((prefix / "metadata.json").read_text())
assert prefix_meta["prefix_blocks"] == 6 and prefix_meta["views"] == [0,90,180,270]
cache_ids = pd.read_csv(prefix / "ids.csv").set_index("id")
assert cache_ids.index.is_unique
assert cache_ids.loc[ref.ids, ["label","fold"]].equals(ref.meta[["label","fold"]])
tokens = np.load(prefix / "prefix.npy", mmap_mode="r")
assert list(tokens.shape) == prefix_meta["shape"]
positions = cache_ids.index.get_indexer(ref.ids)
project = np.linalg.qr(np.random.default_rng(42).standard_normal((768,32)))[0].astype(np.float32)
tri = np.triu_indices(32)
means, covariances = [], []
for indices in np.array_split(positions, 128):
    z = tokens[indices, :, 1:, :] @ project
    mu = z.mean(2)
    centered = z - mu[:,:,None,:]
    cov = (centered.swapaxes(2,3) @ centered / (z.shape[2]-1)).mean(1)
    upper = cov[:,tri[0],tri[1]]
    means.append(mu.mean(1))
    covariances.append(np.sign(upper) * np.sqrt(abs(upper)))
means = normalize(np.vstack(means))
covariances = normalize(np.vstack(covariances))
ctl_parts = []
for seed in (42,43,44):
    t = load_dir(portfolio / "out" / f"ctl_s{seed}").loc[ref.ids]
    assert t[ref.meta.columns].equals(ref.meta)
    ctl_parts.append(ref.arr(t))
ctl = np.mean(ctl_parts,axis=0)
base = ref.blend(h=(ctl+ref.h)/2)
reads = {k:np.full(base.shape,np.nan) for k in ("cls_only","first_order","with_covariance")}
for f in (1,2,3,4):
    dev = hp / f"x58_hp6_fold_test_20261201/fold{f}"
    dev_ids = pd.Index(pd.read_csv(dev/"dev_ids.csv").id)
    assert dev_ids.is_unique and set(dev_ids)==set(ref.ids)
    ix = dev_ids.get_indexer(ref.ids)
    cls = normalize(np.load(dev/"dev_feats.npy")[ix].astype(np.float32))
    va = ref.fold == f
    tr = ~va
    membership = hp / f"wave5/train/six_block/fold{f}"
    assert set(pd.read_csv(membership/"training_membership.csv").id) == set(ref.ids[tr])
    assert set(pd.read_csv(membership/"evaluation_membership.csv").id) == set(ref.ids[va])
    assert set(ref.grp[tr]).isdisjoint(ref.grp[va])
    assert np.allclose(np.load(dev/"dev_probs.npy")[ix][va],ref.h[va],atol=2e-5)
    for name in reads:
        blocks = [cls]
        if name != "cls_only":
            blocks.append(means)
        if name == "with_covariance":
            blocks.append(covariances)
        feat = np.column_stack(blocks)
        model = LogisticRegression(C=10, max_iter=500)
        model.fit(feat[tr],ref.y[tr])
        assert model.n_iter_.max()<500 and np.array_equal(model.classes_,np.arange(10))
        reads[name][va] = model.predict_proba(feat[va])
def describe(name, p, q):
    left,right=p.argmax(1),q.argmax(1)
    delta=lambda i: f1_score(ref.y[i],left[i],average="weighted")-f1_score(ref.y[i],right[i],average="weighted")
    score=f1_score(ref.y,left,average="weighted")
    fixes=sum((left==ref.y)&(right!=ref.y))
    harms=sum((left!=ref.y)&(right==ref.y))
    print(name, f"wF1 {score:.6f}, delta {delta(slice(None)):+.6f}, fixed/broken {fixes}/{harms}", "delta per fold", [float(round(delta(ref.fold==f),5)) for f in (1,2,3,4)])
blends={}
for name,p in reads.items():
    assert np.isfinite(p).all()
    describe(name+" standalone vs HP6",p,ref.h)
    blends[name]=base+.175*(p-ref.h)
    describe(name+" in 13b vs deployed",blends[name],base)
describe("covariance vs matched first order, standalone",reads["with_covariance"],reads["first_order"])
describe("covariance vs matched first order, in 13b",blends["with_covariance"],blends["first_order"])

describe("first order vs CLS-only refit, in 13b",blends["first_order"],blends["cls_only"])
