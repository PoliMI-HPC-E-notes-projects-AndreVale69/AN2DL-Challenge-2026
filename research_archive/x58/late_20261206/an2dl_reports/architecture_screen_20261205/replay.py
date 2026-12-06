"""Replay a fixed 10% addition to S-next-13b using saved grouped OOF predictions."""
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

runs = Path.home() / "AN2DL-X58/outputs/runs/x58/overnight_20261203"
portfolio = Path(os.environ.get("PORTFOLIO", Path(__file__).parent / "inputs"))
os.environ["OVN_KO"] = str(portfolio / "members")
sys.path.insert(0, str(runs))
from common import Ref, load_dir, PC

ref = Ref()
y = ref.y
def bag(directory, arm):
    probs = []
    for seed in (42, 43, 44):
        table = load_dir(directory / f"{arm}_s{seed}").loc[ref.ids]
        assert table[ref.meta.columns].equals(ref.meta)
        arr = table[PC].to_numpy()
        assert np.isfinite(arr).all() and (arr >= 0).all() and np.allclose(arr.sum(1), 1, atol=.001)
        probs.append(arr)
    return np.mean(probs, axis=0)

def f1(labels, preds):
    counts = np.bincount(labels*10+preds, minlength=100).reshape(10,10)
    support = counts.sum(axis=1)
    return np.sum(2 * support * counts.diagonal() / np.maximum(support + counts.sum(axis=0),1)) / labels.size

ctl = bag(portfolio / "out", "ctl")
base = ref.blend(h=(ctl + ref.h)/2)
pred = base.argmax(1)
bad = pred != y
families = np.stack([ref.h, ctl, np.mean(list(ref.lps.values()),axis=0), ref.b, ref.l])
votes = families.argmax(2)
everyone_wrong = (votes != y).all(0) & bad
unanimous_wrong = (votes == votes[0]).all(0) & bad
gap = base.max(1) - base[np.arange(y.size), y]
initial = f1(y,pred)
assert y.size == 2104 and np.isclose(initial,.8519587465) and np.unique(ref.grp).size == 2097
print(f"13b grouped OOF weighted F1 {initial:.8f}, errors {bad.sum()}, all five wrong {everyone_wrong.sum()}, unanimous wrong {unanimous_wrong.sum()}.")
print("True-class support and errors", [(int((y==c).sum()), int(((y==c)&bad).sum())) for c in range(10)])
print("Confusion matrix", confusion_matrix(y,pred),sep="\n")
print("Wrong images mathematically reachable with perfect new member at 10% share:", int((bad & (gap<1/9)).sum()))
print("Among original errors, true label ranks", np.bincount((base>base[np.arange(y.size),y,None]).sum(1)[bad]+1, minlength=11)[1:])
for name,path in [('swint',runs/'kaggle/dl_k5/out'),('clipb32',runs/'kaggle/dl_k5/out'),('vits',runs/'kaggle/dl_k4/out'),('lpl',portfolio/'k14/out')]:
    p=bag(path,name)
    guess=p.argmax(1)
    mix=(.90*base+.10*p).argmax(1)
    fixed=(mix==y)&bad
    broken=(mix!=y)&~bad
    delta=lambda i: f1(y[i],mix[i])-f1(y[i],pred[i])
    ds=np.array([delta(i) for i in ref.boots])
    print(f"{name}: standalone {f1(y,guess):.5f}, base errors recovered {sum(bad&(guess==y))}, all-five-wrong recovered {sum(everyone_wrong&(guess==y))}, fixed/broken {fixed.sum()}/{broken.sum()}, blended delta {f1(y,mix)-initial:+.5f}, fold deltas {[round(delta(ref.fold==f),5) for f in (1,2,3,4)]}, bootstrap 95% {np.round(np.quantile(ds,[.025,.975]),5)}")
perfect = np.eye(10)[y]
for name, probs in (("oracle at 10% addition", .90*base+.10*perfect),
                    ("oracle replacing ctl at 17.5%", base+.175*(perfect-ctl))):
    guess = probs.argmax(1)
    print(name, "corrected validation errors", int(sum(bad & (guess==y))), "weighted F1", round(f1(y,guess),8))
