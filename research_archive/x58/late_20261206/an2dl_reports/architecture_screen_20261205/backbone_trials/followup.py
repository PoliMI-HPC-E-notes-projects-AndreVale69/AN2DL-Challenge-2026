"""Two fixed exploratory checks on the strict development folds. No tuning."""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

root = Path(__file__).resolve().parent
inputs = root.parent / "inputs"
os.environ["OVN_KO"] = str(inputs / "members")
sys.path.insert(0,str(Path.home() / "AN2DL-X58/outputs/runs/x58/overnight_20261203"))
from common import Ref, load_dir

ref = Ref()
def load(path):
    t = load_dir(path)
    assert set(t.index) == set(ref.ids) and t.loc[ref.ids,ref.meta.columns].equals(ref.meta)
    p = ref.arr(t)
    assert (p>=0).all() and np.allclose(p.sum(1),1,atol=.001)
    return p

def f1(y,p):
    c = np.bincount(y*10+p,minlength=100).reshape(10,10)
    n = c.sum(1)
    return np.sum(2*c.diagonal()*n/np.maximum(n+c.sum(0),1))/len(y)

ctl = np.mean([load(inputs/"out"/f"ctl_s{s}") for s in (42,43,44)],axis=0)
base = ref.blend(h=(ctl+ref.h)/2)
base_order = np.argsort(base,axis=1)
original,runner_up = base_order[:,-1],base_order[:,-2]
y = ref.y
assert len(y)==2104 and np.isclose(f1(y,original),0.8519587465)
def score(name,p):
    fixed = (p==y)&(original!=y)
    broken = (p!=y)&(original==y)
    def delta(i):
        return f1(y[i],p[i])-f1(y[i],original[i])
    ds = np.asarray([delta(i) for i in ref.boots])
    print(name, "F1",round(f1(y,p),6),"delta",round(delta(slice(None)),6),"fixed",sum(fixed),"broken",sum(broken),"changed",sum(p!=original),"folds",[round(float(delta(ref.fold==f)),6) for f in (1,2,3,4)],"bootstrap 95%",np.quantile(ds,[.025,.975]).round(6),"positive draws",round(float((ds>0).mean()),3))
sig = load(root/"siglip/sig_s42").argmax(1)
mx = load(root/"maxvit/mxv_s42").argmax(1)
wrong = original != y
all_wrong = wrong & np.all([p.argmax(1)!=y for p in (ref.h,ctl,ref.b,ref.l,np.mean(list(ref.lps.values()),axis=0))],axis=0)
for label, mask in [('13b errors',wrong),('all five components wrong',all_wrong)]:
    s=(sig==y)&mask
    m=(mx==y)&mask
    print(label,int(mask.sum()),"SigLIP",int(s.sum()),"MaxViT",int(m.sum()),"both",int((s&m).sum()),"either",int((s|m).sum()))
route = (sig==mx)&(sig==runner_up)
score("Both models choose 13b runner-up",np.where(route,runner_up,original))

classes = np.array([0,6,7])
eligible = np.isin(original,classes)&np.isin(runner_up,classes)
print("Specialist eligible",eligible.sum(),"original errors",sum(eligible&wrong))
hp = Path.home() / 'hp_port/outputs/runs/hp'
for mode in ('3-class specialist','10-class head control'):
    updated=base.copy()
    for f in (1,2,3,4):
        dev=hp/f'x58_hp6_fold_test_20261201/fold{f}'
        ids=pd.Index(pd.read_csv(dev/'dev_ids.csv').id)
        assert ids.is_unique and set(ids)==set(ref.ids)
        ix=ids.get_indexer(ref.ids)
        x=normalize(np.load(dev/'dev_feats.npy')[ix].astype(np.float32))
        val=ref.fold==f
        tr=~val
        meta=hp/f'wave5/train/six_block/fold{f}'
        assert set(pd.read_csv(meta/'training_membership.csv').id)==set(ref.ids[tr])
        assert set(pd.read_csv(meta/'evaluation_membership.csv').id)==set(ref.ids[val])
        assert set(ref.grp[tr]).isdisjoint(ref.grp[val])
        assert np.allclose(np.load(dev/'dev_probs.npy')[ix][val],ref.h[val],atol=2e-5)
        if mode=='3-class specialist':
            tr=tr & np.isin(y,classes)
        model=LogisticRegression(C=10,max_iter=500).fit(x[tr],y[tr])
        assert model.n_iter_.max()<500
        selection = np.ix_(val&eligible,classes)
        p=model.predict_proba(x[val&eligible])[:,np.isin(model.classes_,classes)]
        total=base[selection].sum(1,keepdims=True)
        updated[selection]=(base[selection]+total*p/p.sum(1,keepdims=True))/2
    assert np.allclose(updated.sum(1),1,atol=.001)
    score(mode,updated.argmax(1))
