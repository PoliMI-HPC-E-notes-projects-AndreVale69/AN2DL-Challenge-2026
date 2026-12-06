"""Fixed exploratory H5 screen. No tuning, fitting, or test predictions.
For each fold, the frozen HP6 embeddings of gallery and queries come from that
fold's single checkpoint. Each candidate class gets its three nearest distinct
training families by cosine similarity. Multiply 13b by their mean exp(sim/.07).
"""
from pathlib import Path
import sys
import os
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.preprocessing import normalize
from sklearn.metrics import f1_score

inputs = Path(__file__).resolve().parent.parent / 'architecture_screen_20261205/inputs'
hp = Path.home() / "hp_port/outputs/runs/hp"
os.environ["OVN_KO"] = str(inputs / "members")
sys.path.insert(0,str(Path.home() / "AN2DL-X58/outputs/runs/x58/overnight_20261203"))
from common import Ref, load_dir

ref = Ref()
y = ref.y
def read_ctl(seed):
    data = load_dir(inputs / 'out' / f'ctl_s{seed}')
    assert set(data.index)==set(ref.ids) and data.loc[ref.ids,ref.meta.columns].equals(ref.meta)
    return ref.arr(data)

ctl = np.mean([read_ctl(s) for s in (42,43,44)],axis=0)
base = ref.blend(h=(ctl+ref.h)/2)
assert np.allclose(base.sum(1),1,atol=.001)
top = np.argsort(-base,axis=1)[:,:3]
original = top[:,0]
n = len(y)
assert n==2104 and np.unique(ref.grp).size==2097
assert np.isclose(f1_score(y,original,average="weighted"),.8519587465)
row = np.arange(n)
wrong = original!=y
recoverable = wrong & (top==y[:,None]).any(1)
print('13b top 1/2/3 rank counts:',(top==y[:,None]).sum(0), 'below top 3:', sum(wrong & ~recoverable))
ratio = base[row,original]/np.maximum(base[row,y],1.e-12)
print('Odds needed to overtake 13b, conditional on ranked 2nd or 3rd. Quartiles:',np.quantile(ratio[recoverable],[.25,.5,.75]).round(3))
print('Correctable by perfect relative evidence <2x, <5x, <10x:',[int(sum(recoverable & (ratio<r))) for r in (2,5,10)])
gap=base[row,original]-base[row,top[:,1]]
for lo,hi in zip([0,.1,.25,.5],[.1,.25,.5,1.01]):
    inside=(gap>=lo)&(gap<hi)
    print('Gap interval',lo,hi, 'n',sum(inside),'correct',sum(inside&~wrong),'rank 2',sum(inside&(top[:,1]==y)),'rank 3',sum(inside&(top[:,2]==y)),'below top3',sum(inside&wrong&~recoverable))

memory = np.full_like(base,np.nan)
for f in range(1,5):
    val=ref.fold==f
    train=~val
    cache=hp/f'x58_hp6_fold_test_20261201/fold{f}'
    ids=pd.Index(pd.read_csv(cache/'dev_ids.csv').id)
    assert ids.is_unique and set(ids)==set(ref.ids)
    ix=ids.get_indexer(ref.ids)
    features=normalize(np.load(cache/'dev_feats.npy')[ix].astype(np.float32))
    meta=hp/f'wave5/train/six_block/fold{f}'
    assert set(pd.read_csv(meta/'training_membership.csv').id)==set(ref.ids[train])
    assert set(pd.read_csv(meta/'evaluation_membership.csv').id)==set(ref.ids[val])
    assert set(ref.grp[train]).isdisjoint(ref.grp[val])
    assert np.allclose(np.load(cache/'dev_probs.npy')[ix][val],ref.h[val],atol=2e-5)
    for c in range(10):
        members=train & (y==c)
        group=ref.grp[members]
        sim=features[val] @ features[members].T
        # Keep only the closest image per family for this query and class.
        families, counts=np.unique(group,return_counts=True)
        for g in families[counts>1]:
            idx=np.flatnonzero(group==g)
            sim[:,idx[0]]=sim[:,idx].max(axis=1)
            sim[:,idx[1:]]=-np.inf
        assert len(families)>=3
        nn=np.partition(sim,-3,axis=1)[:,-3:]
        memory[val,c]=logsumexp(nn/.07,axis=1)-np.log(3)

assert np.isfinite(memory).all()
def choose(scores):
    return top[row,np.take_along_axis(scores,top,axis=1).argmax(1)]
pred=choose(np.log(np.maximum(base,1.e-12))+memory)
pure=choose(memory)
def wf(labels,p):
    c=np.bincount(labels*10+p,minlength=100).reshape(10,10)
    count=c.sum(1)
    return (2*count*np.diag(c)/np.maximum(count+c.sum(0),1)).sum()/len(labels)
def evaluate(name,p):
    fixed=(p==y)&wrong
    broken=(p!=y)&~wrong
    delta=lambda i: wf(y[i],p[i])-wf(y[i],original[i])
    boot=np.array([delta(i) for i in ref.boots])
    assert np.isclose(wf(y,p),f1_score(y,p,average='weighted'))
    print(name,'weighted F1 %.6f, delta %+.6f'%(wf(y,p),delta(row)),
          'changed',sum(p!=original),'fixed',sum(fixed),'broken',sum(broken),
          'fixed from rank 2/3',[(int(sum(fixed&(top[:,k]==y)))) for k in (1,2)])
    print('Fold deltas',np.array([delta(ref.fold==f) for f in (1,2,3,4)]).round(6),
          '95% paired bootstrap',np.quantile(boot,[.025,.975]).round(6),'positive fraction',np.mean(boot>0))
evaluate('H5, 13b times three-family memory',pred)
evaluate('Memory alone restricted to 13b top 3 (diagnostic)',pure)
print('Potentially correctable by top-3 reranking, by original confusion:',
      {str((a,b)):int(sum(recoverable & (original==a) & (y==b))) for a,b in [(0,7),(7,0),(6,7),(7,6)]})
