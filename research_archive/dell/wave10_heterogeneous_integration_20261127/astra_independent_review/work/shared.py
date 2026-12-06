from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss, roc_auc_score, average_precision_score

W=Path(__file__).resolve().parent
I=W.parent/'inputs'
HP=I/'hp/wave5_final'
D=I/'dell/wave9_predictions'
X=I/'x58/wave5_final'
M=I/'manifest/strict_development.csv'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(M)=='2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8'
m=pd.read_csv(M).set_index('id',verify_integrity=True)
y=m.label.to_numpy()
fold=m.fold.to_numpy()
assert len(m)==2104 and set(fold)=={1,2,3,4} and m.groupby('group').fold.nunique().max()==1
pc=[f'p{i}' for i in range(10)]
inventory=[]
def record(path,scope):
    inventory.append(dict(path=str(path.relative_to(I)),sha256=sha(path),scope=scope))
def read(path, subset=m):
    record(path,f'{len(subset)} development rows')
    a=pd.read_csv(path).set_index('id',verify_integrity=True)
    assert set(a.index)==set(subset.index),path
    a=a.loc[subset.index]
    assert np.array_equal(a[['label','fold']],subset[['label','fold']]),path
    assert np.array_equal(a.get('safety_guard',a.group),subset.group),path
    p=a[pc].to_numpy()
    assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all() and np.allclose(p.sum(1),1,atol=2e-6)
    return p/p.sum(1,keepdims=True)
def save(name,rows):
    pd.DataFrame(rows).to_csv(W/(name+'.csv'),index=False)
def metric(y,p):
    pred=p.argmax(1)
    conf=p.max(1)
    correct=pred==y
    bins=np.minimum((conf*10).astype(int),9)
    return dict(weighted=f1_score(y,pred,average='weighted'),macro=f1_score(y,pred,average='macro'),acc=correct.mean(),nll=log_loss(y,p,labels=range(10)),brier=np.square(p-np.eye(10)[y]).sum(1).mean(),ece=sum(abs((conf[bins==b]-correct[bins==b]).sum()) for b in range(10))/len(y))
def core():
    ps={k:read(HP/'oof'/d/'probabilities.csv') for k,d in [('H4','hp4_control'),('R','hp4_cls_radial'),('H','six_block')]}
    ps['X']=read(X/'metrics/baseline_oof/baseline_identity.csv')
    for policy,ab in [('none','N'),('perm','D')]:
        for seed,d in [(42,'primary'),(43,'seed43'),(44,'seed44')]:
            ps[f'{ab}{seed}']=read(D/f'{d}_oof_{policy}/clean_d4.csv')
        ps[ab]=read(D/f'{policy}_complete_seed_mean/clean_d4.csv')
        assert np.allclose(ps[ab],np.mean([ps[f'{ab}{s}'] for s in [42,43,44]],axis=0),atol=1e-6)
    return ps
