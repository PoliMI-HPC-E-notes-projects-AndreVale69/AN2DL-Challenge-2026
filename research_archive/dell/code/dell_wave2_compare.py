"""Audit saved Wave 2 results and paired group-bootstrap comparisons.
No new fitting, and no reading fold 0 predictions."""
import json,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score
ROOT=Path(__file__).resolve().parents[1]; W=ROOT/'outputs/runs/dell/wave2'
def main():
    d=pd.read_csv(ROOT/'outputs/manifests/data_manifest_v1.csv')
    d=d[(d.fold==4)&~d.grey&~d.blank&(d.overlay_decision=='clean')].sort_values('id').reset_index(drop=True)
    assert len(d)==603
    pairs=[]
    base=W/'corruption_fold4_followup_seed42'
    for a,b in [('clean','verified_grey'),('clean','synthetic'),('uniform_clean','uniform_verified_grey'),('clean','group_combined'),('clean','group_verified_half')]:
        for target in ('clean','synthetic'):
            pairs.append((a+' vs '+b+' '+target,base/a/f'{target}_predictions.csv',base/b/f'{target}_predictions.csv'))
    for a,b in [('001','002'),('001','003'),('002','004'),('003','004')]:
        pairs.append((a+' vs '+b,W/f'DELL-W2-{a}_fold4_seed42_ep12/predictions.csv',W/f'DELL-W2-{b}_fold4_seed42_ep12/predictions.csv'))
    rng=np.random.default_rng(42); g=d.group.to_numpy();groups=[np.flatnonzero(g==q) for q in np.unique(g)]; y=d.label.to_numpy()
    samples=[np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))]) for _ in range(1000)]
    def read(p):
        a=pd.read_csv(p).sort_values('id').reset_index(drop=True)
        assert a[['id','label','group','fold']].equals(d[['id','label','group','fold']])
        pr=a[[f'p{k}' for k in range(10)]].to_numpy();assert np.allclose(pr.sum(1),1,atol=1e-5)
        assert np.array_equal(a.pred,pr.argmax(1))
        return a.pred.to_numpy()
    rows=[]
    for name,a,b in pairs:
        if not a.exists() or not b.exists():continue
        x=read(a);z=read(b);f=lambda y,p:f1_score(y,p,average='weighted',zero_division=0)
        delta=f(y,z)-f(y,x);bs=[f(y[ii],z[ii])-f(y[ii],x[ii]) for ii in samples]
        rows.append(dict(comparison=name,delta=delta,ci_low=float(np.quantile(bs,.025)),ci_high=float(np.quantile(bs,.975))))
    pd.DataFrame(rows).to_csv(W/'fold4_paired_bootstrap.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
