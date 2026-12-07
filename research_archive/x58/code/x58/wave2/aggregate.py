"""Validate development OOF coverage, and compute group-cluster bootstrap CIs.
Resampling duplicate groups with replacement within each fold preserves the
fold composition. Same seed/group draws are used for paired model comparisons.
"""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from export_fixed import train,W2
from sklearn.metrics import precision_recall_fscore_support

ARCHS={'shared':('X58-010_shared_c4_128_seed42','multiview'), 'matched':('X58-011_c4_matched_cnn128_seed42','c4_matched'),'baseline':('X58-001_smallcnn128_seed42','baseline')}
POLICIES=['ordinary','c4','d4']
def load(arch):
    old,key=ARCHS[arch]; paths=[W2/'fold4'/old]+[W2/'fixed'/f'{arch}_fold{f}_seed42' for f in (1,2,3)]
    metas=[json.loads((p/'metadata.json').read_text()) for p in paths]
    policies=list(metas[0]['policies']); out={}
    expected=pd.concat([train.selection(f)[1][['id','label','fold','group']] for f in range(1,5)]).sort_values('id').reset_index(drop=True)
    assert len(expected)==2382 and expected.id.is_unique
    for policy in policies:
        frames=[]
        for p,m in zip(paths,metas):
            file=p/f'{policy}.csv'; assert train.digest(file)==m['policies'][policy]['sha256']
            assert m['checkpoint_epoch']==80 and m['config']['arch']==key and m['manifest_hashes']==train.HASHES
            frames.append(pd.read_csv(file))
        a=pd.concat(frames).sort_values('id').reset_index(drop=True)
        assert a[['id','label','fold','group']].equals(expected)
        assert np.allclose(a[[f'p{i}' for i in range(10)]].sum(1),1,atol=1e-5)
        out[policy]=a
    return out,metas

def score(cm):
    support=cm.sum(-1); pred=cm.sum(-2); tp=np.diagonal(cm,axis1=-2,axis2=-1)
    f=np.divide(2*tp,support+pred,out=np.zeros_like(tp,dtype=float),where=(support+pred)>0)
    return (f*support).sum(-1)/support.sum(-1)

def bootstrap(a,iterations=2000):
    rng=np.random.default_rng(20261125); y=a.label.to_numpy(); pred=a[[f'p{i}' for i in range(10)]].to_numpy().argmax(1)
    total=np.zeros((iterations,10,10),dtype=np.int64)
    for f in range(1,5):
        mask=a.fold.eq(f).to_numpy()
        if not mask.any(): continue
        g,idx=np.unique(a.group.to_numpy()[mask],return_inverse=True)
        cm=np.zeros((len(g),10,10),dtype=np.int64)
        np.add.at(cm,(idx,y[mask],pred[mask]),1)
        for i in range(0,iterations,50):
            draws=rng.integers(len(g),size=(min(50,iterations-i),len(g)))
            total[i:i+len(draws)]+=cm[draws].sum(1)
    return score(total)

def summarize(arch):
    frames,metas=load(arch); d=W2/'oof'/arch; d.mkdir(parents=True,exist_ok=True); result={'architecture':arch,'parameters':metas[0]['parameters'],'seed':42,'folds':[1,2,3,4],'n':2382,'manifest_hashes':train.HASHES,'checkpoint_selection':'fixed epoch 80','fold_metadata':metas,'training_s':sum(m['training_elapsed_s'] for m in metas),'peak_gpu_mib':max(m['peak_gpu_mib'] for m in metas),'policies':{}}
    for policy,a in frames.items():
        p=a[[f'p{i}' for i in range(10)]].to_numpy(); y=a.label.to_numpy(); met=train.metrics(y,p)
        pr,re,f1,s=precision_recall_fscore_support(y,p.argmax(1),labels=list(range(10)),zero_division=0)
        met['per_class']=[dict(label=i,precision=float(pr[i]),recall=float(re[i]),f1=float(f1[i]),support=int(s[i])) for i in range(10)]
        folds={str(f):train.metrics(y[a.fold==f],p[a.fold==f])['weighted_f1'] for f in range(1,5)}
        file=d/f'{policy}.csv'; a.to_csv(file,index=False); draws=bootstrap(a); np.save(d/f'{policy}_bootstrap.npy',draws)
        result['policies'][policy]=dict(metrics=met,fold_f1=folds,mean_fold_f1=float(np.mean(list(folds.values()))),std_fold_f1=float(np.std(list(folds.values()),ddof=1)),group_bootstrap_ci95=np.quantile(draws,[.025,.975]).tolist(),sha256=train.digest(file))
    train.dump(d/'metadata.json',result)
    print(arch, {k:round(v['metrics']['weighted_f1'],6) for k,v in result['policies'].items()},flush=True)
    # Paired bootstrap: common sorted fold/group order and deterministic draws.
    comparisons={}
    for other in ARCHS:
        if other==arch or not (W2/'oof'/other/'metadata.json').exists(): continue
        for pa in ['ordinary','c4','d4']:
            for pb in ['ordinary','c4','d4']:
                a=np.load(d/f'{pa}_bootstrap.npy'); b=np.load(W2/'oof'/other/f'{pb}_bootstrap.npy')
                ma=result['policies'][pa]['metrics']['weighted_f1']; mb=json.loads((W2/'oof'/other/'metadata.json').read_text())['policies'][pb]['metrics']['weighted_f1']
                comparisons[f'{arch}:{pa} - {other}:{pb}']=dict(delta=ma-mb,ci95=np.quantile(a-b,[.025,.975]).tolist())
    train.dump(d/'paired_comparisons.json',comparisons)
if __name__=='__main__': summarize(sys.argv[1])
