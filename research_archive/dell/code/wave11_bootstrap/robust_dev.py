"""Development-only F replication and six-order marginalization. No test reader."""
import os, sys, pathlib, json, hashlib, time, fcntl
from pathlib import Path
ROOT=Path(os.environ['WAVE10_ROOT']).resolve()
BASE=ROOT/'outputs/runs/dell'
OUT=BASE/'wave11_foundation_optimization_20261128'
OLD=BASE/'wave10_autonomous_campaign_20261128'
SNAP=OLD/'continuation/source/009f1c2b5151db0f'
sys.path.insert(0,str(SNAP))
import numpy as np, pandas as pd, torch
import controller as CT
import contracts as K
import worker as W
assert Path(CT.__file__).resolve().parent == SNAP.resolve()
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score

P_SHA='84018b4b892909cf9719671e41f14f97e9754a0ab830bf5097220b9c7dc9eac0'
ORD=W.ORDERS
MODES=('original_identity','original_d4','hard_identity','hard_d4','soft_identity','soft_d4','hard_conf_tta','soft_conf_tta')
CONDS=('clean_d4',*['perm_'+v for v in ORD[1:]],'mixture_A','blur_1.5','grayscale')
BOOT=OUT/'bootstrap_F'
def compose(a,b):
    return ''.join(a['RGB'.index(k)] for k in b)
def bank_indices(observed):
    return np.array([ORD.index(compose(observed,W.inverse_order(k))) for k in ORD])
def softmax(a):
    z=np.exp(a-a.max(-1,keepdims=True));return z/z.sum(-1,keepdims=True)
def portable(pipe):
    s,l=pipe.steps[0][1],pipe.steps[1][1]
    return dict(mean=s.mean_.tolist(),scale=s.scale_.tolist(),coef=l.coef_.tolist(),intercept=l.intercept_.tolist(),classes=l.classes_.tolist(),orders=list(ORD),threshold=.8,features='wave10 permutation_features',fit='six synthetic orders, training groups only')
def posterior(a,model):
    x=np.stack([W.permutation_features(im) for im in a])
    z=((x-model['mean'])/model['scale'])@np.asarray(model['coef']).T+model['intercept']
    return softmax(z)
def outputs(bank,post,observed):
    # bank: B x six relative orders x 8 views x 10 classes, probabilities
    idx=bank_indices(observed)
    corrected=bank[:,idx,:,:]
    original=bank[:,ORD.index(observed)]
    chosen=np.where(post.max(1)>=.8,post.argmax(1),0)
    hard=corrected[np.arange(len(post)),chosen]
    soft=np.einsum('bo,bovc->bvc',post,corrected)
    def conf(v):
        w=.5+.5*v.max(-1)
        return np.einsum('bv,bvc->bc',w/w.sum(1,keepdims=True),v)
    return dict(original_identity=original[:,0],original_d4=original.mean(1),hard_identity=hard[:,0],hard_d4=hard.mean(1),soft_identity=soft[:,0],soft_d4=soft.mean(1),hard_conf_tta=conf(hard),soft_conf_tta=conf(soft))
def synthetic():
    for a in ORD:
        for b in ORD:
            im=np.arange(3,dtype=np.uint8).reshape(1,1,3)
            actual=W.T.permute(W.T.permute(im,a),b)
            assert np.array_equal(actual,W.T.permute(im,compose(a,b)))
        assert compose(a,W.inverse_order(a))=='RGB'
    rng=np.random.default_rng(2)
    bank=softmax(rng.normal(size=(5,6,8,10)))
    for a in ORD:
        p=np.zeros((5,6));p[:,ORD.index(a)]=1.
        v=outputs(bank,p,a)
        assert np.allclose(v['hard_d4'],bank[:,0].mean(1))
        assert np.allclose(v['soft_d4'],v['hard_d4'])
        p[:]=1/6
        v=outputs(bank,p,a)
        assert np.allclose(v['hard_d4'],v['original_d4'])
        assert np.allclose(v['soft_d4'],bank.mean((1,2)))
        assert all(np.allclose(x.sum(1),1.) for x in v.values())
    print('Synthetic six-order composition, posterior marginalization, abstention and normalization passed',flush=True)
def make_bank(net,a):
    banks=[]
    with torch.inference_mode():
        for order in ORD:
            x=W.resized(np.stack([W.T.permute(im,order) for im in a]),224)
            z=[]
            for v in range(8):
                q=W.forward(net,W.input_tensor(x,np.full(len(x),v),net),True)
                W.finite(q);z.append(q.cpu().numpy())
            banks.append(np.stack(z,axis=1))
    return np.stack(banks,axis=1)
def fold(f,m):
    W.guard()
    train,val=m[m.fold!=f].reset_index(drop=True),m[m.fold==f].reset_index(drop=True)
    W.assert_group_split(train,val)
    d=BOOT/f'fold{f}';d.mkdir(parents=True,exist_ok=True)
    cfg=dict(fold=f,protocol=P_SHA,strict=K.STRICT_SHA,source=K.sha(Path(__file__)),snapshot={n:K.sha(SNAP/n) for n in ('worker.py','analysis.py','contracts.py','models.py')},views=8,batch=32,conditions=list(CONDS),orders=list(ORD),modes=list(MODES))
    if (d/'config.json').exists(): K.require(K.read(d/'config.json')==cfg,'resume contract mismatch')
    else:
        K.write(d/'config.json',cfg)
        K.atomic(d/'training_membership.csv',train.to_csv(index=False));K.atomic(d/'evaluation_membership.csv',val.to_csv(index=False))
    K.require(pd.read_csv(d/'training_membership.csv').equals(train) and pd.read_csv(d/'evaluation_membership.csv').equals(val),'membership resume mismatch')
    if (d/'completion.json').exists():
        K.validate_completion(d,['metrics.json','permutation_model.json','training_membership.csv','evaluation_membership.csv']+[f'{c}__{mode}.csv' for c in CONDS for mode in MODES]);return
    net,basehash=W.frozen_d2(f)
    if (d/'permutation_model.json').exists():
        model=K.read(d/'permutation_model.json');K.require(model['base_sha256']==basehash,'base checkpoint changed')
    else:
        t=time.perf_counter();pipe=W.fit_permutation(train);model=portable(pipe);model['base_sha256']=basehash
        sample=W.images(train.id.iloc[:8],W.C.TRAIN_DIR)
        err=float(np.abs(pipe.predict_proba([W.permutation_features(a) for a in sample])-posterior(sample,model)).max())
        K.require(err<1e-10,'portable replay mismatch');model['replay_max_abs']=err
        model['fit_seconds']=time.perf_counter()-t;K.write(d/'permutation_model.json',model)
        print('PORTABLE FIT',f,model['fit_seconds'],err,flush=True)
    acc={c:{k:[] for k in MODES} for c in CONDS};diags={c:[] for c in CONDS}
    times=[]
    for start in range(0,len(val),32):
        W.guard()
        ids=val.id.iloc[start:start+32].to_numpy(dtype=str)
        cache=d/'batches';cache.mkdir(exist_ok=True)
        p=cache/f'{start:05d}.npz';meta=cache/f'{start:05d}.json'
        if p.exists() and meta.exists():
            K.verify(p,K.read(meta)['sha256'])
            with np.load(p,allow_pickle=False) as q:
                K.require(np.array_equal(q['id'],ids),'batch ID mismatch')
                arrays={k:q[k] for k in q.files if k!='id'}
        else:
            t=time.perf_counter();a=W.images(ids,W.C.TRAIN_DIR)
            clean=softmax(make_bank(net,a).astype(np.float64))
            arrays={}
            for c in CONDS:
                if c=='clean_d4' or c.startswith('perm_'):
                    order='RGB' if c=='clean_d4' else c[5:]
                    observed=np.stack([W.T.permute(im,order) for im in a])
                    bank=clean
                else:
                    order='RGB';observed=W.images(ids,W.C.TRAIN_DIR,c)
                    bank=softmax(make_bank(net,observed).astype(np.float64))
                post=posterior(observed,model)
                for name,value in outputs(bank,post,order).items():
                    K.require(np.isfinite(value).all() and np.allclose(value.sum(1),1),'probability invalid')
                    arrays[c+'__'+name]=value.astype(np.float32)
                arrays[c+'__posterior']=post.astype(np.float32)
            W.np_save(p,id=ids,**arrays)
            K.write(meta,{'sha256':K.sha(p),'seconds':time.perf_counter()-t})
        times.append(K.read(meta)['seconds'])
        for c in CONDS:
            for mode in MODES: acc[c][mode].append(arrays[c+'__'+mode])
            diags[c].append(arrays[c+'__posterior'])
        K.write(BOOT/'status.json',dict(stage='running',active=f'F:{f}',fold=f,images_done=min(start+32,len(val)),images_total=len(val),seconds=sum(times),time=time.time()))
        print('F BATCH',f,min(start+32,len(val)),len(val),'seconds',round(times[-1],2),flush=True)
    metrics={}
    y=val.label.to_numpy()
    for c in CONDS:
        post=np.concatenate(diags[c]);ambiguous=post.max(1)<.8
        order='RGB' if c=='clean_d4' else c[5:] if c.startswith('perm_') else None
        metrics[c]=dict(coverage=float((~ambiguous).mean()),ambiguous_n=int(ambiguous.sum()),order_accuracy=None if order is None else float((post.argmax(1)==ORD.index(order)).mean()),modes={})
        K.atomic(d/f'{c}__posterior.csv',pd.DataFrame(post,columns=ORD).assign(id=val.id)[['id',*ORD]].to_csv(index=False))
        for mode in MODES:
            p=np.concatenate(acc[c][mode]);pred=p.argmax(1)
            mtr=dict(weighted_f1=float(f1_score(y,pred,average='weighted',zero_division=0)),macro_f1=float(f1_score(y,pred,average='macro',zero_division=0)),accuracy=float(accuracy_score(y,pred)),ambiguous_weighted_f1=float(f1_score(y[ambiguous],pred[ambiguous],average='weighted',zero_division=0)) if ambiguous.any() else None,confusion=confusion_matrix(y,pred,labels=np.arange(10)).tolist())
            metrics[c]['modes'][mode]=mtr
            K.atomic(d/f'{c}__{mode}.csv',pd.DataFrame(p,columns=K.PC).assign(id=val.id)[['id',*K.PC]].to_csv(index=False))
    K.write(d/'metrics.json',metrics);K.complete(d,base_sha256=basehash,seconds=sum(times))
    print('F COMPLETE',f,metrics['clean_d4']['modes']['hard_d4']['weighted_f1'],flush=True)
def pool(m):
    results={}; oof=BOOT/'oof';oof.mkdir(exist_ok=True)
    for c in CONDS:
        results[c]={}
        for mode in MODES:
            f=pd.concat([pd.read_csv(BOOT/f'fold{k}'/f'{c}__{mode}.csv') for k in (1,2,3,4)]).set_index('id').loc[m.id]
            K.require(f.index.is_unique and len(f)==len(m),'OOF alignment')
            p=f[K.PC].to_numpy();y=m.label.to_numpy();scores={}
            for name,mask in [('pooled',np.ones(len(m),dtype=bool)),('screen',m.fold.isin([1,4]).to_numpy()),('confirmation',m.fold.isin([2,3]).to_numpy())]:
                scores[name]=float(f1_score(y[mask],p[mask].argmax(1),average='weighted',zero_division=0))
            results[c][mode]=scores
            K.atomic(oof/f'{c}__{mode}.csv',f.reset_index().to_csv(index=False))
    comparison={}
    panel=[c for c in CONDS if c.startswith('perm_') or c=='mixture_A']
    for mode in MODES:
        comparison[mode]={}
        for scope in ('pooled','screen','confirmation'):
            clean=results['clean_d4'][mode][scope]-results['clean_d4']['original_d4'][scope]
            robust=float(np.mean([results[c][mode][scope]-results[c]['original_d4'][scope] for c in panel]))
            comparison[mode][scope]={'clean_delta':clean,'robustness_delta':robust}
    K.write(BOOT/'pooled.json',dict(results=results,comparison=comparison,scope='development_only',promotion_pending_group_bootstrap=True))
    K.write(BOOT/'status.json',dict(stage='complete',active=None,time=time.time()))
    print('F POOLED',json.dumps(comparison),flush=True)
def main():
    synthetic()
    if '--synthetic' in sys.argv:return
    K.verify(OUT/'PROTOCOL.md',P_SHA)
    m=CT.preflight()
    approved=W.approved_membership()
    assert len(approved)==2979
    BOOT.mkdir(exist_ok=True)
    K.write(BOOT/'preflight.json',dict(strict=K.STRICT_SHA,rows=len(m),groups=m.group.nunique(),final_manifest_sha=K.TRAIN_SHA,approved_rows=len(approved),source_sha=K.sha(Path(__file__)),torch=str(torch.__version__)))
    torch.set_num_threads(4);torch.manual_seed(42);torch.xpu.manual_seed_all(42)
    with (OLD/'accelerator.lock').open('r+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for f in (1,4,2,3): fold(f,m)
        pool(m)
if __name__=='__main__':main()
