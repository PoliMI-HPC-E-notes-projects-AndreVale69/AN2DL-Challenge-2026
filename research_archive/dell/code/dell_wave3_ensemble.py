"""Wave 3 audited, fixed equal-probability ensembles; development only."""
import hashlib,json,time,itertools
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,accuracy_score,classification_report,confusion_matrix
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'outputs/runs/dell'; W=OUT/'wave3'; W2=OUT/'wave2'; HP=ROOT/'outputs/runs/hp/received_wave2_rotation_20261125'
MAN='99caedaf0b40c0588842b82c819d60d6e68b7edadf8b255e5c3b00b7721655b9'; SPL='bad273c3a8f3e6e651359f2450c9636250bc3a6f0c0ec7e555d650e46e63c9db'
COLS=[f'p{i}' for i in range(10)]
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2))
def ref():
    mp=ROOT/'outputs/manifests/data_manifest_v1.csv';sp=ROOT/'outputs/splits/split_v1.csv'
    assert sha(mp)==MAN and sha(sp)==SPL
    m=pd.read_csv(mp);s=pd.read_csv(sp).set_index('id').loc[m.id]
    for c in ('label','group','fold','grey'):assert np.array_equal(m[c],s[c])
    assert m.groupby('group').fold.nunique().max()==1
    d=m[(m.fold!=0)&~m.grey&~m.blank&(m.overlay_decision=='clean')][['id','label','group','fold']].sort_values('id').reset_index(drop=True)
    assert len(d)==2382 and d.group.nunique()==2370
    return d
def align(a,d):
    a=a.sort_values('id').reset_index(drop=True)
    assert a.id.is_unique and len(a)==len(d)
    for c in ('id','label','group','fold'):
        if c in a:assert np.array_equal(a[c],d[c]),c
    p=a[COLS].to_numpy(dtype=np.float64);assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5)
    if 'pred' in a:assert np.array_equal(p.argmax(1),a.pred)
    if 'prediction' in a:assert np.array_equal(p.argmax(1),a.prediction)
    return p
def score(y,p):
    q=p.argmax(1);return dict(weighted_f1=f1_score(y,q,average='weighted',zero_division=0),macro_f1=f1_score(y,q,labels=np.arange(10),average='macro',zero_division=0),accuracy=accuracy_score(y,q))
def save(pth,d,p):
    a=d.copy();a['pred']=p.argmax(1);a[COLS]=p;a.to_csv(pth,index=False)
def baseline():
    start=time.perf_counter();d=ref();y=d.label.to_numpy();probs={};sources={}
    meta=HP/'prefix_base_224_c4/metadata.json'; md=json.loads(meta.read_text());assert md['manifest_sha256']==MAN and md['split_sha256']==SPL
    for f,k in [('ids.csv','ids_csv_sha256'),('rotation_embeddings.npz','compact_sha256')]:assert sha(meta.parent/f)==md[k]
    ids=pd.read_csv(meta.parent/'ids.csv').sort_values('id').reset_index(drop=True);assert ids[d.columns].equals(d)
    hp=HP/'oof_HP-W2-004_base_radial_views_seed42.csv'; probs['hp']=align(pd.read_csv(hp),d)
    hpm={}
    for f in range(1,5):
        p=HP/f'rotation/HP-W2-004_fold{f}/metrics.json';m=json.loads(p.read_text()); assert m['fold']==f and m['cache']['manifest_sha256']==MAN and m['cache']['split_sha256']==SPL
        assert np.isclose(score(y[d.fold==f],probs['hp'][d.fold==f])['weighted_f1'],m['weighted_f1']);hpm[str(f)]=sha(p)
    sources['hp']=dict(oof_sha256=sha(hp),metadata_sha256=sha(meta),fold_metrics_sha256=hpm,provenance_limit='Transfer contains fold metrics and frozen cache, not head training ID lists or checkpoints; independent training provenance cannot be fully audited from bundle alone.')
    for k,name in [('001','frozen_image'),('002','frozen_hybrid'),('003','image'),('004','hybrid')]:
        rows=[]; hashes={}
        for f in range(1,5):
            p=W2/f'DELL-W2-{k}_fold{f}_seed42_ep12';c=json.loads((p/'config.json').read_text());assert c['fold']==f and c['manifest']==MAN and c['split']==SPL and c['seed']==42
            tr=pd.read_csv(p/'train_ids.csv').sort_values('id').reset_index(drop=True);assert tr[d.columns].equals(d[d.fold!=f].reset_index(drop=True))
            va=pd.read_csv(p/'predictions.csv');align(va,d[d.fold==f].reset_index(drop=True)); rows.append(va)
            hashes[str(f)]={n:sha(p/n) for n in ('config.json','train_ids.csv','predictions.csv','last.pt','scaler.npz')}
        probs[name]=align(pd.concat(rows),d);sources[name]=hashes
    for name,p in [('physical',W2/'frozen_cross_backbone_oof/physical/oof.csv'),('previous',W2/'fixed_ensemble_oof/dino_eff_physical_equal_oof.csv')]:
        probs[name]=align(pd.read_csv(p),d);sources[name]=sha(p)
    path=W/'ensemble_reference_v1';path.mkdir(parents=True,exist_ok=False)
    write(path/'config.json',dict(manifest=MAN,split=SPL,classes=list(range(10)),sources=sources,hp_metadata=md,selection='exploratory retrospective fixed equal-weight comparisons, not unbiased final estimate'))
    arms={n:[n] for n in probs};arms.update(hp_image=['hp','image'],hp_hybrid=['hp','hybrid'],hp_image_physical=['hp','image','physical'],hp_hybrid_physical=['hp','hybrid','physical'])
    evaluate(path,d,probs,arms,2000,[('hp','hp_hybrid_physical'),('hp_hybrid','hp_hybrid_physical'),('previous','hp_hybrid_physical'),('frozen_image','image'),('frozen_hybrid','hybrid'),('image','hybrid')])
    print('elapsed',time.perf_counter()-start,flush=True)
def evaluate(path,d,probs,arms,nboot,pairs):
    y=d.label.to_numpy();g=d.group.to_numpy();allp={};results=[];perfold=[];metrics={}
    for k,ns in arms.items():
        p=np.mean([probs[n] for n in ns],axis=0);allp[k]=p;save(path/f'{k}_oof.csv',d,p);s=score(y,p)
        results.append(dict(name=k,**s));metrics[k]=dict(**s,classification_report=classification_report(y,p.argmax(1),labels=np.arange(10),output_dict=True,zero_division=0),confusion=confusion_matrix(y,p.argmax(1),labels=np.arange(10)).tolist())
        for f in range(1,5):
            ix=d.fold==f;perfold.append(dict(name=k,fold=f,**score(y[ix],p[ix])))
    pd.DataFrame(results).to_csv(path/'summary.csv',index=False);pd.DataFrame(perfold).to_csv(path/'fold_metrics.csv',index=False);write(path/'metrics.json',metrics)
    err=[]
    for a,b in itertools.combinations(probs,2):
        pa,pb=probs[a].argmax(1),probs[b].argmax(1);ea,eb=pa!=y,pb!=y
        err.append(dict(a=a,b=b,disagreement=float(np.mean(pa!=pb)),error_corr=float(np.corrcoef(ea,eb)[0,1]),a_wrong_b_correct=int(sum(ea&~eb)),b_wrong_a_correct=int(sum(eb&~ea)),both_wrong=int(sum(ea&eb))))
    pd.DataFrame(err).to_csv(path/'complementarity.csv',index=False)
    rng=np.random.default_rng(42);groups=[np.flatnonzero(g==i) for i in np.unique(g)]; pred={k:allp[k].argmax(1) for k in set(itertools.chain.from_iterable(pairs))}; bs={p:[] for p in pairs}
    def f(yy,pp):return f1_score(yy,pp,average='weighted',zero_division=0)
    for _ in range(nboot):
        ix=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))]);sc={k:f(y[ix],p[ix]) for k,p in pred.items()}
        for a,b in pairs:bs[a,b].append(sc[b]-sc[a])
    rows=[dict(a=a,b=b,delta=f(y,pred[b])-f(y,pred[a]),low=float(np.quantile(bs[a,b],.025)),high=float(np.quantile(bs[a,b],.975))) for a,b in pairs]
    pd.DataFrame(rows).to_csv(path/'bootstrap.csv',index=False);print(pd.DataFrame(results).to_string(index=False),pd.DataFrame(rows).to_string(index=False),sep='\n',flush=True)
if __name__=='__main__':baseline()
