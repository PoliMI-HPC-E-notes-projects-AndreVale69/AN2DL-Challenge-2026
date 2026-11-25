"""Strictly audited fixed-weight development integration. Never reads fold0 images or test images."""
import json,time,hashlib,itertools,tarfile
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,classification_report,confusion_matrix,log_loss
from dell_wave3_ensemble import ROOT,MAN,SPL,ref,align,sha,score,write,save
W=ROOT/'outputs/runs/dell/wave4';W3=W.parent/'wave3'; HP=ROOT/'outputs/runs/hp'; X=ROOT.parent/'AN2DL-Challenge-2026/outputs/runs/x58/received_wave1_fixed_schedule_20261125'
def verify_manifest(p,name):
    m=json.loads((p/name).read_text())
    for rel,h in m.items():
        q=p/rel;assert q.is_file() and sha(q)==h,rel
    return m
def audit_hp(d):
    p=HP/'received_wave3_inference_20261125';m=verify_manifest(p,'transfer_manifest.json');a=json.loads((p/'audit.json').read_text());old=HP/'received_wave2_final_20261125';om=json.loads((old/'final_transfer_manifest.json').read_text())
    src=p/'src/hp_wave3.py';assert 'assert ck["epoch"]==20' in src.read_text() and 'net.restore(ck["state"])' in src.read_text()
    source=old/'src/hp_wave2_train.py';assert sha(source)==om['src/hp_wave2_train.py'];assert 'tr=np.flatnonzero(d.fold.ne(a.fold)' in source.read_text()
    cks={}; probs={}; parts={k:[] for k in range(1,6)}
    for f in range(1,5):
        c=a['checkpoints'][str(f)];r=old/f'finetune/HP-W2-014_base_cls_fold{f}_seed42';cfg=json.loads((r/'config.json').read_text())
        assert sha(r/'config.json')==c['config_sha256']==om[str((r/'config.json').relative_to(old))]
        assert sha(r/'last.pt')==c['last_sha256']==om[str((r/'last.pt').relative_to(old))]
        assert cfg['fold']==f and cfg['epochs']==20 and cfg['seed']==42 and cfg['manifest_sha256']==MAN and cfg['split_sha256']==SPL and cfg['trainable_blocks']==1
        tr=d[d.fold!=f];va=d[d.fold==f].reset_index(drop=True)
        for q,k in [(tr,'train_ids_sha256'),(va,'validation_ids_sha256')]:assert hashlib.sha256('\n'.join(q.id).encode()).hexdigest()==c[k],(f,k)
        assert len(tr)==cfg['train_count'] and len(va)==cfg['val_count'] and not set(tr.group)&set(va.group)
        with np.load(p/f'inference/fold{f}/logits.npz',allow_pickle=False) as z:
            assert np.array_equal(z['ids'],va.id.to_numpy(dtype=str));l=z['c4'];rr=z['reflected_c4'];assert l.shape==rr.shape==(len(va),4,10) and np.isfinite(l).all() and np.isfinite(rr).all()
        def sm(x):
            x=x-x.max(-1,keepdims=True);e=np.exp(x);return e/e.sum(-1,keepdims=True)
        both=np.concatenate([l,rr],1);expected=[sm(l[:,0]),sm(l).mean(1),sm(both).mean(1),sm(l.mean(1)),sm(both.mean(1))]
        for k,e in enumerate(expected,1):
            r2=p/f'inference/fold{f}/HP-W3-{k:03}';s=json.loads((r2/'metrics.json').read_text());q=pd.read_csv(r2/'probabilities.csv');pr=align(q,va)
            assert s['fold']==f and s['epoch']==20 and s['checkpoint_sha256']==c['last_sha256'] and np.allclose(pr,e,atol=1e-6)
            assert np.isclose(score(va.label,pr)['weighted_f1'],s['weighted_f1'])
            if k==2:assert np.isclose(s['weighted_f1'],c['last_recorded_f1'])
            parts[k].append(q)
        cks[str(f)]=dict(**c,model=cfg['model'],training_views=cfg['training_views'],validation_views=cfg['validation_views'])
    for k in parts:
        q=align(pd.concat(parts[k]),d);p2=p/f'inference_oof/HP-W3-{k:03}/probabilities.csv';assert np.allclose(q,align(pd.read_csv(p2),d),atol=1e-8);probs[f'hp{k}']=q
    return probs,dict(bundle_manifest_sha256=sha(p/'transfer_manifest.json'),files_verified=len(m),checkpoints=cks,protocol='last epoch 20, no evaluation-selected checkpoint; architecture chosen on development; logits independently reaggregated')
def audit_dell(d):
    p=W3/'adaptive_confirmation';probs={};hashes={}
    for seed in (42,43,44):
        rows=[];hs={}
        for f in (1,2,3,4):
            if seed==42:
                r=W.parent/'wave2'/f'DELL-W2-003_fold{f}_seed42_ep12';q=pd.read_csv(W3/'rotation_inference/image_d4_oof.csv').query('fold == @f')
            else:
                r=W3/f'DELL-W3-010i_fold{f}_seed{seed}_ep12';q=pd.read_csv(r/'d4_predictions.csv')
            c=json.loads((r/'config.json').read_text());assert c['seed']==seed and c['fold']==f and c['manifest']==MAN and c['split']==SPL and c['epochs']==12
            tr=pd.read_csv(r/'train_ids.csv').sort_values('id').reset_index(drop=True);assert tr[d.columns].equals(d[d.fold!=f].reset_index(drop=True))
            align(q,d[d.fold==f].reset_index(drop=True));rows.append(q);hs[str(f)]={n:sha(r/n) for n in ('last.pt','config.json','train_ids.csv')}
        pr=align(pd.concat(rows),d);assert np.allclose(pr,align(pd.read_csv(p/f'seed{seed}_oof.csv'),d),atol=1e-8);probs[f'dell{seed}']=pr;hashes[str(seed)]=hs
    q=np.mean(list(probs.values()),axis=0);assert np.allclose(q,align(pd.read_csv(p/'seed_mean_oof.csv'),d),atol=1e-8)
    phy=W3/'ensemble_reference_v1/physical_oof.csv';old=W3/'ensemble_reference_v1/hp_oof.csv'
    return dict(dell=q,physical=align(pd.read_csv(phy),d),frozen_hp=align(pd.read_csv(old),d)),dict(seeds=hashes,physical_sha256=sha(phy),frozen_hp_sha256=sha(old))
def audit_x58(d):
    marker=X/'fold4.received.json';m=json.loads(marker.read_text());tar=X/'fold4.tar.gz';assert sha(tar)==m['bundle_sha256']
    # Verify extracted metadata and every probability file against the completed archive.
    with tarfile.open(tar) as t:
        for mem in t.getmembers():
            if not mem.isfile():continue
            rel=Path(mem.name);q=X/rel
            assert q.is_file() and hashlib.sha256(t.extractfile(mem).read()).hexdigest()==sha(q),str(rel)
    probs={};prov={}
    for rel in m['verified_metadata']:
        p=X/rel;c=json.loads(p.read_text());cfg=c['config'];assert c['checkpoint_epoch']==80 and cfg['epochs']==80 and cfg['train_folds']==[1,2,3] and cfg['validation_fold']==4 and not cfg['outer_access']
        assert cfg['manifest_hashes']=={'outputs/splits/split_v1.csv':SPL,'outputs/manifests/data_manifest_v1.csv':MAN} and cfg['class_order']==list(range(10))
        assert cfg['train_n']==1779 and cfg['inner_n']==603 and 'fixed epoch 80' in c['selection_policy']
        n=cfg['id'];prov[n]=dict(metadata_sha256=sha(p),checkpoint_sha256=c['checkpoint_sha256'],config=cfg,preprocessing=c['preprocessing'],limitation='checkpoint and training source not transferred; metadata and archived probability hashes verified')
        for policy,s in c['policies'].items():
            q=p.parent/f'{policy}.csv';assert sha(q)==s['sha256'];pr=align(pd.read_csv(q),d)
            assert np.isclose(score(d.label,pr)['weighted_f1'],s['metrics']['weighted_f1'])
            probs[n+'_'+policy]=pr
    return probs,dict(bundle_sha256=sha(tar),models=prov)
def metrics(d,p):
    y=d.label.to_numpy();q=p.argmax(1);conf=p.max(1);correct=q==y;ece=0.
    for lo,hi in zip(np.linspace(0,1,16)[:-1],np.linspace(0,1,16)[1:]):
        mask=(conf>=lo)&((conf<hi) if hi<1 else (conf<=hi))
        if mask.any():ece+=mask.mean()*abs(conf[mask].mean()-correct[mask].mean())
    return dict(**score(y,p),nll=log_loss(y,p,labels=np.arange(10)),brier=float(np.mean(np.sum((p-np.eye(10)[y])**2,axis=1))),ece15=float(ece),mean_confidence=float(conf.mean()))
def evaluate(path,d,probs,arms,refname,reps=2000):
    path.mkdir(exist_ok=False);y=d.label.to_numpy();allp={};rows=[];detail={};perfold=[];cls=[];base=probs[refname].argmax(1);groups=[np.flatnonzero(d.group.to_numpy()==g) for g in d.group.unique()]
    for name,weights in arms.items():
        assert np.isclose(sum(weights.values()),1);p=sum(w*probs[n] for n,w in weights.items());pred=p.argmax(1);allp[name]=p;save(path/f'{name}.csv',d,p)
        m=metrics(d,p);r=(base!=y)&(pred==y);h=(base==y)&(pred!=y);e1=base!=y;e2=pred!=y
        rows.append(dict(name=name,weights=json.dumps(weights),**m,rescued=int(r.sum()),harmed=int(h.sum()),disagreement=float(np.mean(base!=pred)),error_corr=float(np.corrcoef(e1,e2)[0,1])))
        report=classification_report(y,pred,labels=np.arange(10),output_dict=True,zero_division=0);detail[name]=dict(**m,per_class=report,confusion=confusion_matrix(y,pred,labels=np.arange(10)).tolist())
        for c in range(10):cls.append(dict(name=name,label=c,f1=report[str(c)]['f1-score'],rescued=int(sum(r&(y==c))),harmed=int(sum(h&(y==c)))))
        for f in sorted(d.fold.unique()):ix=d.fold==f;perfold.append(dict(name=name,fold=int(f),**score(y[ix],p[ix])))
    # Vectorized group bootstrap using per-group confusion matrices.
    gi=pd.factorize(d.group)[0];ng=len(groups);keys=list(allp);conf=np.zeros((len(keys),ng,100),np.int16)
    for j,k in enumerate(keys):np.add.at(conf[j],(gi,y*10+allp[k].argmax(1)),1)
    rng=np.random.default_rng(42);draw=rng.multinomial(ng,np.ones(ng)/ng,size=reps).astype(np.float32)
    boot=[]
    for j,k in enumerate(keys):
        z=(draw@conf[j].astype(np.float32)).reshape(-1,10,10);tp=np.diagonal(z,axis1=1,axis2=2);support=z.sum(2);pr=z.sum(1);den=support+pr
        boot.append((np.divide(2*tp,den,out=np.zeros_like(tp),where=den>0)*support).sum(1)/support.sum(1))
    br=boot[keys.index(refname)]
    for j,r in enumerate(rows):
        delta=boot[j]-br;r.update(delta_vs_hp=r['weighted_f1']-rows[keys.index(refname)]['weighted_f1'],ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975)),f1_ci_low=float(np.quantile(boot[j],.025)),f1_ci_high=float(np.quantile(boot[j],.975)))
    pd.DataFrame(rows).sort_values('weighted_f1',ascending=False).to_csv(path/'ensemble_candidates.csv',index=False);pd.DataFrame(perfold).to_csv(path/'fold_metrics.csv',index=False);pd.DataFrame(cls).to_csv(path/'class_changes.csv',index=False);write(path/'ensemble_comparisons.json',detail)
    # pairwise member complementarity separate from ensemble-vs-HP.
    rr=[]
    for a,b in itertools.combinations(probs,2):
        pa,pb=probs[a].argmax(1),probs[b].argmax(1);ea,eb=pa!=y,pb!=y;rr.append(dict(a=a,b=b,disagreement=float(np.mean(pa!=pb)),error_corr=float(np.corrcoef(ea,eb)[0,1]),a_wrong_b_correct=int(sum(ea&~eb)),a_correct_b_wrong=int(sum(~ea&eb)),both_wrong=int(sum(ea&eb))))
    pd.DataFrame(rr).to_csv(path/'member_complementarity.csv',index=False);print(pd.DataFrame(rows).sort_values('weighted_f1',ascending=False)[['name','weighted_f1','macro_f1','delta_vs_hp','ci_low','ci_high']].to_string(index=False),flush=True)
def main():
    t=time.perf_counter();d=ref();hp,hp_prov=audit_hp(d);other,dell_prov=audit_dell(d);probs={**hp,**other}
    arms={k:{k:1.} for k in probs}
    for s in ('dell','physical'):
        for w in (.5,.6,.7,.8,.9):arms[f'hp_{s}_{int(w*100)}']={'hp2':w,s:1-w}
    arms['hp_dell_physical_equal']={'hp2':1/3,'dell':1/3,'physical':1/3}
    arms['hp_dell_physical_80']={'hp2':.8,'dell':.1,'physical':.1}
    arms['dell_physical_equal']={'dell':.5,'physical':.5}
    arms['old_reference']={'frozen_hp':1/3,'dell':1/3,'physical':1/3}
    evaluate(W/'oof_v1',d,probs,arms,'hp2')
    v=d[d.fold==4].reset_index(drop=True);xp,xprov=audit_x58(v);fp={k:p[d.fold==4] for k,p in probs.items()};fp.update(xp)
    x='X58-010_shared_c4_128_seed42_ordinary';aa={k:{k:1.} for k in fp}
    for w in (.5,.6,.7,.8,.9):aa[f'hp_x58_{int(w*100)}']={'hp2':w,x:1-w}
    aa['hp_x58_dell_equal']={'hp2':1/3,x:1/3,'dell':1/3};aa['hp_x58_dell_physical_equal']={'hp2':.25,x:.25,'dell':.25,'physical':.25};aa['hp_x58_dell_80']={'hp2':.8,x:.1,'dell':.1}
    evaluate(W/'fold4_x58_v1',v,fp,aa,'hp2')
    write(W/'model_provenance.json',dict(split=SPL,manifest=MAN,hp=hp_prov,dell=dell_prov,x58=xprov,scope='development only; fixed schedules; ensemble weights retrospectively compared, not unbiased final selection',seconds=time.perf_counter()-t))
if __name__=='__main__':main()
