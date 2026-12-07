"""Strict Wave9: resolution shift, conditional matched adaptation or supervised metric loss.
No test/fold0 images. No large new token caches. Serial GPU controller.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='4'
import sys,time,json,hashlib,shutil,fcntl,traceback,math,subprocess
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.nn import functional as F
from PIL import Image
from hp_foundation import ROOT,OUT,sha,load_image,MEAN,STD,git
from hp_wave5_audit import W5,STRICT,load_strict,cache_info
from hp_wave5_train import new,optimizer,SPECS,check_gradients,enrich
from hp_wave2 import DEVICE,prefix,tail,seed_all,reset,sync,hardware,atomic_json
from hp_wave2_train import tensor_batch,torch_atomic,EpochMonitor,frozen_digest
from hp_wave3 import PC,COLS,score,aggregate
from hp_wave6_analysis import draws,boot,ci,rescue
from hp_wave6_audit import checked
R=OUT/'wave9_hp6_spatial_specialisation_20261128';E=R/'external';S=ROOT/'src/hp_wave9_spatial.py'
sys.path.insert(0,str(E/'shared/opus/src'));import ps_transforms as T
CONDS=['identity','mixture_A','blur_0.7','blur_1.5','perm_RBG']
RES=[224,252,280];ARMS=['shared','resgc4_N0','resgc4_N2'];G=dict(ensemble_gain=.003,clean_drop=.005,macro_drop=.01,class0_recall_drop=.10,class_f1_drop=.10,mix_drop=.01,blur_drop=.015,secondary_ensemble_drop=.005,nll_increase=.10)
START=time.monotonic();DEADLINE=START+8*3600
def j(p):return json.loads(p.read_text())
def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);atomic_json(p,v)
def status(stage,**k):dump(R/'status.json',dict(stage=stage,at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**k))
def check(reserve=6):
    if time.monotonic()>DEADLINE:raise TimeoutError('8 hour wall/GPU budget')
    if shutil.disk_usage(R).free<reserve*2**30:raise RuntimeError('disk reserve stop')
    h=hardware()
    if h.get('temperature_c',0)>=90:raise RuntimeError('thermal stop >=90C')
    return h
def cool():
    for _ in range(24):
        check()
        if hardware().get('temperature_c',0)<=84:return
        time.sleep(10)
    raise RuntimeError('cannot cool to 84C')
def external(d,cond,arm):
    full=load_strict()
    if arm=='shared':
        z=checked(E/'shared/metrics/baseline_oof'/f'baseline_{cond}.csv',full)
        return z[pd.Index(full.id).get_indexer(d.id)]
    parts=[]
    for f in sorted(d.fold.unique()):
        va=d[d.fold.eq(f)].reset_index(drop=True);p=E/'resgc4/metrics'/f'{arm}_seed43_fold{f}'/f'{cond}.csv';a=va[COLS].copy();a[PC]=checked(p,va);parts.append(a)
    return pd.concat(parts).set_index('id').loc[d.id,PC].to_numpy()
def audit():
    d=load_strict();assert sha(STRICT)=='2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8'
    for n,h in j(E/'receipt.json').items():assert sha(E/n)==h,n
    x=pd.read_csv(E/'shared/configs/strict_manifest.csv').set_index('id').loc[d.id].reset_index();assert x[['id','label','fold']].equals(d[['id','label','fold']]) and x.safety_guard.equals(d.group)
    refs={}
    for f in range(1,5):
        tr=d[d.fold.ne(f)].reset_index(drop=True);va=d[d.fold.eq(f)].reset_index(drop=True);q=W5/'train/six_block'/f'fold{f}';c=j(q/'config.json');m=j(q/'metrics.json')
        assert pd.read_csv(q/'training_membership.csv').equals(tr) and pd.read_csv(q/'evaluation_membership.csv').equals(va)
        assert c['seed']==42 and c['epochs']==20 and c['effective_batch']==32 and c['spec']==SPECS['six_block'] and c['strict_manifest_sha256']==sha(STRICT)
        assert sha(q/'final.pt')==m['checkpoint_sha256'];refs[str(f)]={n:sha(q/n) for n in ('config.json','final.pt','probabilities.csv','training_membership.csv','evaluation_membership.csv')}
        for a in ARMS[1:]:
            p=E/'resgc4/runs'/f'{a}_seed43_fold{f}'
            for fn,v in [('training_membership.csv',tr),('evaluation_membership.csv',va)]:
                b=pd.read_csv(p/fn).set_index('id').loc[v.id].reset_index();assert len(pd.read_csv(p/fn))==len(v) and b[['id','label','fold']].equals(v[['id','label','fold']]) and b.safety_guard.equals(v.group)
    for a in ARMS:
        for c in CONDS:external(d,c,a)
    morph=pd.read_csv(E/'morphology.csv');v=d.set_index('id').loc[morph.id].reset_index();assert morph.label.equals(v.label) and morph.safety_guard.equals(v.group)
    # The received training-side morphology file excludes fold4. Reconstruct R50
    # from strict native images using the exact existing feature algorithm, all folds.
    import galaxy_features as gf
    def size(i):
        a=raw(i);g=gf.normalise(a,None,mode='sky').mean(-1);sky,noise=gf.sky_and_noise(a.astype(np.float32).mean(-1),None);mask,failed=gf.segment_galaxy(g,noise/max(sky,1.));cy,cx,*_=gf.moments(g,mask);rmax=float(min(1.5*np.sqrt(mask.sum()/np.pi)+4,120));return float(gf.growth_radii(g,cy,cx,rmax)[1]),float(failed)
    if (R/'native_size.csv').exists():
        v=pd.read_csv(R/'native_size.csv');assert v.id.equals(d.id);sz=v[['r50','seg_fail']].to_numpy()
    else:
        sz=np.array([size(i) for i in d.id]);v=d[['id']].copy();v[['r50','seg_fail']]=sz;v.to_csv(R/'native_size.csv',index=False)
    morph=d[['id','label','group']].copy();morph['old_r50']=sz[:,0];morph['old_seg_fail']=sz[:,1]
    mode=pd.read_csv(E/'resgc4/metrics/normdiag/per_image.csv');mode=mode[['id','mode']].drop_duplicates();assert mode.id.is_unique;mode=mode.set_index('id').loc[d.id].reset_index()
    assert set(mode['mode'])<=set('ABC')
    # small size threshold per fold from training-only valid segmentation R50 quartile.
    a=d[COLS].copy();a['r50']=morph.old_r50;a['seg_fail']=morph.old_seg_fail;a['mode']=mode['mode'];a['small']=False;cuts={}
    for f in range(1,5):
        t=a[a.fold.ne(f)&a.seg_fail.eq(0)];cuts[str(f)]=float(t.r50.quantile(.25));a.loc[a.fold.eq(f)&a.seg_fail.eq(0)&a.r50.le(cuts[str(f)]),'small']=True
    a.to_csv(R/'morphology_strata.csv',index=False)
    prior=[W5/'research_report.md',OUT/'wave6_robust_foundation_20261127/REPORT.md',OUT/'wave7_seed_diversity_20261127/REPORT.md',OUT/'wave8_new_foundation_recurrence_20261127/REPORT.md',ROOT/'src/HP6_TRAINING_DIAGNOSTICS.md',E/'deep-research-report.md']
    old=OUT/'wave2/preprocess/HP-W2-032_res252_fold4/metrics.json';assert old.exists()
    dump(R/'audit.json',dict(strict_sha256=sha(STRICT),n=len(d),groups=int(d.group.nunique()),references=refs,prior_reports={str(p):sha(p) for p in prior},prior_252_frozen_probe=j(old),prior_objectives='Wave7 curriculum/seed/early stop and diagnostics uniform/neighbor smoothing rejected for HP6; no prior HP6 supervised contrastive adaptation found in source/report inventory. Wave6 radial, HP8 and perm rejected. Wave8 DINOv3/recurrence rejected.',deep_research='Generic representation and symmetry useful; astronomy-specific weights and provenance matching prohibited here.',logbook='27 Nov validation split: class coverage and representative validation; 26 Nov inspect data; 25 Nov understand AI-generated work. Live 28 Nov entry placeholder.',small_r50_training_quartile=cuts,acquisition_modes='Archived label-free X58 native sky texture modes A/B/C, descriptive only; not fitted or used to train HP.',external_sha256=sha(E/'receipt.json'),source_revision=git('rev-parse','HEAD'),source_hash=sha(S),free_gib=shutil.disk_usage(R).free/2**30))
    print('AUDIT PASS',len(d),flush=True)
def protocol():
    p=dict(strict_sha256=sha(STRICT),source_sha256=sha(S),baseline='Wave5 fold-specific HP6 seed42 epoch20',resolutions=RES,conditions=CONDS,primary_ensemble='0.5 HP + 0.5 archived Shared C4 seed43',secondary_ensembles=['equal ResGC4 N0','equal ResGC4 N2'],gates=G,selection='Both 252 and 280 inference-only four-fold pooled screens; positive signal requires all gates and >=2 of folds1-3 ensemble gains; prefer 252 if both pass. Higher-res retraining only one candidate, fold4 then 1-3 if screen passes and budget. Otherwise one CE + supervised contrastive objective; no rescue tuning. 336 deferred unless additional resource/time headroom after core work; no upsampling claims.',bootstrap='2000 fold-stratified safety-family resamples, conditional on checkpoints; exploratory resolution selection, not independent confirmation',training=dict(seed=42,epochs=20,batch=32,lr_backbone=3e-5,lr_head=.001,wd=.01,dropout=.1,warmup=2,clip=1.,geometry='same random C4',resolution_micro=8,objective_micro=16,auxiliary='CE + 0.1 supervised contrastive normalized CLS, T=.1, positives same label among microbatch; exclude self and no-positive anchors; no class-dependent sampling; no added head parameters'),budget=dict(wall_hours=8,min_free_gib=6,thermal_stop=90,cooldown=84),scope='strict development only; no final/test, uploads, commit, push')
    if (R/'protocol.json').exists():assert j(R/'protocol.json')==p
    else:dump(R/'protocol.json',p)
def transform(a,id,c):
    if c=='identity':return a
    if c.startswith('blur_'):return T.blur(a,float(c[5:]))
    if c.startswith('perm_'):return T.permute(a,c[5:])
    assert c=='mixture_A'
    r=np.random.default_rng(int.from_bytes(hashlib.sha256(f'psB|mixA|{id}'.encode()).digest()[:8],'little'));s=[]
    if r.random()<.5:s.append(('gamma',float(np.exp(r.uniform(np.log(.5),np.log(2))))))
    if r.random()<.3:s.append(('blur',float(r.uniform(.5,1.5))))
    if r.random()<.3:s.append(('saturation',float(np.exp(r.uniform(np.log(.5),np.log(2))))))
    if r.random()<.5:s.append(('permute',['RBG','GRB','GBR','BRG','BGR'][r.integers(5)]))
    return T.apply(a,s)
def raw(id):
    with Image.open(ROOT/'data/train'/f'{id}.png') as im:
        assert im.size==(256,256) and im.mode=='RGB';return np.asarray(im).copy()
def render(a,res):
    b=np.asarray(Image.fromarray(a).resize((res,res),Image.Resampling.BICUBIC),np.float32)/255
    return torch.from_numpy(((b-MEAN)/STD).transpose(2,0,1).copy())
def model(f,kind='archive'):
    q=W5/'train/six_block'/f'fold{f}' if kind=='archive' else R/'train'/kind/f'fold{f}'
    m=j(q/'metrics.json');assert sha(q/'final.pt')==m['checkpoint_sha256']
    net,meta=new(SPECS['six_block']);ck=torch.load(q/'final.pt',map_location='cpu',weights_only=True);assert ck['epoch']==20;net.restore(ck['state']);net.eval();return net,q,m
def predict(net,d,res,c,out,cksha):
    out.mkdir(parents=True,exist_ok=True);p=out/f'{c}.csv';m=out/f'{c}.json'
    if m.exists():a=j(m);assert sha(p)==a['sha256'] and a['checkpoint_sha256']==cksha;return checked(p,d)
    cool();reset();sync();t=time.perf_counter();x=torch.stack([render(transform(raw(i),i,c),res) for i in d.id]);ls=[];micro=8 if res>224 else 16;peak=0
    with torch.inference_mode():
        for k in range(0,len(d),micro):
            if k%(micro*10)==0:peak=max(peak,check().get('temperature_c',0))
            a=x[k:k+micro].to(DEVICE);v=[]
            for rot in range(4):
                b=torch.rot90(a,rot,(-2,-1));z=prefix(net.model,b,6);assert z.shape==(len(a),1+(res//14)**2,768);v.append(net(z).cpu().numpy())
            ls.append(np.stack(v,1))
    sync();l=np.concatenate(ls);z=aggregate(l,'prob');assert np.isfinite(z).all() and np.allclose(z.sum(1),1,atol=1e-5)
    a=d[COLS].copy();a[PC]=z;a.to_csv(p,index=False);np.savez_compressed(out/f'{c}_logits.npz',ids=d.id.to_numpy(dtype=str),logits=l)
    h=hardware();assert h.get('temperature_c',0)<90
    dump(m,dict(condition=c,resolution=res,patch_grid=res//14,token_count=1+(res//14)**2,sha256=sha(p),checkpoint_sha256=cksha,seconds=time.perf_counter()-t,hardware=h,observed_peak_temperature=max(peak,h.get('temperature_c',0)),metrics=enrich(score(d,z)),preprocess='native uint8 condition then bicubic resize then ImageNet normalization; C4 mean softmax'))
    print('PRED',out.relative_to(R),c,score(d,z)['weighted_f1'],flush=True);return z
def qualify_inference():
    d=load_strict();v=d[d.fold.eq(4)].reset_index(drop=True);net,q,m=model(4);r=[]
    for res in RES:
        check();reset();sync();t=time.perf_counter();x=torch.stack([render(raw(i),res) for i in v.id.iloc[:8]]).to(DEVICE)
        with torch.inference_mode():
            full=net.model.forward_features(x)['x_norm_clstoken'];z=prefix(net.model,x,6);split=tail(net.model,z,6)[:,0];assert z.shape==(8,1+(res//14)**2,768);assert torch.allclose(full,split,atol=2e-5,rtol=2e-5)
            y=net(z);assert y.shape==(8,10) and torch.isfinite(y).all();delta=float((full-split).abs().max())
        sync();r.append(dict(res=res,tokens=z.shape[1],max_cls_error=delta,seconds=time.perf_counter()-t,hardware=hardware()))
    dump(R/'qualification/inference.json',r);print('INFERENCE QUALIFIED',r,flush=True)
def run_resolution():
    d=load_strict()
    # clean first, all folds/resolutions; then matched fixed corruptions
    for c in CONDS:
        for f in (4,1,2,3):
            va=d[d.fold.eq(f)].reset_index(drop=True);net,q,m=model(f)
            for res in RES:
                status('resolution_inference',fold=f,resolution=res,condition=c)
                z=predict(net,va,res,c,R/'inference'/str(res)/f'fold{f}',m['checkpoint_sha256'])
                if res==224 and c=='identity':
                    old=checked(q/'probabilities.csv',va);err=float(abs(z-old).max());assert np.allclose(z,old,atol=2e-5,rtol=2e-5) and np.array_equal(z.argmax(1),old.argmax(1)),err
                    dump(R/'inference'/str(res)/f'fold{f}'/'reference_replay.json',dict(max_abs=err,all_argmax_equal=True))
            del net;torch.cuda.empty_cache()
        if c=='identity':publish('01_clean_resolution',[R/'inference',R/'qualification/inference.json'])
def probs(kind,folds,c,d):
    parts=[]
    for f in folds:
        v=d[d.fold.eq(f)].reset_index(drop=True);p=(R/'inference'/kind/f'fold{f}' if kind.isdigit() else R/'trained_bench'/kind/f'fold{f}')/f'{c}.csv';q=v[COLS].copy();q[PC]=checked(p,v);parts.append(q)
    return pd.concat(parts).set_index('id').loc[d.id,PC].to_numpy()
def compare(kind,folds,tag):
    d=load_strict();d=d[d.fold.isin(folds)].reset_index(drop=True);w=draws(d);out=R/'analysis'/tag;out.mkdir(parents=True,exist_ok=True);result={}
    strata=pd.read_csv(R/'morphology_strata.csv').set_index('id').loc[d.id].reset_index();assert strata.id.equals(d.id)
    for c in CONDS:
        a=probs('224',folds,c,d);b=probs(kind,folds,c,d);ma=enrich(score(d,a));mb=enrich(score(d,b));wa,fa=boot(d,a,w);wb,fb=boot(d,b,w)
        rec=dict(base=ma,candidate=mb,delta=mb['weighted_f1']-ma['weighted_f1'],ci95=ci(wb-wa),class_f1_delta_ci95=np.quantile(fb-fa,[.025,.975],axis=0).T.tolist(),harm_rescue=rescue(d,a,b),ensembles={},strata={})
        q=d[COLS].copy();q[PC]=b;q.to_csv(out/f'{c}.csv',index=False)
        for arm in ARMS:
            x=external(d,c,arm);pa=.5*(a+x);pb=.5*(b+x);ea=score(d,pa);eb=score(d,pb);ba,_=boot(d,pa,w);bb,_=boot(d,pb,w)
            rec['ensembles'][arm]=dict(base=ea['weighted_f1'],candidate=eb['weighted_f1'],delta=eb['weighted_f1']-ea['weighted_f1'],ci95=ci(bb-ba),fold_deltas={str(f):score(d[d.fold.eq(f)],pb[d.fold.eq(f)])['weighted_f1']-score(d[d.fold.eq(f)],pa[d.fold.eq(f)])['weighted_f1'] for f in folds},**rescue(d,pa,pb))
        for name,mask in [('small',strata.small.to_numpy()),('not_small_valid',(~strata.small & strata.seg_fail.eq(0)).to_numpy()),('seg_fail',strata.seg_fail.ne(0).to_numpy())]+[(f'mode_{v}',strata['mode'].eq(v).to_numpy()) for v in ['A','B','C']]:
            if mask.sum():rec['strata'][name]=dict(n=int(mask.sum()),base_accuracy=float((a[mask].argmax(1)==d.label.to_numpy()[mask]).mean()),candidate_accuracy=float((b[mask].argmax(1)==d.label.to_numpy()[mask]).mean()),base_f1=score(d[mask],a[mask])['weighted_f1'],candidate_f1=score(d[mask],b[mask])['weighted_f1'])
        result[c]=rec
    c=result['identity'];base=c['base'];can=c['candidate'];ens=c['ensembles'];criteria=dict(primary=ens['shared']['delta']>=G['ensemble_gain'],clean=c['delta']>=-G['clean_drop'],macro=can['macro_f1']-base['macro_f1']>=-G['macro_drop'],nll=can['nll']-base['nll']<=G['nll_increase'],class0_recall=can['per_class']['0']['recall']-base['per_class']['0']['recall']>=-G['class0_recall_drop'],classes_0_6_7=all(can['per_class'][str(k)]['f1-score']-base['per_class'][str(k)]['f1-score']>=-G['class_f1_drop'] for k in [0,6,7]),minority=all(can['per_class'][str(k)]['recall']>=base['per_class'][str(k)]['recall']-.15 for k in range(10) if base['per_class'][str(k)]['support']>=15),secondary=all(ens[k]['delta']>=-G['secondary_ensemble_drop'] for k in ARMS[1:]),mix=result['mixture_A']['delta']>=-G['mix_drop'],blur=result['blur_1.5']['delta']>=-G['blur_drop'],mix_ensemble=result['mixture_A']['ensembles']['shared']['delta']>=-G['mix_drop'])
    if len(folds)==4:criteria['new_folds']=sum(ens['shared']['fold_deltas'][str(f)]>0 for f in (1,2,3))>=2
    r=dict(kind=kind,folds=folds,n=len(d),groups=int(d.group.nunique()),complete_oof=len(folds)==4,criteria={k:bool(v) for k,v in criteria.items()},passed=bool(all(criteria.values())),conditions=result,scope='inference distribution shift' if kind.isdigit() else 'matched development retraining')
    dump(out/'analysis.json',r);print('COMPARE',tag,'clean',c['delta'],'primary blend',ens['shared']['delta'],'pass',r['passed'],flush=True);return r
def supcon(z,y):
    # Within each original 16-image microbatch; no extra views/labels.
    z=F.normalize(z,dim=-1);a=z@z.T/.1;eye=torch.eye(len(z),dtype=torch.bool,device=z.device);pos=(y[:,None]==y[None,:])&~eye;valid=pos.any(1)
    if not valid.any():return z.sum()*0
    logden=torch.logsumexp(a.masked_fill(eye,float('-inf')),1);return -((a-logden[:,None]).masked_fill(~pos,0).sum(1)[valid]/pos.sum(1)[valid]).mean()
def train(kind,res,f,qual=False):
    d=load_strict();tr=np.flatnonzero(d.fold.ne(f));va=np.flatnonzero(d.fold.eq(f));assert set(d.group.iloc[tr]).isdisjoint(d.group.iloc[va]);s=dict(SPECS['six_block']);micro=16 if res==224 else 8;s['micro']=micro
    out=R/('qualification' if qual else 'train')/kind/f'fold{f}';out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists():return j(out/'metrics.json')
    seed_all(42);net,meta=new(s);opt,sch,steps=optimizer(net,len(tr),s);frozen=frozen_digest(net);initial=net.train_state();cache=None;ix=None
    if res==224:
        path,cm,ids,cache=cache_info(6);ix=pd.Index(ids.id).get_indexer(d.id);assert (ix>=0).all()
    else:
        # Only RGB images in RAM, not patch tokens. Stream exact prefix.
        bank={int(i):render(raw(d.id.iloc[i]),res) for i in tr}
    c=dict(kind=kind,res=res,fold=f,seed=42,epochs=20,spec=s,strict_sha256=sha(STRICT),protocol_sha256=sha(R/'protocol.json'),pretrained=meta,source_sha256=sha(S),objective='CE+.1*SupCon' if kind=='metric224' else 'hard CE',effective_batch=32,optimizer='Wave5 exact AdamW and schedule',prefix_cache_sha256=cm['prefix_sha256'] if cache is not None else None,trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad))
    if (out/'config.json').exists():assert j(out/'config.json')==c
    else:dump(out/'config.json',c);d.iloc[tr].to_csv(out/'training_membership.csv',index=False);d.iloc[va].to_csv(out/'evaluation_membership.csv',index=False)
    hist=[];first=0;last=out/'last.pt'
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=True);assert ck['config']==c;net.restore(ck['state']);opt.load_state_dict(ck['optimizer']);sch.load_state_dict(ck['scheduler']);hist=ck['history'];first=ck['epoch'];del ck
    for ep in range(first,1 if qual else 20):
        cool();check();seed_all(42+ep+1000);rng=np.random.default_rng(42+ep+1000);ii=rng.permutation(tr);views=rng.integers(0,4,len(ii))
        if qual:ii=ii[:256];views=views[:256]
        net.train();reset();sync();t=time.perf_counter();mon=EpochMonitor(True);mon.start();ce=0.;aux=0.;up=0;ex=0;anchors=0
        for k in range(0,len(ii),32):
            if k%320==0:check()
            batch=ii[k:k+32];opt.zero_grad(set_to_none=True)
            for l in range(0,len(batch),micro):
                v=batch[l:l+micro];rot=views[k+l:k+l+len(v)]
                if cache is not None:z=tensor_batch(cache,ix[v],rot,DEVICE)
                else:z=prefix(net.model,torch.stack([torch.rot90(bank[int(i)],int(r),(-2,-1)) for i,r in zip(v,rot)]).to(DEVICE),6)
                y=torch.from_numpy(d.label.to_numpy()[v]).long().to(DEVICE);feat=tail(net.model,z,6)[:,0];logits=net.head(feat);cl=F.cross_entropy(logits,y,reduction='sum');al=supcon(feat,y) if kind=='metric224' else cl*0;loss=(cl+.1*al*len(v))/len(batch);assert torch.isfinite(loss);loss.backward();ce+=float(cl.detach());aux+=float(al.detach())*len(v);ex+=len(v)
                if kind=='metric224':anchors+=int(((y[:,None]==y[None,:]).sum(1)>1).sum())
            check_gradients(net);torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1.,error_if_nonfinite=True);opt.step();sch.step();up+=1
        sync();secs=time.perf_counter()-t;h=hardware();h.update(mon.finish());hist.append(dict(epoch=ep+1,ce=ce/ex,aux=aux/ex,positive_anchors=anchors,exposures=ex,updates=up,seconds=secs,hardware=h));assert ex==len(ii)
        if qual:
            assert up==8 and frozen_digest(net)==frozen and all((v!=initial[k]).any() for k,v in net.train_state().items())
            safe=h['peak_reserved_mib']<torch.cuda.get_device_properties(0).total_memory/2**20-256 and h.get('temperature_max_c',0)<90;v=dict(qualified=bool(safe),estimated_fold_seconds=secs/8*steps*20,history=hist,config=c);dump(out/'metrics.json',v);return v
        torch_atomic(dict(state=net.train_state(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),epoch=ep+1,history=hist,config=c),last);dump(out/'history.json',hist);print('TRAIN',kind,f,hist[-1],flush=True)
        assert h.get('temperature_max_c',0)<90
    assert frozen_digest(net)==frozen and all((v!=initial[k]).any() for k,v in net.train_state().items());torch_atomic(dict(state=net.train_state(),epoch=20,config=c),out/'final.pt');ck=torch.load(out/'final.pt',map_location='cpu',weights_only=True);net.restore(ck['state']);assert all(torch.equal(v,ck['state'][k]) for k,v in net.train_state().items())
    m=dict(checkpoint_sha256=sha(out/'final.pt'),history=hist,seconds=sum(x['seconds'] for x in hist),exposures=sum(x['exposures'] for x in hist),updates=sum(x['updates'] for x in hist),frozen_unchanged=True,restore_exact=True);assert m['exposures']==20*len(tr) and m['updates']==20*steps;dump(out/'metrics.json',m)
    return m
def trained_bench(kind,res,f):
    d=load_strict();va=d[d.fold.eq(f)].reset_index(drop=True);net,q,m=model(f,kind)
    for c in CONDS:status('trained_benchmark',candidate=kind,fold=f,condition=c);predict(net,va,res,c,R/'trained_bench'/kind/f'fold{f}',m['checkpoint_sha256'])
    del net;torch.cuda.empty_cache()
def publish(tag,paths):
    p=R/'milestones'/f'{tag}.json'
    if p.exists():return
    names=set()
    for x in paths:
        if x.is_dir():names.update(str(q.relative_to(R)) for q in x.rglob('*') if q.is_file() and q.name!='last.pt')
        elif x.exists():
            if x.name in ('REPORT.md','results.json','summary.csv','resource_benchmarks.csv'):
                q=R/'snapshots'/tag/x.name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(x,q);names.add(str(q.relative_to(R)))
            else:names.add(str(x.relative_to(R)))
    dump(p,dict(tag=tag,strict_sha256=sha(STRICT),files={n:sha(R/n) for n in sorted(names)}));print('MILESTONE',tag,len(names),flush=True)
def report(final=False,error=None):
    rows=[]
    for p in sorted((R/'analysis').glob('*/analysis.json')):
        a=j(p);c=a['conditions']['identity'];rows.append(dict(tag=p.parent.name,kind=a['kind'],folds=a['folds'],complete_oof=a['complete_oof'],clean=c['candidate']['weighted_f1'],macro=c['candidate']['macro_f1'],clean_delta=c['delta'],primary_blend=c['ensembles']['shared']['candidate'],primary_delta=c['ensembles']['shared']['delta'],primary_ci95=c['ensembles']['shared']['ci95'],mix=a['conditions']['mixture_A']['candidate']['weighted_f1'],class0=c['candidate']['per_class']['0']['f1-score'],class6=c['candidate']['per_class']['6']['f1-score'],class7=c['candidate']['per_class']['7']['f1-score'],passed=a['passed'],criteria=a['criteria']))
    dump(R/'results.json',dict(final=final,error=error,rows=rows,scope='strict development only; inference-only scores do not establish matched retraining benefit'))
    pd.DataFrame(rows).to_csv(R/'summary.csv',index=False)
    fit=[]
    for p in sorted(R.glob('train/*/*/metrics.json')):
        m=j(p);fit.append(dict(run=str(p.parent.relative_to(R)),seconds=m['seconds'],exposures=m['exposures'],updates=m['updates'],peak_reserved=max(h['hardware']['peak_reserved_mib'] for h in m['history']),max_temp=max(h['hardware']['temperature_max_c'] for h in m['history'])))
    pd.DataFrame(fit).to_csv(R/'resource_benchmarks.csv',index=False)
    r=['# HP Wave 9 — spatial resolution and representation specialisation',f'Status: {"bounded programme finished" if final else "interim"}; blocker: {error or "none"}','## Prior evidence','Wave5 HP6 strict .816131; Wave6 permutation/radial/HP8 failed gates; Wave7 seed/curriculum/early stop rejected; Wave8 frozen DINOv3, recurrence and limited adaptation failed ensemble gate. Existing 252px frozen radial probe is not an HP6 resolution experiment. HP6 training diagnostics: hard epoch20 best; smoothing and weight averaging not repeated. Deep Research astronomy-specific recommendations excluded by rules. Instructor logbook emphasizes fair class-balanced representative validation and inspecting data.','## Protocol','All fold-specific original HP6 checkpoints, strict 2104/2097 safety groups. 224 reference, 252/280 native-space transforms then bicubic resizing and interpolated positional embedding; 336 deferred to preserve eight-hour budget. Upsampling cannot create new physical information. Equal Shared C4 primary, equal ResGC4/N0 and N2 secondary. X58 permutation preprocessing differs; raw mixture/blur matched, no claim of exact normalized pixels. Small size = training-fold quartile R50 among valid segmentations, modes from archived label-free texture analysis.','## Measured comparisons',json.dumps(rows,indent=2),'## Resources',json.dumps(fit,indent=2),'## Conclusions']
    rr=[x for x in rows if x['kind'].isdigit()];aa=[x for x in rows if x['kind']=='metric224']
    r.append('Resolution bottleneck: '+('inference-only positive signal, not proof of training benefit' if any(x['passed'] for x in rr) else 'no passing measured resolution signal' if len(rr)==2 else 'not yet established; incomplete conditions'))
    r.append('Auxiliary metric objective: '+('passed exploratory/confirmation gate' if any(x['passed'] for x in aa) else 'did not pass measured gate' if aa else 'not executed or incomplete (see status)'))
    r+=['Only complete OOF and confirmed gates support new recipe; no competition fitting authorized. See analysis/*/analysis.json for strata, per-class metrics, paired intervals, rescue/harm and probabilities.','## Reproduction','uv run --locked --no-sync python -u src/hp_wave9_spatial.py (fresh isolated root or resume existing immutable artifacts). See protocol.json and source snapshot.']
    (R/'REPORT.md').write_text('\n\n'.join(r)+'\n')
def main():
    assert DEVICE.type=='cuda';torch.set_num_threads(4)
    with (R/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);status('audit');audit();protocol();shutil.copyfile(S,R/'hp_wave9_spatial.py');(R/'reproduce.md').write_text('From HP root: uv run --locked --no-sync python -u src/hp_wave9_spatial.py. Uses strict Wave5 and verified external artifacts; fresh run requires new output root. No final/test data.\n')
        publish('00_protocol',[R/'protocol.json',R/'audit.json',R/'morphology_strata.csv',R/'hp_wave9_spatial.py',R/'reproduce.md',E/'receipt.json'])
        error=None
        try:
            status('qualify_inference');qualify_inference();run_resolution()
            results=[compare(str(r),[1,2,3,4],f'resolution_{r}_oof') for r in [252,280]];report();publish('02_resolution_oof',[R/'analysis',R/'inference',R/'REPORT.md',R/'results.json',R/'summary.csv'])
            wins=[r for r,a in zip([252,280],results) if a['passed']];res=wins[0] if wins else 224;kind=f'retrain{res}' if wins else 'metric224'
            status('qualify_training',candidate=kind);q=train(kind,res,4,qual=True);dump(R/'training_decision.json',dict(candidate=kind,qualification=q,resolution_screen_passed=bool(wins)))
            if q['qualified'] and time.monotonic()+q['estimated_fold_seconds']+1200<DEADLINE and shutil.disk_usage(R).free>7*2**30:
                status('training',candidate=kind,fold=4);train(kind,res,4);trained_bench(kind,res,4);a=compare(kind,[4],kind+'_screen');report();publish('03_training_screen',[R/'train'/kind/'fold4',R/'trained_bench'/kind/'fold4',R/'analysis'/(kind+'_screen'),R/'training_decision.json'])
                if a['passed']:
                    for f in (1,2,3):
                        if time.monotonic()+q['estimated_fold_seconds']+1200>=DEADLINE or shutil.disk_usage(R).free<7*2**30:break
                        status('training',candidate=kind,fold=f);train(kind,res,f);trained_bench(kind,res,f);publish(f'04_{kind}_fold{f}',[R/'train'/kind/f'fold{f}',R/'trained_bench'/kind/f'fold{f}'])
                    if all((R/'trained_bench'/kind/f'fold{f}'/'identity.json').exists() for f in (1,2,3,4)):compare(kind,[1,2,3,4],kind+'_oof')
            else:dump(R/'training_skipped.json',dict(reason='qualification or budget/disk guard',candidate=kind))
        except Exception as e:error=repr(e);traceback.print_exc();dump(R/'failure.json',dict(error=error,traceback=traceback.format_exc()))
        report(True,error)
        # Hash completed output files, not historical artifacts or huge resume checkpoints.
        paths=[p for p in R.rglob('*') if p.is_file() and p.name not in ['SHA256SUMS','controller.lock','status.json'] and 'external' not in p.relative_to(R).parts and p.name!='last.pt']
        (R/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(R)}\n' for p in sorted(paths)))
        publish('99_final',[R/'REPORT.md',R/'results.json',R/'summary.csv',R/'resource_benchmarks.csv',R/'SHA256SUMS',R/'analysis',R/'training_decision.json',R/'training_skipped.json',R/'failure.json'])
        status('complete' if error is None else 'bounded_stop',error=error);print('WAVE9 FINISHED',error,flush=True)
if __name__=='__main__':main()
