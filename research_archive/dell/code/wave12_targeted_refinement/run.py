"""Sequential targeted refinement using immutable Wave11 worker; development only."""
import os,sys,json,subprocess,time
from pathlib import Path
ROOT=Path(os.environ['WAVE10_ROOT']).resolve()
RUN=ROOT/'outputs/runs/dell/wave11_foundation_optimization_20261128'
OUT=RUN/'next_refinement_20261129'
SNAP=RUN/'phase2/source'
sys.path[:0]=[str(SNAP),str(RUN/'source')]
import numpy as np,pandas as pd,torch
import core as C,worker as W,scoring as S,robust as R,ensemble as E
P='7d569c8f326e5ed8c4a81c5fb49a8b3c34cfec1dcbd127a9e26dcf9280f70d4f'
ARMS={'full224_seed43':(43,224),'full224_seed44':(44,224),'full256_seed42':(42,256)}
FOLDS=(1,4,2,3)
CONDS=('clean_d4',*C.ROBUST)
FROZEN=RUN/'phase2/jobs/D2_full'
S5=RUN/'final_s_next/S-next-5_validation'
def status(**kwargs):
    d=C.read(OUT/'status.json');d.update(kwargs,updated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),deadline=None,uploaded=False);C.write(OUT/'status.json',d)
def verify_source():
    C.verify(OUT/'PROTOCOL.md',P)
    hashes=C.read(SNAP/'hashes.json');ready=C.read(ROOT/'src/wave11_foundation/READY')['files']
    for n,h in hashes.items():C.verify(SNAP/n,h);C.check(ready[n]==h,'snapshot differs from READY')
    for n in ('robust.py','ensemble.py'):C.verify(RUN/'source'/n,ready[n])
    C.immutable(OUT/'contract.json',dict(protocol=P,source=C.sha(Path(__file__)),historical_source=hashes,arms={k:list(v) for k,v in ARMS.items()},manifest=C.MANIFEST_SHA,conditions=list(CONDS),folds=list(FOLDS)))
    return C.development()
def load_fold(p,m,f):
    cfg=C.read(p/'config.json');rec=C.read(p/'completion.json')
    C.check(rec['config']==cfg and cfg['fold']==f and cfg['manifest_sha256']==C.MANIFEST_SHA,'fold config mismatch')
    for n,h in rec['files'].items():C.verify(p/n,h)
    R.same_membership(p/'training_membership.csv',m[m.fold!=f]);R.same_membership(p/'evaluation_membership.csv',m[m.fold==f])
    return {k:S.load(p/f'{k}.csv',m[m.fold==f]) for k in CONDS}
def collect(path,m):
    result={k:np.empty((len(m),10)) for k in CONDS}
    for f in FOLDS:
        d=load_fold(path/f'fold{f}',m,f)
        for k,v in d.items():result[k][m.fold.to_numpy()==f]=v
    return result
def patch_worker(arm):
    seed,size=ARMS[arm];W.SEED=seed
    orig=W.resize
    if size==256:
        def native(pixels,extract):
            C.check(pixels.ndim==4 and pixels.shape[1:]==(256,256,3),'native256 shape')
            return np.ascontiguousarray(pixels)
        W.resize=native
    return dict(depth=4,refinement_protocol=P,refinement_source=C.sha(Path(__file__)),input_size=size,seed_override=seed)
def child():
    arm,kind,fold,fd=sys.argv[2:];fold=int(fold);fd=int(fd);verify_source()
    recipe=patch_worker(arm)
    W.run(kind,recipe,fold,OUT/'jobs'/arm/('qualify' if kind=='qualify' else f'fold{fold}'),'xpu',fd)
def launch(arm,kind,fold,fd):
    d=OUT/'jobs'/arm/('qualify' if kind=='qualify' else f'fold{fold}');d.mkdir(parents=True,exist_ok=True)
    status(stage='running',active=f'{arm}:{kind}:{fold}')
    with (d/'worker.log').open('a') as log:
        ret=subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker',arm,kind,str(fold),str(fd)],pass_fds=(fd,),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
    C.check(ret==0,f'{arm} {kind} {fold} failed; see {d}/worker.log')
def selective(m):
    """Replay saved S5 development batches, never read test images; fold-only F fit."""
    out={k:np.empty((len(m),10)) for k in CONDS};base={k:np.empty((len(m),10)) for k in CONDS};coverage={}
    extract,_=C.historical()
    for f in FOLDS:
        p=S5/f'fold{f}';part=m[m.fold==f].reset_index(drop=True);helper_path=R.BOOT/f'fold{f}'/'permutation_model.json'
        R.verify_fold(helper_path.parent,f,m);helper=C.read(helper_path)
        contract=C.read(p/'contract.json')
        C.check(contract['helper']==C.sha(helper_path) and contract['checkpoint']==C.read(FROZEN/f'fold{f}'/'completion.json')['files']['final.pt'],'S5 source mismatch')
        values={k:[] for k in CONDS};masklist={k:[] for k in CONDS}
        for j in range(0,len(part),32):
            ids=part.id.iloc[j:j+32].to_numpy(str)
            path=p/'batches'/f'{j:05}.npz';C.verify(path,C.read(path.with_suffix('.json'))['sha256'])
            raw=W.read_images(ids,ROOT/'data/train')
            with np.load(path,allow_pickle=False) as a:
                C.check(np.array_equal(a['id'],ids),'S5 batch id mismatch')
                for cond in CONDS:
                    obs=W.corrupt(raw,ids,cond,extract) if cond=='mixture_A' else R.permute(raw,'RGB' if cond=='clean_d4' else cond[5:])
                    post=R.posterior_features(np.stack([R.features(im) for im in obs]),helper)
                    mask=(post.max(1)>=.8)&(post.argmax(1)!=0)
                    arr=a[cond];C.check(arr.shape==(len(ids),2,10),'S5 cache shape')
                    values[cond].append(arr);masklist[cond].append(mask)
        coverage[str(f)]={}
        for cond in CONDS:
            a=np.concatenate(values[cond]);mask=np.concatenate(masklist[cond])
            for i,mode in enumerate(('original_d4','soft_conf_tta')):
                expected=S.load(p/f'{cond}__{mode}.csv',part);C.check(np.allclose(a[:,i],expected,atol=1e-6),'S5 cached prediction replay')
            use=np.where(mask[:,None],a[:,1],a[:,0]);out[cond][m.fold==f]=use;base[cond][m.fold==f]=a[:,0];coverage[str(f)][cond]=float(mask.mean())
    C.write(OUT/'selective_coverage.json',coverage)
    return out,base
def fixed(arrays,weights=None):
    if weights is None:weights=[1/len(arrays)]*len(arrays)
    return {k:E.fixed_mix([x[k] for x in arrays],weights,False) for k in CONDS}
def evaluate(m,models,ref,select_base=None):
    hp={c:S.member('HP6',c) for c in CONDS};res={c:S.member('ResN2',c) for c in CONDS};old={c:S.member('D2',c) for c in CONDS}
    y=m.label.to_numpy();fold=m.fold.to_numpy();groups=m.group.to_numpy()
    joint=(hp['clean_d4'].argmax(1)!=y)&(res['clean_d4'].argmax(1)!=y)&(old['clean_d4'].argmax(1)!=y)
    C.check(int(joint.sum())==203,'joint error membership changed')
    st=pd.read_csv(RUN/'detail_context/strata.csv').set_index('id').loc[m.id]
    result={};rows=[];strata=[]
    for name,p in models.items():
        baseline=select_base if name=='selective_rgb' else ref
        if baseline is None:baseline=ref
        for mode in ('arithmetic','geometric'):
            geo=mode=='geometric';r={c:E.fixed_mix([hp[c],baseline[c]],[.5,.5],geo) for c in CONDS};q={c:E.fixed_mix([hp[c],p[c]],[.5,.5],geo) for c in CONDS}
            key=name+'__'+mode;report={}
            for scope,mask in [('pooled',np.ones(len(m),bool)),('screen',np.isin(fold,[1,4])),('confirmation',np.isin(fold,[2,3]))]:
                a,b=q['clean_d4'].argmax(1),r['clean_d4'].argmax(1)
                sm=S.metrics(y[mask],p['clean_d4'][mask]);sr=S.metrics(y[mask],baseline['clean_d4'][mask]);em=S.metrics(y[mask],q['clean_d4'][mask]);er=S.metrics(y[mask],r['clean_d4'][mask])
                saved=(a==y)&(b!=y)&mask;broken=(a!=y)&(b==y)&mask
                robust=float(np.mean([S.metrics(y[mask],p[c][mask])['weighted']-S.metrics(y[mask],baseline[c][mask])['weighted'] for c in C.ROBUST]))
                e_rob=float(np.mean([S.metrics(y[mask],q[c][mask])['weighted']-S.metrics(y[mask],r[c][mask])['weighted'] for c in C.ROBUST]))
                report[scope]=dict(standalone=sm,ensemble=em,reference=er,delta=em['weighted']-er['weighted'],macro_delta=em['macro']-er['macro'],standalone_delta=sm['weighted']-sr['weighted'],robustness=robust,ensemble_robustness=e_rob,joint_rescues=int((saved&joint).sum()),joint_breaks=int((broken&joint).sum()),joint_net=int((saved&joint).sum()-(broken&joint).sum()),all_rescues=int(saved.sum()),all_breaks=int(broken.sum()),paired_ci=S.paired(y[mask],a[mask],b[mask],groups[mask]))
                if scope=='pooled':
                    for col in ('size_bin','blur_bin','acquisition_proxy','nearby_bin','faint_bin'):
                        for level in st[col].unique():
                            sub=st[col].to_numpy()==level
                            strata.append(dict(candidate=key,stratum=col,level=level,n=int(sub.sum()),joint_n=int((joint&sub).sum()),joint_rescues=int((saved&joint&sub).sum()),joint_breaks=int((broken&joint&sub).sum()),ensemble=S.metrics(y[sub],q['clean_d4'][sub])['weighted'],reference=S.metrics(y[sub],r['clean_d4'][sub])['weighted']))
            a,b=report['pooled'],report['confirmation']
            safe=all(x['delta']>=-.002 and x['macro_delta']>=-.005 for x in (a,b))
            gates=[]
            if a['delta']>=.003 and b['delta']>0:gates.append('ensemble')
            if safe and a['joint_net']>=5 and b['joint_net']>0:gates.append('joint_recovery')
            if safe and all(x['robustness']>=.015 and x['standalone_delta']>=-.005 and x['ensemble_robustness']>0 for x in (a,b)):gates.append('robustness')
            report['promoted']=gates;result[key]=report
            rows.append(dict(candidate=key,standalone=a['standalone']['weighted'],ensemble=a['ensemble']['weighted'],delta=a['delta'],confirm_delta=b['delta'],robustness=a['robustness'],ensemble_robustness=a['ensemble_robustness'],joint_net=a['joint_net'],confirm_joint_net=b['joint_net'],gates=';'.join(gates)))
            pred=OUT/'oof'/key;pred.mkdir(parents=True,exist_ok=True)
            for c in CONDS:W.probabilities(pred/f'{c}.csv',m,q[c])
    C.write(OUT/'results.json',dict(joint_wrong=203,results=result));C.atomic(OUT/'summary.csv',pd.DataFrame(rows).sort_values('ensemble',ascending=False).to_csv(index=False));C.atomic(OUT/'stratified.csv',pd.DataFrame(strata).to_csv(index=False))
    C.atomic(OUT/'REPORT.md','# Targeted refinement results\nStrict OOF, no leaderboard tuning, no final fitting/test inference. Joint errors = 203.\n\n'+pd.DataFrame(rows).sort_values('ensemble',ascending=False).to_csv(index=False)+'\nNew final fits require exact authorization. S-next-4 awaits verified final ResGC4/N2 receipt.\n')
    return rows
def audit_x58():
    f=RUN/'final_s_next/resgc4_final_receipt.json';state='receipt_present_requires_verification' if f.exists() else 'missing_exact_final_ResGC4_N2_receipt'
    C.write(OUT/'x58_status.json',dict(state=state,receipt=str(f),previous_final_status=C.read(RUN/'final_s_next/status.json')['candidates']['S-next-4']))
def main():
    m=verify_source();audit_x58()
    ref=collect(FROZEN,m);old={c:S.member('D2',c) for c in CONDS}
    if '--preflight' in sys.argv:
        a=np.zeros((2,256,256,3),dtype=np.uint8);patch_worker('full256_seed42');assert np.array_equal(W.resize(a,None),a)
        print('PREFLIGHT PASS: strict 2104/2097; exact archived D2 full folds and source; native256 no interpolation',flush=True);return
    status(stage='cpu_comparisons',active='fixed_old_full_and_selective_RGB')
    sel,selbase=selective(m)
    models={'old_full_50_50':fixed([old,ref]),'selective_rgb':sel}
    evaluate(m,models,ref,selbase)
    reg=C.read(OUT/'registry.json') if (OUT/'registry.json').exists() else {}
    with C.accelerator() as fd:
        for arm in ARMS:
            try:
                launch(arm,'qualify',4,fd)
                for f in FOLDS:
                    p=OUT/'jobs'/arm/f'fold{f}'
                    if (p/'completion.json').exists():load_fold(p,m,f)
                    else:launch(arm,'fit',f,fd)
                models[arm]=collect(OUT/'jobs'/arm,m)
                reg[arm]=dict(state='complete',folds=list(FOLDS))
            except Exception as e:
                reg[arm]=dict(state='blocked',reason=str(e))
            C.write(OUT/'registry.json',reg)
            if all(k in models for k in ('full224_seed43','full224_seed44')):
                models['full224_3seed']=fixed([ref,models['full224_seed43'],models['full224_seed44']])
            if 'full256_seed42' in models:
                models['full224_native256']=fixed([ref,models['full256_seed42']])
                if 'full224_3seed' in models:models['full224_3seed_native256']=fixed([models['full224_3seed'],models['full256_seed42']],[.75,.25])
            status(stage='analysis',active=arm);evaluate(m,models,ref,selbase)
    status(stage='queue_processed',active=None)
if __name__=='__main__':
    if '--worker' in sys.argv:child()
    else:
        try:main()
        except Exception as e:status(stage='blocked',active=None,error=str(e));raise
