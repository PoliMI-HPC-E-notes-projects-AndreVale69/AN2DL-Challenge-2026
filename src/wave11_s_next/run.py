"""Authorized S-next final-fit runner, fixed formulas, manual upload only."""
import os,sys,math,time,json,traceback
from pathlib import Path
ROOT=Path(os.environ['WAVE10_ROOT']).resolve()
RUN=ROOT/'outputs/runs/dell/wave11_foundation_optimization_20261128'
OUT=RUN/'final_s_next'
SOURCE=RUN/'source'
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(SOURCE))
import numpy as np,pandas as pd,torch
from sklearn.metrics import f1_score
import core as C,worker as W,robust as R,final_recipe as F,ensemble as E
from model import Foundation
from dell_wave4_contract import checked_probs
from submission_validation import validate
P='287cd6f88610da871368dde629bdefc247a2f21fae45787850fc98ae3eb94399'
H=ROOT.parent/'AN2DL-Challenge-2026/outputs/runs/hp/received_independent_submission_v3_hp6_20261127'
X=ROOT.parent/'AN2DL-Challenge-2026/outputs/runs/x58'
TRAIN=OUT/'training'
RECIPE={'depth':4}
MODES=('original_d4','soft_conf_tta')
PANEL=('clean_d4',*C.ROBUST)
def status(stage,**kwargs):
    p=OUT/'status.json';d=C.read(p)
    d.update(stage=stage,updated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),uploaded=False,**kwargs)
    C.write(p,d);print('STATUS',json.dumps(d),flush=True)
def state_candidate(name,state,**kw):
    d=C.read(OUT/'status.json');s=d['candidates'];s[name]=dict(state=state,**kw);status(d['stage'],candidates=s)
def preflight():
    C.verify(OUT/'PROTOCOL.md',P)
    ready=C.read(ROOT/'src/wave11_foundation/READY')['files']
    for n in ('core.py','worker.py','model.py','robust.py','ensemble.py','final_recipe.py'):C.verify(SOURCE/n,ready[n])
    C.check(C.read(RUN/'status.json')['state']=='queue_processed','Wave11 not complete')
    m=C.development()
    _,_,membership,template,_=F.inspect()
    C.check(len(membership)==2979 and len(template)==14736,'population')
    reg=C.read(RUN/'phase2/registry.json')['D2_full']
    C.check(reg['state']=='promoted' and 'robustness' in reg['promoted'] and reg['recipe']==RECIPE,'full adaptation decision')
    for fold in (1,2,3,4):
        p=RUN/'phase2/jobs/D2_full'/f'fold{fold}'
        rec=C.read(p/'completion.json');cfg=C.read(p/'config.json')
        C.check(cfg['variant']==RECIPE and cfg['fold']==fold and cfg['seed']==42 and cfg['batch']==32 and cfg['epochs']==12 and cfg['manifest_sha256']==C.MANIFEST_SHA,'fold recipe')
        for n,h in rec['files'].items():C.verify(p/n,h)
        R.same_membership(p/'training_membership.csv',m[m.fold!=fold])
        R.same_membership(p/'evaluation_membership.csv',m[m.fold==fold])
        R.verify_fold(R.BOOT/f'fold{fold}',fold,m)
    h=C.read(H/'inference/provenance.json')
    C.check(h['training_manifest_sha256']==F.TRAIN and h['test_template_sha256']==F.TEMPLATE and h['blocks']==6,'HP6 final provenance')
    C.verify(H/'training/final.pt',h['checkpoint_sha256s'][0])
    C.verify(H/'inference/probabilities.csv',h['probabilities_sha256'])
    C.check(validate(H/'validated_candidate/submission.csv',H/'inference/probabilities.csv')['valid'],'HP6 validation')
    hp=checked_probs(H/'inference/probabilities.csv',template.id)
    config=dict(protocol_sha=P,variant=RECIPE,seed=42,batch=32,epochs=12,weights_sha256=C.WEIGHTS['dinov3_cnt'],membership_sha256=F.TRAIN,family_sha256=F.FAMILY,template_sha256=F.TEMPLATE,train_n=len(membership),sources={n:ready[n] for n in ('core.py','model.py','worker.py','robust.py','ensemble.py','final_recipe.py')},runner_sha=C.sha(Path(__file__)),torch=str(torch.__version__),authorization='User requested these exact S-next candidates on 2026-11-29; S4/S5 conditional; no automatic upload')
    C.immutable(OUT/'contract.json',config)
    C.immutable(OUT/'authorization.json',dict(status='USER_AUTHORIZED',scope=['D2_full_fit_2979','D2_full_final_inference','S1_S2_S3_fixed_formulas','S4_only_verified_ResGC4_N2','S5_only_after_strict_grouped_gate'],protocol_sha256=P,no_upload=True))
    print('PREFLIGHT PASS',len(m),len(membership),len(template),flush=True)
    return m,membership,template,hp,config
def fit(m,config,extract):
    TRAIN.mkdir(exist_ok=True)
    C.immutable(TRAIN/'config.json',config)
    for n in ('final_train.csv','final_membership_with_families.csv'):
        dst=TRAIN/n;src=F.ARCHIVE/n
        if not dst.exists():C.atomic(dst,src.read_text())
        C.verify(dst,C.sha(src))
    final=TRAIN/'final.pt';record=TRAIN/'training_complete.json'
    if record.exists():
        d=C.read(record);C.verify(final,d['sha256']);C.check(d['config_sha256']==C.sha(TRAIN/'config.json') and d['exposure']==len(m)*12,'completed fit mismatch');return
    torch.manual_seed(42);torch.xpu.manual_seed_all(42);rng=np.random.default_rng(42)
    net=Foundation(RECIPE).to('xpu');names=W.state_names(net)
    opt=torch.optim.AdamW(net.parameter_groups(),weight_decay=.05)
    steps=math.ceil(len(m)/32);total=steps*12
    decay=lambda step: (step+1)/steps if step<steps else .5*(1+math.cos(math.pi*(step-steps)/(total-steps)))
    sch=torch.optim.lr_scheduler.LambdaLR(opt,decay)
    history=[];pointer=TRAIN/'resume.json'
    if pointer.exists():
        ptr=C.read(pointer);ck=torch.load(C.verify(TRAIN/'resume.pt',ptr['sha256']),map_location='cpu',weights_only=True)
        C.check(ck['config']==config and len(ck['history'])==ptr['epoch'],'resume mismatch')
        W.restore(net,ck['model'],names);opt.load_state_dict(ck['optimizer']);sch.load_state_dict(ck['scheduler'])
        rng.bit_generator.state=ck['numpy'];torch.set_rng_state(ck['torch']);torch.xpu.set_rng_state(ck['xpu']);history=ck['history'];del ck
    raw=W.read_images(m.id,ROOT/'data/train');pixels=W.resize(raw,extract);del raw
    y=m.label.to_numpy()
    for epoch in range(len(history),12):
        C.guard(OUT);torch.xpu.reset_peak_memory_stats();net.configure(epoch);net.train()
        t=time.perf_counter();loss=0.;order=rng.permutation(len(m))
        for j in range(0,len(m),32):
            ii=order[j:j+32];views=rng.integers(0,8,len(ii));x=W.input_batch(pixels[ii],views,net.info,'xpu',extract)
            yt=torch.tensor(y[ii],device='xpu');loss+=len(ii)*W.finite_step(net,x,yt,opt,audit=j==0);sch.step()
        history.append(dict(epoch=epoch+1,loss=loss/len(m),seconds=time.perf_counter()-t,updates=(epoch+1)*steps,exposure=(epoch+1)*len(m),peak_bytes=W.memory_guard('xpu')))
        W.save(TRAIN/'resume.pt',dict(config=config,model=W.model_state(net,names),optimizer=opt.state_dict(),scheduler=sch.state_dict(),history=history,numpy=rng.bit_generator.state,torch=torch.get_rng_state(),xpu=torch.xpu.get_rng_state()))
        C.write(pointer,dict(epoch=epoch+1,sha256=C.sha(TRAIN/'resume.pt')))
        C.write(TRAIN/'history.json',history);status('final_training',epoch=epoch+1,total_epochs=12,last_epoch=history[-1])
    C.check(history[-1]['exposure']==35748 and history[-1]['updates']==1128,'matched final exposure')
    W.save(final,dict(config=config,model=W.model_state(net,names),history=history))
    C.write(record,dict(sha256=C.sha(final),config_sha256=C.sha(TRAIN/'config.json'),exposure=35748,updates=1128))
    del opt,sch,net,pixels;torch.xpu.empty_cache()
def load_net(path,digest,config):
    ck=torch.load(C.verify(path,digest),map_location='cpu',weights_only=True)
    C.check(ck['config']==config and len(ck['history'])==12,'model checkpoint mismatch')
    net=Foundation(RECIPE).to('xpu');names=W.state_names(net);W.restore(net,ck['model'],names)
    C.check(all(torch.equal(v.cpu(),ck['model'][k]) for k,v in net.state_dict().items() if k in names),'checkpoint tensor replay')
    net.configure(11);net.eval();return net
def candidate(name,ids,p,extra):
    q=OUT/name;q.mkdir(exist_ok=True)
    C.check(p.shape==(len(ids),10) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5),'invalid probabilities')
    if (q/'validation.json').exists():
        old=C.read(q/'validation.json');C.check(old==validate(q/'submission.csv',q/'probabilities.csv'),'existing output changed')
        C.check(np.allclose(p,checked_probs(q/'probabilities.csv',ids),atol=1e-10,rtol=0),'candidate replay mismatch')
    else:
        C.atomic(q/'probabilities.csv',pd.DataFrame(p,columns=C.PC).assign(id=ids)[['id',*C.PC]].to_csv(index=False))
        C.atomic(q/'submission.csv',pd.DataFrame({'id':ids,'label':p.argmax(1)}).to_csv(index=False))
        old=validate(q/'submission.csv',q/'probabilities.csv')
        C.write(q/'provenance.json',dict(protocol_sha=P,training_manifest_sha256=F.TRAIN,template_sha256=F.TEMPLATE,full_checkpoint_sha256=C.read(TRAIN/'training_complete.json')['sha256'],**extra,**old))
        C.write(q/'validation.json',old)
    state_candidate(name,'ready',path=str((q/'submission.csv').resolve()),sha256=old['sha256'],rows=old['rows'])
    return old
def infer(net,template,extract,portable=None):
    name='soft_inference' if portable is not None else 'ordinary_inference'
    cache=OUT/name/'batches';cache.mkdir(parents=True,exist_ok=True)
    contract=dict(checkpoint=C.read(TRAIN/'training_complete.json')['sha256'],template=F.TEMPLATE,portable=None if portable is None else C.sha(OUT/'permutation_model.json'),protocol=P)
    C.immutable(cache.parent/'contract.json',contract)
    parts=[];t=time.perf_counter();ids=template.id.to_numpy(str)
    for start in range(0,len(ids),32):
        C.guard(OUT);ii=ids[start:start+32];path=cache/f'{start:05}.npz';meta=path.with_suffix('.json')
        if meta.exists():
            with np.load(C.verify(path,C.read(meta)['sha256']),allow_pickle=False) as a:
                C.check(np.array_equal(a['id'],ii),'cached test IDs');p=a['p']
        else:
            raw=W.read_images(ii,ROOT/'data/test')
            if portable is None:
                p=W.predict(net,raw,ii,'clean_d4','xpu',extract)
            else:
                bank=R.bank(net,raw,extract);post=R.posterior_features(np.stack([R.features(im) for im in raw]),portable)
                p=R.outputs(bank,post,'RGB')['soft_conf_tta']
            with C.atomic_file(path,'wb') as f:np.savez_compressed(f,id=ii,p=p)
            C.write(meta,{'sha256':C.sha(path)})
        C.check(p.shape==(len(ii),10) and np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5),'test batch invalid')
        parts.append(p)
        if start%256==0 or start+len(ii)==len(ids):status(name,processed=min(start+32,len(ids)),total=len(ids),seconds=time.perf_counter()-t)
    return np.concatenate(parts).astype(float)
def validate_rgb(m,extract):
    q=OUT/'S-next-5_validation';q.mkdir(exist_ok=True)
    if (q/'decision.json').exists():
        d=C.read(q/'decision.json');C.check(d['protocol']==P,'validation decision mismatch');return d
    pairs={}
    for fold in (1,4,2,3):
        part=m[m.fold==fold].reset_index(drop=True);p=q/f'fold{fold}';p.mkdir(exist_ok=True)
        d=RUN/'phase2/jobs/D2_full'/f'fold{fold}';rec=C.read(d/'completion.json');cfg=C.read(d/'config.json')
        old=R.BOOT/f'fold{fold}';R.verify_fold(old,fold,m);helper=C.read(old/'permutation_model.json')
        C.immutable(p/'contract.json',dict(protocol=P,checkpoint=rec['files']['final.pt'],helper=C.sha(old/'permutation_model.json'),fold=fold,conditions=list(PANEL),modes=list(MODES)))
        cache=p/'batches';cache.mkdir(exist_ok=True);parts={k:[] for k in PANEL}
        net=None
        for j in range(0,len(part),32):
            C.guard(OUT);ids=part.id.iloc[j:j+32].to_numpy(str);f=cache/f'{j:05}.npz';meta=f.with_suffix('.json')
            if meta.exists():
                with np.load(C.verify(f,C.read(meta)['sha256']),allow_pickle=False) as a:
                    C.check(np.array_equal(a['id'],ids),'validation IDs');data={k:a[k] for k in PANEL}
            else:
                if net is None:net=load_net(d/'final.pt',rec['files']['final.pt'],cfg)
                raw=W.read_images(ids,ROOT/'data/train');bank=R.bank(net,raw,extract);data={}
                for cond in PANEL:
                    if cond=='mixture_A':
                        obs=W.corrupt(raw,ids,cond,extract);b=R.bank(net,obs,extract);order='RGB'
                    else:
                        order='RGB' if cond=='clean_d4' else cond[5:];obs=R.permute(raw,order);b=bank
                    post=R.posterior_features(np.stack([R.features(im) for im in obs]),helper)
                    out=R.outputs(b,post,order);data[cond]=np.stack([out[k] for k in MODES],axis=1)
                with C.atomic_file(f,'wb') as file:np.savez_compressed(file,id=ids,**data)
                C.write(meta,{'sha256':C.sha(f)})
            for cond in PANEL:parts[cond].append(data[cond])
            status('S-next-5_development_validation',fold=fold,processed=min(j+32,len(part)),total=len(part))
        if net is not None:del net;torch.xpu.empty_cache()
        pairs[fold]={k:np.concatenate(v) for k,v in parts.items()}
        for cond,arr in pairs[fold].items():
            for i,mode in enumerate(MODES):W.probabilities(p/f'{cond}__{mode}.csv',part,arr[:,i])
    hist,_=E.historic_members(m)
    result={}
    for scope,folds in [('pooled',(1,2,3,4)),('confirmation',(2,3))]:
        y=np.concatenate([m[m.fold==f].label.to_numpy() for f in folds]);rows={}
        for cond in PANEL:
            arr=np.concatenate([pairs[f][cond] for f in folds]);hp=np.concatenate([hist['HP6'][cond][f] for f in folds])
            score=lambda p:float(f1_score(y,p.argmax(1),average='weighted',zero_division=0))
            old,new=arr[:,0],arr[:,1]
            b=score(old);a=score(new);be=score(E.fixed_mix([hp,old],[.5,.5],True));ae=score(E.fixed_mix([hp,new],[.5,.5],True))
            rows[cond]=dict(original=b,corrected=a,delta=a-b,ensemble_original=be,ensemble_corrected=ae,ensemble_delta=ae-be)
        clean=rows['clean_d4'];rob=float(np.mean([rows[c]['delta'] for c in C.ROBUST]));er=float(np.mean([rows[c]['ensemble_delta'] for c in C.ROBUST]))
        result[scope]=dict(conditions=rows,robustness_delta=rob,ensemble_robustness_delta=er,passed=clean['delta']>=-.005 and clean['ensemble_delta']>=-.002 and rob>=.015 and er>0)
    decision=dict(protocol=P,passed=all(r['passed'] for r in result.values()),results=result)
    C.write(q/'decision.json',decision);return decision
def x58_candidate(ids,hp,p):
    # Explicitly require a separately verified final artifact, not historical Shared C4.
    # X58 may deliver a manifest into this new directory; do not silently assume aliases.
    receipt=OUT/'resgc4_final_receipt.json'
    if not receipt.exists():
        state_candidate('S-next-4','blocked',reason='No exact verified ResGC4/N2 final artifact receipt; development-only OOF does not qualify');return
    r=C.read(receipt)
    C.check(r['architecture']=='ResGC4/N2' and r['training_manifest_sha256']==F.TRAIN and r['test_template_sha256']==F.TEMPLATE and r['class_order']==list(range(10)),'ResGC4 contract')
    ck=Path(r['checkpoint_path']).resolve();pr=Path(r['probabilities_path']).resolve();mf=Path(r['training_manifest_path']).resolve();sub=Path(r['submission_path']).resolve();base=X.resolve()
    C.check(all(x.is_relative_to(base) for x in (ck,pr,mf,sub)),'X58 receipt location')
    C.verify(ck,r['checkpoint_sha256']);C.verify(pr,r['probabilities_sha256']);C.verify(mf,F.TRAIN)
    C.check(validate(sub,pr)['valid'],'ResGC4 submission check')
    x=checked_probs(pr,ids)
    candidate('S-next-4',ids,E.fixed_mix([hp,x,p],[.5,.25,.25],False),dict(weights=[.5,.25,.25],models=['HP6','ResGC4/N2','D2_full'],aggregation='arithmetic',x58_receipt_sha256=C.sha(receipt)))
def main():
    torch.set_num_threads(4)
    m,train,template,hp,config=preflight()
    if '--preflight' in sys.argv:return
    with C.accelerator():
        C.guard(OUT);extract,_=C.historical()
        status('final_training');fit(train,config,extract)
        d=C.read(TRAIN/'training_complete.json')
        net=load_net(TRAIN/'final.pt',d['sha256'],config)
        p=infer(net,template,extract);ids=template.id
        hhash=C.sha(H/'inference/probabilities.csv')
        candidate('S-next-1',ids,p,dict(weights=[1.],models=['D2_full'],aggregation='D4 arithmetic'))
        candidate('S-next-2',ids,E.fixed_mix([hp,p],[.5,.5],True),dict(weights=[.5,.5],models=['HP6','D2_full'],aggregation='geometric',hp6_probabilities_sha256=hhash))
        candidate('S-next-3',ids,E.fixed_mix([hp,p],[.5,.5],False),dict(weights=[.5,.5],models=['HP6','D2_full'],aggregation='arithmetic',hp6_probabilities_sha256=hhash))
        del net;torch.xpu.empty_cache()
        try:x58_candidate(ids,hp,p)
        except Exception as exc:state_candidate('S-next-4','blocked',reason=str(exc))
        decision=validate_rgb(m,extract)
        if decision['passed']:
            modelpath=OUT/'permutation_model.json'
            if modelpath.exists():helper=C.read(modelpath);C.check(helper['manifest_sha256']==F.TRAIN and helper['protocol']==P,'portable final contract')
            else:
                def images():
                    for start in range(0,len(train),32):yield from W.read_images(train.id.iloc[start:start+32],ROOT/'data/train')
                helper=R.portable_fit(images())|dict(manifest_sha256=F.TRAIN,protocol=P);C.write(modelpath,helper)
            net=load_net(TRAIN/'final.pt',d['sha256'],config)
            corrected=infer(net,template,extract,helper)
            candidate('S-next-5',ids,E.fixed_mix([hp,corrected],[.5,.5],True),dict(weights=[.5,.5],models=['HP6','D2_full_soft_RGB_conf_TTA'],aggregation='geometric',hp6_probabilities_sha256=hhash,validation_sha256=C.sha(OUT/'S-next-5_validation/decision.json'),permutation_model_sha256=C.sha(modelpath)))
        else:state_candidate('S-next-5','blocked',reason='predeclared strict validation gates not met',decision=str(OUT/'S-next-5_validation/decision.json'))
        status('complete')
if __name__=='__main__':
    try:main()
    except Exception as exc:
        status('blocked',error=str(exc));raise
