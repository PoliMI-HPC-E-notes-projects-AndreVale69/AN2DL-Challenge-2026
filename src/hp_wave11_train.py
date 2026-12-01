"""Exact HP6 objective comparisons. Each fit retains one compact final checkpoint,
with atomic optimizer-state resume during training. No external/test/locked labels.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='4'
import sys,time,math,shutil,gc,argparse
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
from hp_wave11_data import R,TE,j,dump,nested,teacher,model_oof,all_d2
from hp_wave5_audit import W5,STRICT,load_strict,cache_info
from hp_wave5_train import new,optimizer,SPECS,check_gradients,enrich
from hp_wave2 import DEVICE,seed_all,reset,sync,hardware,prefix
from hp_wave2_train import tensor_batch,frozen_digest,torch_atomic,EpochMonitor
from hp_wave3 import COLS,PC,score,aggregate
from hp_wave6_audit import checked
from hp_wave10_spatial import prior_prob,prob_write,image_condition
from hp_foundation import ROOT,sha
from hp_runtime_safety import ThermalGovernor,HARD_LIMIT_C,PRE_EPOCH_C,epoch_thermal_ok,gpu_temperature
P=R/'protocol.json';MIN=6*2**30
# Amendment 01 (2026-11-29): wall-clock deadline removed; thermal handling delegated to the
# conservative governor (hard limit 90C unchanged, enforced per optimiser step instead of
# per epoch). Scientific code paths (targets, losses, ordering, optimiser) unchanged.
GOV=ThermalGovernor(heartbeat=R.parent/'campaign_w11_completion_20261129'/'heartbeat.json')
def source_ok(saved,cfg):
    """Resume compatibility: identical config except source digest, which may be the
    frozen original listed in protocol.json (scientifically identical amended source)."""
    a={k:v for k,v in saved.items() if k!='source_sha256'};b={k:v for k,v in cfg.items() if k!='source_sha256'}
    return a==b and saved.get('source_sha256') in {cfg['source_sha256'],j(P)['sources']['hp_wave11_train.py']}
ARMS=['D1','D2','B1','C1','C2','C3','C4','B4','D3','B2','B3','D5']
def guard(extra=0):
    if shutil.disk_usage(R).free<MIN+extra:raise RuntimeError('BUDGET_STOP: disk reserve')
    h=hardware()
    if h.get('temperature_c',0)>=HARD_LIMIT_C:GOV._hold(h['temperature_c']);h=hardware()
    return h
def cool():
    guard();GOV.cool(PRE_EPOCH_C)
def runpath(name,f):return R/'train'/name/f'fold{f}'
def loss_vec(name,logits,y,weights=None,teacher_p=None):
    logp=F.log_softmax(logits,dim=1);p=logp.exp();pt=p.gather(1,y[:,None]).squeeze(1);ce=-logp.gather(1,y[:,None]).squeeze(1)
    if name=='C1':return -torch.expm1(.5*logp.gather(1,y[:,None]).squeeze(1))/.5
    if name=='C2':return ce+.1*(-math.log(.01))*(1-pt)
    if name=='C3':return ce*(.25+.75*(1-pt).square())
    if name in ('C4','B1','B4'):return ce*weights
    if name.startswith('D'):
        assert teacher_p is not None;tp=teacher_p.clamp_min(1e-12)
        q=F.softmax(tp.log()/2,dim=-1);kl=F.kl_div(F.log_softmax(logits/2,dim=-1),q,reduction='none').sum(1)*4
        alpha=torch.full_like(ce,.25)
        if name=='D3':alpha=alpha*teacher_p.max(1).values
        if name=='D5':alpha=alpha*torch.where((y==0)|(y==6)|(y==7),1.,.25)
        return (1-alpha)*ce+alpha*kl
    return ce
def qualify_cpu():
    torch.manual_seed(42);x=torch.randn(32,10,requires_grad=True);y=torch.arange(32)%10;tp=torch.randn(32,10).softmax(-1);r={}
    for n in ARMS+['C0']:
        x.grad=None;l=loss_vec(n,x,y,torch.ones(32),tp).mean();l.backward();assert torch.isfinite(l) and torch.isfinite(x.grad).all();r[n]=float(l.detach())
    assert torch.allclose(loss_vec('C0',x,y),F.cross_entropy(x,y,reduction='none'))
    # Extreme logits, no numerical overflow; temperature probability normalization.
    x=torch.tensor([[1000.]+[-1000.]*9],requires_grad=True);y=torch.tensor([1])
    for n in ['C1','C2','C3','D1']:
        x.grad=None;l=loss_vec(n,x,y,torch.ones(1),torch.ones(1,10)/10).mean();l.backward();assert torch.isfinite(l) and torch.isfinite(x.grad).all()
    dump(R/'qualification/loss_unit.json',r)
def targets(name,f,d):
    tr=d[d.fold.ne(f)].reset_index(drop=True);ix=pd.Index(d.id).get_indexer(tr.id);w=np.ones(len(d),np.float32);diff=np.zeros(len(d),np.float32);dis=np.zeros(len(d),bool);tp=np.zeros((len(d),10),np.float32);provenance={}
    if name in ('B1','B2','B3','B4','D2'):
        nested(f);q=TE/f'fold{f}'/'nested.csv';a=pd.read_csv(q).set_index('id').loc[tr.id].reset_index();assert a[COLS].equals(tr[COLS]);diff[ix]=a.difficulty;dis[ix]=a.disagree;provenance['nested_sha256']=sha(q)
    if name.startswith('D'):
        teacher(f,guard,cool);q=TE/f'fold{f}'/'resgc4_train.csv';z=checked(q,tr);tp[ix]=z;provenance['resgc4_sha256']=sha(q)
        if name=='D2':tp[ix]=.5*(z+a[PC].to_numpy(np.float32))
    if name=='B1':
        # bounded difficulty, normalize per class to preserve expected class exposure weight.
        for k in range(10):
            v=ix[tr.label.eq(k)];s=diff[v];w[v]=1+.2*(s-s.mean())/max(float(abs(s-s.mean()).max()),1e-6)
    if name=='B4':
        for k in range(10):
            v=ix[tr.label.eq(k)];s=dis[v].astype(float);w[v]=1+.2*(s-s.mean())
    if name=='C4':
        freq=tr.label.value_counts();v=np.array([1/math.sqrt(freq[k]) for k in tr.label]);v=v/v.mean();w[ix]=np.clip(v,.8,1.25);w[ix]/=w[ix].mean()
    assert np.isfinite(w).all() and (w>0).all()
    if name.startswith('D'):assert np.allclose(tp[ix].sum(1),1,atol=1e-5)
    return w,diff,dis,tp,provenance
def epoch_order(name,tr,ep,d,diff):
    rng=np.random.default_rng(42+ep+1000);ii=rng.permutation(tr);views=rng.integers(0,4,len(ii))
    if name=='B2':
        # per-class replacement keeps class counts and total exposures exact. Difficulty
        # probabilities bounded .8–1.2 within class; duplicates explicitly logged.
        sr=np.random.default_rng(90210+ep);a=ii.copy()
        for c in range(10):
            pos=np.flatnonzero(d.label.to_numpy()[ii]==c);pool=tr[d.label.to_numpy()[tr]==c];s=diff[pool];w=1+.2*(s-s.mean())/max(float(abs(s-s.mean()).max()),1e-6);a[pos]=sr.choice(pool,len(pos),replace=True,p=w/w.sum())
        ii=a
    if name=='B3' and ep<4:
        # same examples/views, early mild easy-to-hard ordering without resampling;
        # random jitter prevents class-homogeneous batches.
        sr=np.random.default_rng(31415+ep);o=np.argsort((1-ep/4)*diff[ii]+sr.uniform(0,.5,len(ii)),kind='stable');ii,views=ii[o],views[o]
    return ii,views
def fit(name,f,qual=False):
    assert name in ARMS
    d=load_strict();tr=np.flatnonzero(d.fold.ne(f));va=np.flatnonzero(d.fold.eq(f));assert set(d.group.iloc[tr]).isdisjoint(d.group.iloc[va]);s=SPECS['six_block']
    out=R/'qualification'/name/f'fold{f}' if qual else runpath(name,f);out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists():
        m=j(out/'metrics.json')
        if not qual:assert sha(out/'final.pt')==m['checkpoint_sha256'] and sha(out/'probabilities.csv')==m['probabilities_sha256']
        return m
    w,diff,dis,tp,prov=targets(name,f,d);seed_all(42);net,meta=new(s);path,cm,ids,p=cache_info(6);assert cm['prefix_sha256']==j(P)['prefix_sha256'];ix=pd.Index(ids.id).get_indexer(d.id);assert (ix>=0).all()
    opt,sch,steps=optimizer(net,len(tr),s);frozen=frozen_digest(net);initial=net.train_state();n=sum(x.numel() for x in net.parameters() if x.requires_grad)
    # At most one current optimizer state plus atomic temporary. At the last epoch
    # replace transient resume with a compact final-state checkpoint, not a second copy.
    guard(extra=n*24+64*2**20)
    cfg=dict(name=name,fold=f,seed=42,epochs=20,spec=s,effective_batch=32,optimizer='Wave5 exact AdamW schedule',strict_sha256=sha(STRICT),pretrained=meta,cache_sha256=cm['prefix_sha256'],protocol_sha256=sha(P),source_sha256=sha(__file__),parameters=n,target_provenance=prov,objective=j(P)['objectives'][name],scope='strict fold training complement only, no outer validation in teacher training')
    if (out/'config.json').exists():assert source_ok(j(out/'config.json'),cfg),'provenance: config mismatch'
    else:
        dump(out/'config.json',cfg);d.iloc[tr].to_csv(out/'training_membership.csv',index=False);d.iloc[va].to_csv(out/'evaluation_membership.csv',index=False)
        q=d.iloc[tr][COLS].copy();q['weight']=w[tr];q['difficulty']=diff[tr];q['nested_disagreement']=dis[tr];q.to_csv(out/'training_weights.csv',index=False)
    hist=[];first=0;last=out/'last.pt';final=out/'final.pt'
    if final.exists():
        ck=torch.load(final,map_location='cpu',weights_only=True);assert ck['epoch']==20 and source_ok(ck['config'],cfg);net.restore(ck['state']);hist=ck['history'];first=20;del ck
    elif last.exists() and not qual:
        ck=torch.load(last,map_location='cpu',weights_only=True);assert source_ok(ck['config'],cfg),'provenance: resume config mismatch';print('RESUME',name,f,'from epoch',ck['epoch'],flush=True);net.restore(ck['state']);hist=ck['history'];first=ck['epoch']
        if first<20:opt.load_state_dict(ck['optimizer']);sch.load_state_dict(ck['scheduler'])
        else:last.replace(final)
        del ck
    for ep in range(first,1 if qual else 20):
        cool();guard(extra=n*12+32*2**20);seed_all(42+ep+1000);ii,views=epoch_order(name,tr,ep,d,diff)
        if qual:ii=ii[:256];views=views[:256]
        net.train();reset();sync();mon=EpochMonitor(True);mon.start();t=time.perf_counter();ls=ce=0.;ex=up=0
        try:
            for k in range(0,len(ii),32):
                if k%320==0:guard()
                b=ii[k:k+32];opt.zero_grad(set_to_none=True)
                for j0 in range(0,len(b),16):
                    q=b[j0:j0+16];z=tensor_batch(p,ix[q],views[k+j0:k+j0+len(q)],DEVICE);y=torch.from_numpy(d.label.to_numpy()[q]).long().to(DEVICE);logits=net(z);weight=torch.from_numpy(w[q]).to(DEVICE);tprob=torch.from_numpy(tp[q]).to(DEVICE) if name.startswith('D') else None
                    lv=loss_vec(name,logits,y,weight,tprob);loss=lv.sum()/len(b);assert torch.isfinite(loss);loss.backward();ls+=float(lv.sum().detach());ce+=float(F.cross_entropy(logits.detach(),y,reduction='sum'));ex+=len(q)
                check_gradients(net);nn.utils.clip_grad_norm_([x for x in net.parameters() if x.requires_grad],1.,error_if_nonfinite=True);opt.step();sch.step();up+=1
                sync();GOV.step()
            sync()
        finally:h=hardware();h.update(mon.finish());h.update(GOV.summary())
        secs=time.perf_counter()-t;hist.append(dict(epoch=ep+1,loss=ls/ex,ce=ce/ex,exposures=ex,unique_examples=int(len(np.unique(ii))),optimizer_updates=up,seconds=secs,hardware=h));assert ex==len(ii)
        if qual:
            assert up==8 and frozen_digest(net)==frozen and all((v!=initial[k]).any() for k,v in net.train_state().items());m=dict(qualified=h['peak_reserved_mib']<torch.cuda.get_device_properties(0).total_memory/2**20-256 and h.get('temperature_max_c',0)<90,projected_fold_seconds=secs/8*steps*20,history=hist,config=cfg);dump(out/'metrics.json',m);print('QUAL',name,f,m['qualified'],m['projected_fold_seconds'],flush=True);return m
        st=dict(state=net.train_state(),epoch=ep+1,history=hist,config=cfg)
        if ep<19:st.update(optimizer=opt.state_dict(),scheduler=sch.state_dict())
        torch_atomic(st,last);dump(out/'history.json',hist)
        if ep==19:last.replace(final)
        print('TRAIN',name,f,ep+1,round(ls/ex,5),round(ce/ex,5),round(secs,2),h.get('temperature_max_c'),flush=True)
        assert epoch_thermal_ok(h,GOV),'BUDGET_STOP: thermal epoch'
    assert frozen_digest(net)==frozen and all((v!=initial[k]).any() for k,v in net.train_state().items());assert final.exists()
    ck=torch.load(final,map_location='cpu',weights_only=True);net.restore(ck['state']);assert all(torch.equal(v,ck['state'][k]) for k,v in net.train_state().items());del ck
    net.eval();reset();sync();t=time.perf_counter();ll=[]
    with torch.inference_mode():
        for k in range(0,len(va),16):
            q=va[k:k+16];ll.append(np.stack([net(tensor_batch(p,ix[q],np.full(len(q),v),DEVICE)).cpu().numpy() for v in range(4)],1));GOV.step()
    sync();l=np.concatenate(ll);z=aggregate(l,'prob');v=d.iloc[va].reset_index(drop=True);prob_write(out/'probabilities.csv',v,z);np.savez_compressed(out/'view_logits.npz',ids=v.id.to_numpy(dtype=str),logits=l);m=dict(metrics=enrich(score(v,z)),checkpoint_sha256=sha(final),probabilities_sha256=sha(out/'probabilities.csv'),config=cfg,seconds=sum(x['seconds'] for x in hist),exposures=sum(x['exposures'] for x in hist),updates=sum(x['optimizer_updates'] for x in hist),peak_reserved=max(x['hardware']['peak_reserved_mib'] for x in hist),peak_temp=max(x['hardware'].get('temperature_max_c',0) for x in hist),inference_seconds=time.perf_counter()-t,frozen_unchanged=True,restore_exact=True,config_source_sha256=j(out/'config.json')['source_sha256'],governor=GOV.summary())
    assert m['exposures']==20*len(tr) and m['updates']==20*steps;dump(out/'metrics.json',m);print('FIT',name,f,m['metrics']['weighted_f1'],flush=True);return m
def bench(name,f):
    d=load_strict();va=d[d.fold.eq(f)].reset_index(drop=True);out=runpath(name,f);m=j(out/'metrics.json');assert sha(out/'final.pt')==m['checkpoint_sha256'];net,_=new(SPECS['six_block']);ck=torch.load(out/'final.pt',map_location='cpu',weights_only=True);net.restore(ck['state']);net.eval()
    for cond in ['mixture_A','blur_1.5','perm_RBG']:
        p=out/f'{cond}.csv';q=out/f'{cond}.json'
        if q.exists():assert sha(p)==j(q)['probabilities_sha256'];continue
        cool();reset();sync();t=time.perf_counter();ll=[]
        with torch.inference_mode():
            for k in range(0,len(va),16):
                if k%160==0:guard()
                x=torch.stack([image_condition(i,cond) for i in va.id.iloc[k:k+16]]).to(DEVICE);ll.append(np.stack([net(prefix(net.model,torch.rot90(x,v,(-2,-1)),6)).cpu().numpy() for v in range(4)],1));GOV.step()
        sync();z=aggregate(np.concatenate(ll),'prob');prob_write(p,va,z);dump(q,dict(condition=cond,checkpoint_sha256=m['checkpoint_sha256'],probabilities_sha256=sha(p),metrics=enrich(score(va,z)),seconds=time.perf_counter()-t,hardware=hardware()));print('BENCH',name,f,cond,score(va,z)['weighted_f1'],flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['qual','fit','bench','teacher','unit']);p.add_argument('name',nargs='?',default='D1');p.add_argument('fold',nargs='?',type=int,default=2);a=p.parse_args();torch.set_num_threads(4)
    if a.stage=='unit':qualify_cpu()
    elif a.stage=='teacher':teacher(a.fold,guard,cool)
    elif a.stage=='bench':bench(a.name,a.fold)
    else:fit(a.name,a.fold,a.stage=='qual')
if __name__=='__main__':main()
