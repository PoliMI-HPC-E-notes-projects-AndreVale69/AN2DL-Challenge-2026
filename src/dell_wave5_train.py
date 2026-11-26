"""Matched clean-exposure Wave 5 training. All training and diagnostics use dev folds 1-4.
One eligible grey per source group per epoch (cycling copies). Extra losses are
summed and divided by the expected pairs per update so each source contributes
equally over a full epoch, rather than overweighting sparsely paired batches.
"""
import argparse,contextlib,json,math,time,platform,resource,os
from pathlib import Path
import numpy as np,pandas as pd,torch
import torch.nn.functional as F
from sklearn.metrics import f1_score,confusion_matrix,accuracy_score
from dell_wave4_contract import ROOT,MAN,SPL,PC,COLS,require,sha,write_json
from dell_wave2_finetune import init,head,combine,tail,statehash
from dell_wave5_cache import O,WEIGHT,data,clean_cache,prefix_hash
DEV='xpu'
def sync():torch.xpu.synchronize()
def bn_hash(m):return statehash((k,v) for k,v in m.named_buffers() if 'running_' in k or 'num_batches_tracked' in k)
def frozen_hash(m):return statehash((k,v) for k,v in m.named_parameters() if not v.requires_grad)
def tensors(x,ii,v=0):return torch.tensor(np.array(x[v,ii],copy=True)).to(DEV)
def model(seed):
    torch.manual_seed(seed);np.random.seed(seed)
    m,c=init();h=head(False);m=m.to(DEV).eval();h=h.to(DEV)
    return m,h,torch.optim.AdamW([{'params':h.parameters(),'lr':.001},{'params':[p for p in m.parameters() if p.requires_grad],'lr':3e-5}],weight_decay=.01)
def logits(h,z):return h(combine(z,None,False))
def deterministic_logits(h,z):
    # Same learned classifier, with its dropout omitted only for the consistency
    # targets and auxiliary branch. Clean CE uses the original dropout schedule.
    return h[3](h[1](h[0](combine(z,None,False))))
def auxiliary(kind,h,zc,zg,y):
    if kind=='supervised':return F.cross_entropy(deterministic_logits(h,zg).float(),y,reduction='none')
    if kind=='embedding':return 1-F.cosine_similarity(zc.detach().float(),zg.float(),dim=1)
    if kind in ('prediction','augmentation'):
        with torch.no_grad():teacher=deterministic_logits(h,zc.detach()).float().softmax(1)
        return F.kl_div(deterministic_logits(h,zg).float().log_softmax(1),teacher,reduction='none').sum(1)
    if kind=='combined':
        return auxiliary('embedding',h,zc,zg,y)+auxiliary('prediction',h,zc,zg,y)
    raise ValueError(kind)
def stats(y,p):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float);require(p.shape==(len(y),10) and np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5),'bad probs')
    q=p.argmax(1);conf=p.max(1);acc=(q==y);ece=0.
    for i in range(15):
        ix=(conf>=i/15)&((conf<(i+1)/15) if i<14 else (conf<=1.000001))
        if ix.any():ece+=ix.mean()*abs(acc[ix].mean()-conf[ix].mean())
    return dict(weighted_f1=float(f1_score(y,q,labels=np.arange(10),average='weighted',zero_division=0)),macro_f1=float(f1_score(y,q,labels=np.arange(10),average='macro',zero_division=0)),per_class_f1=f1_score(y,q,labels=np.arange(10),average=None,zero_division=0).tolist(),confusion=confusion_matrix(y,q,labels=np.arange(10)).tolist(),accuracy=float(acc.mean()),nll=float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()),ece15=float(ece),mean_confidence=float(conf.mean()))
def save_probs(out,d,p):
    q=d.copy();q[PC]=p;q['pred']=p.argmax(1);q.to_csv(out,index=False)
def partition(d,p,f):
    require(f in (1,2,3,4),'fold scope');tr=np.flatnonzero(d.fold!=f);va=np.flatnonzero(d.fold==f)
    pairs=p[p.fold!=f];ev=p[p.fold==f]
    require(set(d.iloc[tr].group).isdisjoint(d.iloc[va].group) and set(pairs.group).isdisjoint(ev.group),'group leak')
    require(set(pairs.clean_id)<=set(d.iloc[tr].id) and set(ev.clean_id)<=set(d.iloc[va].id),'source partition')
    require(set(pairs.grey_id).isdisjoint(ev.grey_id),'grey leakage');return tr,va
def nested_subsets(d,tr,seed):
    # Stratify by deterministic group-majority label. Group-level ranks are
    # nested; preserve all members, including genuine conflicting clean labels.
    g=d.iloc[tr].groupby('group');major=g.label.agg(lambda v:int(v.value_counts().sort_index().idxmax()))
    rg=np.random.default_rng(seed);orders={int(c):rg.permutation(major[major==c].index.to_numpy()) for c in range(10)}
    out={}
    for fraction in (.25,.5,.75,1.):
        groups=set(np.concatenate([v[:math.ceil(fraction*len(v))] for v in orders.values()]))
        out[fraction]=tr[d.iloc[tr].group.isin(groups).to_numpy()]
    require(all(set(out[a])<=set(out[b]) for a,b in zip((.25,.5,.75),(.5,.75,1.))) and np.array_equal(out[1.],tr),'nested subsets')
    return out
def load_all():
    d,p=data();clean,md=clean_cache(d);report=json.loads((O/'cache_report.json').read_text())
    def read(kind,ids):
        path=O/f'cache_{kind}';r=json.loads((path/'metadata.json').read_text())
        require(r==report[kind] and r['manifest']==MAN and r['split']==SPL and r['checkpoint']==WEIGHT and r['source_pair_sha256']==sha(O/'pairs_v1.csv'),'cache provenance')
        require(sha(path/'prefix.npy')==r['sha256'] and sha(path/'ids.csv')==r['ids_sha256'] and pd.read_csv(path/'ids.csv').id.tolist()==ids,'cache bytes/IDs')
        z=np.load(path/'prefix.npy',mmap_mode='r');require(z.shape==(8,len(ids),160,14,14),'cache shape');return z
    return d,p,clean,read('grey',p.grey_id.tolist()),read('synthetic',d.id.tolist()),report
def qualify(A):
    d,p,c,g,s,report=A;tr,va=partition(d,p,4);selected=p[p.fold!=4].groupby('group').head(1).iloc[:8]
    ids={v:i for i,v in enumerate(d.id)};gi=selected.index.to_numpy();ci=np.array([ids[i] for i in selected.clean_id]);require(set(ci)<=set(tr),'smoke scope')
    rows=[]
    for kind in ('supervised','embedding','prediction','augmentation'):
        m,h,opt=model(42);require(prefix_hash(m)==report['prefix_state_sha256'],'prefix weights')
        f,b,t,hh=frozen_hash(m),bn_hash(m),statehash((k,v) for k,v in m.named_parameters() if v.requires_grad),statehash(h.named_parameters())
        x=tensors(c,ci);y=torch.tensor(selected.source_label.to_numpy(),device=DEV)
        xx=tensors(c,ci,1) if kind=='augmentation' else tensors(g,gi)
        opt.zero_grad(set_to_none=True);h.train()
        with torch.autocast(DEV,dtype=torch.bfloat16):
            zc=tail(m,x);zg=tail(m,xx);ce=F.cross_entropy(logits(h,zc),y);raw=auxiliary(kind,h,zc,zg,y).mean();loss=ce+.3*raw
        # Auxiliary alone has no clean-representation gradient; clean CE remains live.
        detached=torch.autograd.grad(raw,zc,allow_unused=True,retain_graph=True)[0] is None
        require(detached,'teacher target not detached')
        loss.backward();params=[v for gg in opt.param_groups for v in gg['params']]
        require(all(v.grad is None or torch.isfinite(v.grad).all().item() for v in params),'finite grad')
        require(any(v.grad is not None and v.grad.abs().sum().item()>0 for v in m.parameters() if v.requires_grad),'encoder gradient missing')
        torch.nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True);opt.step()
        require(f==frozen_hash(m) and b==bn_hash(m),'frozen state changed')
        require(t!=statehash((k,v) for k,v in m.named_parameters() if v.requires_grad) and hh!=statehash(h.named_parameters()),'no parameter update')
        rows.append(dict(kind=kind,clean_ce=float(ce.item()),raw_aux=float(raw.item()),weighted_aux=float(.3*raw.item()),detached=detached,finite_gradient=True,updated=True,frozen_and_bn_unchanged=True,train_pairs=len(ci),eval_ids_disjoint=True))
        del m,h,opt
    write_json(O/'objective_smoke.json',rows);print('OBJECTIVE SMOKE',json.dumps(rows),flush=True)
def evaluate(m,h,x,ix,emb=False):
    h.eval();m.eval();pr=[];zs=[]
    with torch.inference_mode():
        for v in range(8):
            rows=[]
            for j in range(0,len(ix),16):
                z=tail(m,tensors(x,ix[j:j+16],v));rows.append(logits(h,z).float().softmax(1).cpu().numpy())
                if emb and v==0:zs.append(F.normalize(z.float(),dim=1).cpu().numpy())
            pr.append(np.concatenate(rows))
    q=np.mean(pr,axis=0);return q,np.concatenate(zs) if emb else None
def train(A,name,kind,lam,fold=4,seed=42,fraction=1.,budget='epochs'):
    d,p,c,g,s,report=A;tr0,va=partition(d,p,fold);tr=nested_subsets(d,tr0,seed)[fraction]
    dest=O/'runs'/f'{name}_fold{fold}_seed{seed}'
    require(not dest.exists(),'refuse overwrite '+str(dest));dest.mkdir(parents=True)
    t0=time.perf_counter();m,h,opt=model(seed);require(prefix_hash(m)==report['prefix_state_sha256'],'prefix state')
    fr,bn=frozen_hash(m),bn_hash(m);ph=statehash((k,v) for k,v in m.named_parameters() if v.requires_grad)
    labels=torch.tensor(d.label.to_numpy());inds={i:j for j,i in enumerate(d.id)}
    train_pairs=p[(p.fold!=fold)&p.clean_id.isin(d.iloc[tr].id)]
    require(set(train_pairs.group).isdisjoint(d.iloc[va].group),'paired eval group')
    pair_by_group={int(k):v.index.to_numpy() for k,v in train_pairs.groupby('group')}
    steps=math.ceil(len(tr)/16);fullsteps=math.ceil(len(tr0)/16)
    total_updates=12*(steps if budget=='epochs' else fullsteps)
    # Fixed-update variant repeats shuffled subset permutations while epoch-indexed
    # schedule follows the full-data 12-epoch budget; exposure is not matched.
    schedule_steps=steps if budget=='epochs' else fullsteps
    cfg=dict(name=name,kind=kind,lambda_=lam,fold=fold,seed=seed,fraction=fraction,budget=budget,clean_rows=len(tr),clean_groups=int(d.iloc[tr].group.nunique()),train_pair_rows=len(train_pairs),pair_groups=len(pair_by_group),updates=total_updates,updates_per_schedule_epoch=schedule_steps,manifest=MAN,split=SPL,pretrained=WEIGHT,pair_manifest_sha256=sha(O/'pairs_v1.csv'),cache_report_sha256=sha(O/'cache_report.json'),prefix_state_sha256=report['prefix_state_sha256'],classes=list(range(10)),batch=16,epochs=12,head_lr=.001,backbone_lr=3e-5,wd=.01,dropout=.3,clip=5.,precision='bf16',teacher='detached raw encoder or deterministic no-dropout classifier logits; CE retains dropout',pair_weight='one selected copy per group per subset permutation; divide sum by expected pair groups per update',script_sha256=sha(Path(__file__)),torch=str(torch.__version__),python=platform.python_version(),selection='fixed final update only',augmentation='r90 clean D4 view' if kind=='augmentation' else 'none')
    write_json(dest/'config.json',cfg);d.iloc[tr][COLS].to_csv(dest/'train_ids.csv',index=False);train_pairs.to_csv(dest/'eligible_train_pairs.csv',index=False)
    gen=torch.Generator().manual_seed(seed);hist=[];updates=0;cycle=-1;batches=[];pos=0;chosen={};clean_seen=0;pair_seen=0;start=time.perf_counter();torch.xpu.reset_peak_memory_stats()
    for ep in range(1,13):
        e0=time.perf_counter();h.train();m.eval();factor=min(1.,ep/2)*(.1+.9*(1+math.cos(math.pi*(ep-1)/11))/2)
        for pg,lr in zip(opt.param_groups,[.001,3e-5]):pg['lr']=lr*factor
        ce_sum=aux_sum=normalized_sum=weighted_sum=total_sum=0.;nclean=naux=0
        for _ in range(schedule_steps):
            if pos==len(batches):
                cycle+=1;pos=0;batches=[tr[x.numpy()] for x in torch.randperm(len(tr),generator=gen).split(16)]
                chosen={k:int(v[(seed+cycle)%len(v)]) for k,v in pair_by_group.items()}
            ii=batches[pos];pos+=1;updates+=1;opt.zero_grad(set_to_none=True)
            loc=[];jj=[]
            if kind!='clean':
                for j,i in enumerate(ii):
                    k=int(d.group.iloc[i]);pair=chosen.get(k)
                    if pair is not None and p.clean_id.iloc[pair]==d.id.iloc[i]:loc.append(j);jj.append(pair)
            x=tensors(c,ii);y=labels[ii].to(DEV)
            with torch.autocast(DEV,dtype=torch.bfloat16):
                z=tail(m,x);ce=F.cross_entropy(logits(h,z),y)
                if jj:
                    extra=tensors(c,ii[loc],1) if kind=='augmentation' else tensors(g,np.array(jj))
                    zg=tail(m,extra);raw=auxiliary(kind,h,z[loc],zg,y[loc]);norm=raw.sum()/max(len(pair_by_group)/steps,1e-8)
                else:raw=torch.zeros(0,device=DEV);norm=torch.zeros((),device=DEV)
                loss=ce+lam*norm
            require(torch.isfinite(loss).item(),'nonfinite loss');loss.backward();torch.nn.utils.clip_grad_norm_([v for gg in opt.param_groups for v in gg['params']],5,error_if_nonfinite=True);opt.step()
            ce_sum+=ce.item()*len(ii);aux_sum+=raw.sum().item();normalized_sum+=norm.item();weighted_sum+=lam*norm.item();total_sum+=loss.item();nclean+=len(ii);naux+=len(jj)
        clean_seen+=nclean;pair_seen+=naux
        rec=dict(epoch=ep,updates=updates,clean_exposure=nclean,aux_exposure=naux,clean_ce=ce_sum/nclean,raw_aux_per_pair=aux_sum/max(naux,1),normalized_aux=normalized_sum/schedule_steps,weighted_aux=weighted_sum/schedule_steps,total_loss=total_sum/schedule_steps,lr_factor=factor,seconds=time.perf_counter()-e0)
        hist.append(rec);pd.DataFrame(hist).to_csv(dest/'history.csv',index=False);print(name,fold,rec,flush=True)
    sync();runtime=time.perf_counter()-start
    require(updates==total_updates and fr==frozen_hash(m) and bn==bn_hash(m) and ph!=statehash((k,v) for k,v in m.named_parameters() if v.requires_grad),'training/frozen state check')
    torch.save(dict(epoch=12,model=m.state_dict(),head=h.state_dict(),optimizer=opt.state_dict(),config=cfg,history=hist),dest/'last.tmp');(dest/'last.tmp').replace(dest/'last.pt')
    # Final evaluation only; no selection on intermediate epochs.
    ev0=time.perf_counter();q,z=evaluate(m,h,c,va,True);qs,_=evaluate(m,h,s,va)
    pe=p[p.fold==fold];pg,zg=evaluate(m,h,g,pe.index.to_numpy(),True)
    ix={id:i for i,id in enumerate(d.id.iloc[va])};src=np.array([ix[id] for id in pe.clean_id])
    save_probs(dest/'clean_predictions.csv',d.iloc[va][COLS],q);save_probs(dest/'synthetic_predictions.csv',d.iloc[va][COLS],qs);save_probs(dest/'grey_predictions.csv',pe[['grey_id','clean_id','fold','group','source_label','supplied_grey_label','corrected_label']].rename(columns={'grey_id':'id'}),pg)
    metric=dict(clean=stats(d.label.iloc[va],q),synthetic=stats(d.label.iloc[va],qs),grey_hypothesized=stats(pe.corrected_label,pg),grey_supplied=stats(pe.supplied_grey_label,pg),pair_cosine_identity=float(np.mean((z[src]*zg).sum(1))),pair_prediction_agreement=float(np.mean(q[src].argmax(1)==pg.argmax(1))),pair_groups=len(set(pe.group)),training_seconds=runtime,evaluation_seconds=time.perf_counter()-ev0,wall_seconds=time.perf_counter()-t0,peak_xpu_mib=torch.xpu.max_memory_allocated()/2**20,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,clean_exposure=clean_seen,aux_exposure=pair_seen,optimizer_updates=updates,frozen_and_bn_unchanged=True,checkpoint_sha256=sha(dest/'last.pt'),prediction_sha256=sha(dest/'clean_predictions.csv'))
    write_json(dest/'metrics.json',metric);print('COMPLETED',name,fold,metric['clean']['weighted_f1'],metric['clean']['macro_f1'],flush=True)
    return metric
def main():
    a=argparse.ArgumentParser();a.add_argument('action',choices=['smoke','train','pipeline']);a.add_argument('--name',default='DELL-W5-001');a.add_argument('--kind',default='clean');a.add_argument('--lambda',dest='lam',type=float,default=0.);a.add_argument('--fold',type=int,default=4);a.add_argument('--seed',type=int,default=42);a.add_argument('--fraction',type=float,default=1.);a.add_argument('--budget',choices=['epochs','updates'],default='epochs');x=a.parse_args();torch.set_num_threads(4);A=load_all()
    if x.action=='smoke':qualify(A)
    elif x.action=='train':train(A,x.name,x.kind,x.lam,x.fold,x.seed,x.fraction,x.budget)
    else:
        from dell_wave5_pipeline import run
        run(A)
if __name__=='__main__':main()
