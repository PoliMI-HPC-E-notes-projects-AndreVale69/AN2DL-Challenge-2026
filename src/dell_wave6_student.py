"""Offline KD pilot, matched clean-only control, fixed EfficientNet final-stage training.
Teacher targets are in-sample for student-training IDs, but teacher has never seen
student-evaluation IDs/groups. Evaluation uses the student alone.
"""
import argparse,hashlib,json,math,platform,resource,time
from pathlib import Path
import numpy as np,pandas as pd,torch
import torch.nn.functional as F
from dell_wave4_contract import ROOT,MAN,SPL,COLS,PC,clean,require,sha,write_json,checked_probs
from dell_wave5_cache import clean_cache,prefix_hash,WEIGHT
from dell_wave5_train import model,tensors,logits,stats,save_probs,evaluate,frozen_hash,bn_hash,sync
from dell_wave5_pipeline import boot
from dell_wave2_finetune import tail,statehash
from dell_wave6_teacher_v2 import O,T,provenance,load_targets,generate
DEV='xpu'
def loss(student,y,teacher=None,alpha=0.,temperature=4.):
    """Student logits -> log-softmax; teacher already normalized at T.
    T² compensates the high-temperature shrinkage of the soft gradient.
    No additional softmax of a probability target, no gradient to teacher."""
    require(0<=alpha<=1 and temperature>0,'KD parameters')
    ce=F.cross_entropy(student,y)
    if alpha==0:return ce,ce,torch.zeros((),device=student.device)
    q=teacher.detach().float()
    kl=F.kl_div(F.log_softmax(student.float()/temperature,dim=1),q,reduction='batchmean')
    soft=temperature**2*kl
    return (1-alpha)*ce+alpha*soft,ce,soft
def validate_teacher(fold,d):
    _,_,tr,va=provenance(fold);require(d[d.fold!=fold].reset_index(drop=True)[COLS].equals(tr[COLS]),'training IDs')
    q,r=load_targets(fold);return q,r
def train(fold,alpha,d,cache,md):
    name='baseline' if alpha==0 else 'kd_T4_a07'
    dest=O/'runs'/f'{name}_fold{fold}_seed42';require(not dest.exists(),'refuse overwrite '+str(dest));dest.mkdir(parents=True)
    seed=42;tr=np.flatnonzero(d.fold!=fold);va=np.flatnonzero(d.fold==fold)
    require(fold in (1,2,3,4) and set(d.iloc[tr].group).isdisjoint(d.iloc[va].group),'student partition')
    # Map only training indices to teacher rows; validation IDs have no target.
    teacher=None;target_meta=None
    idx={int(i):j for j,i in enumerate(tr)}
    if alpha:
        q,target_meta=validate_teacher(fold,d);teacher=torch.from_numpy(q.astype(np.float32))
    t0=time.perf_counter();m,h,opt=model(seed);fr,bn=frozen_hash(m),bn_hash(m);ph=statehash((k,v) for k,v in m.named_parameters() if v.requires_grad)
    old=json.loads((O.parent/'wave5/cache_report.json').read_text());require(prefix_hash(m)==old['prefix_state_sha256'],'frozen prefix state')
    yall=torch.tensor(d.label.to_numpy());steps=math.ceil(len(tr)/16)
    cfg=dict(experiment='DELL-W6-001' if not alpha else 'DELL-W6-002',name=name,fold=fold,seed=seed,epochs=12,batch=16,optimizer_updates=12*steps,alpha=alpha,temperature=T,hard_label_smoothing=0.,head_lr=.001,backbone_lr=3e-5,weight_decay=.01,dropout=.3,clip=5.,precision='BF16 train, FP32 inference',inference='D4 probability mean',manifest=MAN,split=SPL,pretrained=WEIGHT,clean_cache_sha256=md['sha256'],prefix_state_sha256=old['prefix_state_sha256'],teacher=target_meta,train_count=len(tr),evaluation_count=len(va),source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'src/dell_wave6_teacher_v2.py',ROOT/'src/dell_wave5_train.py',ROOT/'src/dell_wave5_cache.py',ROOT/'src/dell_wave2_finetune.py']},torch=str(torch.__version__),python=platform.python_version(),class_order=list(range(10)),selection='fixed epoch 12')
    write_json(dest/'config.json',cfg);d.iloc[tr][COLS].to_csv(dest/'train_ids.csv',index=False)
    gen=torch.Generator().manual_seed(seed);history=[];updates=0;exposure=0;start=time.perf_counter();torch.xpu.reset_peak_memory_stats()
    for ep in range(1,13):
        e0=time.perf_counter();h.train();m.eval();factor=min(1.,ep/2)*(.1+.9*(1+math.cos(math.pi*(ep-1)/11))/2)
        for pg,lr in zip(opt.param_groups,[.001,3e-5]):pg['lr']=lr*factor
        cs=ks=ls=0.;n=0
        for ii0 in torch.randperm(len(tr),generator=gen).split(16):
            ii=tr[ii0.numpy()];opt.zero_grad(set_to_none=True)
            y=yall[ii].to(DEV);q=teacher[[idx[int(i)] for i in ii]].to(DEV) if alpha else None
            require(q is None or q.shape==(len(ii),10),'target batch')
            with torch.autocast(DEV,dtype=torch.bfloat16):
                z=tail(m,tensors(cache,ii));s=logits(h,z);total,ce,kd=loss(s,y,q,alpha,T)
            require(torch.isfinite(total).item(),'nonfinite loss');total.backward()
            params=[v for pg in opt.param_groups for v in pg['params']]
            torch.nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True);opt.step()
            cs+=ce.item()*len(ii);ks+=kd.item()*len(ii);ls+=total.item()*len(ii);n+=len(ii);updates+=1
        exposure+=n;rec=dict(epoch=ep,updates=updates,clean_exposure=n,ce=cs/n,scaled_kl=ks/n,weighted_ce=(1-alpha)*cs/n,weighted_kl=alpha*ks/n,loss=ls/n,lr_factor=factor,seconds=time.perf_counter()-e0)
        history.append(rec);pd.DataFrame(history).to_csv(dest/'history.csv',index=False);print('STUDENT',name,fold,rec,flush=True)
    sync();duration=time.perf_counter()-start
    require(updates==12*steps and exposure==12*len(tr) and fr==frozen_hash(m) and bn==bn_hash(m) and ph!=statehash((k,v) for k,v in m.named_parameters() if v.requires_grad),'final state/exposure')
    # Archive trainable tensors only, plus the pinned pretrained input needed for restore.
    ck=dict(epoch=12,state={k:v.detach().cpu() for k,v in m.named_parameters() if v.requires_grad},head={k:v.detach().cpu() for k,v in h.state_dict().items()},config=cfg,history=history)
    torch.save(ck,dest/'final.tmp');(dest/'final.tmp').replace(dest/'final.pt')
    t=time.perf_counter();p,_=evaluate(m,h,cache,va)
    val=d.iloc[va].reset_index(drop=True)
    save_probs(dest/'predictions.csv',val[COLS],p)
    # Teacher OOF used strictly here for diagnostic agreement, after all updates.
    hp=pd.read_csv(O/'complete_oof_final_grid/hp_two_block.csv').query('fold == @fold').reset_index(drop=True)
    require(hp[COLS].equals(val[COLS]),'teacher diagnostic IDs')
    teacher_eval=hp[PC].to_numpy()
    y=val.label.to_numpy();a=p.argmax(1);b=teacher_eval.argmax(1)
    evalstats=stats(y,p);agreement=float(np.mean(a==b));class_agreement={str(i):float(np.mean(a[y==i]==b[y==i])) if (y==i).any() else None for i in range(10)}
    result=dict(**evalstats,teacher_agreement=agreement,teacher_agreement_by_class=class_agreement,teacher_correct_student_wrong=int(sum((b==y)&(a!=y))),student_correct_teacher_wrong=int(sum((a==y)&(b!=y))),training_seconds=duration,evaluation_seconds=time.perf_counter()-t,wall_seconds=time.perf_counter()-t0,peak_xpu_mib=torch.xpu.max_memory_allocated()/2**20,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,clean_exposure=exposure,optimizer_updates=updates,frozen_and_bn_unchanged=True,checkpoint_sha256=sha(dest/'final.pt'),prediction_sha256=sha(dest/'predictions.csv'),train_csv_sha256=sha(dest/'train_ids.csv'))
    write_json(dest/'metrics.json',result);print('STUDENT COMPLETE',name,fold,result['weighted_f1'],result['macro_f1'],flush=True)
    return result
def qualify(d,z):
    q,r=validate_teacher(4,d);tr=np.flatnonzero(d.fold!=4)[:8]
    m,h,opt=model(42);fr,bn=frozen_hash(m),bn_hash(m);ph=statehash((k,v) for k,v in m.named_parameters() if v.requires_grad);hh=statehash(h.named_parameters())
    y=torch.tensor(d.label.iloc[tr].to_numpy(),device=DEV);targets=torch.from_numpy(q[:8].astype(np.float32)).to(DEV).requires_grad_(True)
    h.train();opt.zero_grad(set_to_none=True)
    with torch.autocast(DEV,dtype=torch.bfloat16):
        s=logits(h,tail(m,tensors(z,tr)));total,ce,kd=loss(s,y,targets,.7,4.)
    total.backward();params=[v for pg in opt.param_groups for v in pg['params']]
    require(targets.grad is None and all(v.grad is not None and torch.isfinite(v.grad).all().item() for v in params),'gradient/teacher detach')
    torch.nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True);opt.step()
    require(fr==frozen_hash(m) and bn==bn_hash(m) and ph!=statehash((k,v) for k,v in m.named_parameters() if v.requires_grad) and hh!=statehash(h.named_parameters()),'update/freeze')
    write_json(O/'student_smoke.json',dict(ce=ce.item(),scaled_kl=kd.item(),total=total.item(),finite_gradients=True,teacher_detached=True,frozen_bn_unchanged=True,parameter_updates=True,targets_sha256=r['targets_sha256'],training_examples=len(tr)))
def compare(folds):
    a=[];b=[];by=[]
    for f in folds:
        for n,out in [('baseline',a),('kd_T4_a07',b)]:
            p=O/'runs'/f'{n}_fold{f}_seed42';m=json.loads((p/'metrics.json').read_text());require(sha(p/'predictions.csv')==m['prediction_sha256'],'prediction hash');out.append(pd.read_csv(p/'predictions.csv'))
        c=boot(a[-1],b[-1]);by.append(dict(fold=f,**c))
    pa=pd.concat(a).sort_values('id').reset_index(drop=True);pb=pd.concat(b).sort_values('id').reset_index(drop=True)
    require(pa[COLS].equals(pb[COLS]),'contrast ids')
    return dict(folds=folds,baseline=stats(pa.label,pa[PC].to_numpy()),distilled=stats(pb.label,pb[PC].to_numpy()),paired_group_bootstrap=boot(pa,pb),by_fold=by)
def pipeline():
    d=clean().query('fold != 0').reset_index(drop=True);z,md=clean_cache(d);qualify(d,z)
    base=train(4,0.,d,z,md);kd=train(4,.7,d,z,md);res=compare([4]);write_json(O/'fold4_pilot_comparison.json',res)
    gain=kd['weighted_f1']-base['weighted_f1'];promote=gain>=.01 and kd['macro_f1']>=base['macro_f1']
    write_json(O/'kd_promotion.json',dict(promoted=promote,clean_weighted_gain=gain,macro_gain=kd['macro_f1']-base['macro_f1'],rule='predeclared >=0.01 clean weighted F1 gain and nondecreasing explicit ten-class macro F1; exploratory screen'))
    if promote:
        for f in (1,2,3):
            generate(f,'xpu')
            train(f,0.,d,z,md);train(f,.7,d,z,md)
        write_json(O/'confirmation_folds123.json',compare([1,2,3]));write_json(O/'complete_four_fold_comparison.json',compare([1,2,3,4]))
    write_json(O/'kd_complete.json',dict(status='DEVELOPMENT_COMPLETE',promoted=promote,no_fold0=True,no_test=True,no_submission=True,fold4_comparison_sha256=sha(O/'fold4_pilot_comparison.json')))
if __name__=='__main__':
    torch.set_num_threads(4);pipeline()
