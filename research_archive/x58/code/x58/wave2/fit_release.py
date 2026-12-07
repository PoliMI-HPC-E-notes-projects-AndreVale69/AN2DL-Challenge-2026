"""Fixed-schedule training for smaller invariant screening and authorized final fitting.

Default scope is development only. Full clean training requires explicit authorization,
and has no validation-based checkpoint selection. No test access in this module.
"""
import argparse,math,random,time,json,subprocess,platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import f1_score
from export_fixed import train,make,export,W2,ROOT

def approved_paths(manifest,split):
    for p,key in [(manifest,list(train.HASHES)[1]),(split,list(train.HASHES)[0])]:
        if train.digest(p)!=train.HASHES[key]:
            raise ValueError(f'Unapproved manifest/split: {p}')
    return train.HASHES.copy()

def all_clean():
    # Access outer fold data only in the explicitly authorized full-training mode.
    train.selection(4) # verify official labels, manifest and group membership first
    m=pd.read_csv(ROOT/list(train.HASHES)[1])
    return m[~m.grey & ~m.blank & m.overlay_decision.eq('clean')].reset_index(drop=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--id',required=True)
    p.add_argument('--arch',choices=['baseline','c4_matched','multiview','small_shared'],required=True)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--micro',type=int,default=16)
    p.add_argument('--manifest',type=Path,required=True); p.add_argument('--split',type=Path,required=True)
    s=p.add_mutually_exclusive_group(required=True); s.add_argument('--fold',type=int,choices=[1,2,3,4]); s.add_argument('--all-clean',action='store_true')
    p.add_argument('--authorize-all-clean',action='store_true')
    a=p.parse_args()
    if a.all_clean and not a.authorize_all_clean: p.error('Full clean fitting requires explicit authorization')
    if a.micro<=0 or 64%a.micro: p.error('Microbatch must divide 64')
    if not a.id or Path(a.id).name!=a.id or a.id in ('.','..'): p.error('Invalid run ID')
    approved_paths(a.manifest,a.split)
    d=W2/'raw'/a.id
    if d.exists(): raise FileExistsError(d)
    tr,va=(all_clean(),None) if a.all_clean else train.selection(a.fold)
    train.OUT=W2/'raw'
    torch.set_num_threads(4); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    device=torch.device('cuda'); d.mkdir(parents=True)
    cfg=dict(id=a.id,arch=a.arch,size=128,inner=a.fold,seed=a.seed,epochs=80,micro=a.micro,effective_batch=64,peak_lr=.002,weight_decay=.0001,label_smoothing=.1,warmup_epochs=3,max_shift=8,precision='fp32',manifest_hashes=train.HASHES,manifest_path=str(a.manifest),split_path=str(a.split),train_folds=sorted(tr.fold.unique().tolist()),validation_fold=a.fold,train_n=len(tr),inner_n=0 if va is None else len(va),outer_access=a.all_clean,checkpoint_selection='fixed epoch 80',class_order=list(range(10)),code_hashes={f.name:train.digest(f) for f in Path(train.__file__).parent.glob('*.py')},runner_sha256=train.digest(Path(__file__)),exporter_sha256=train.digest(Path(__file__).with_name('export_fixed.py')),commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),torch=torch.__version__,python=platform.python_version())
    train.dump(d/'config.json',cfg); print('CONFIG',json.dumps(cfg),flush=True)
    # Separate cache namespace for full-data fitting; no reuse of development cache by accident.
    tag='all_clean' if a.all_clean else a.fold
    xtr=train.cache(tr,128,tag,'train'); ytr=torch.tensor(tr.label.to_numpy(),dtype=torch.long)
    xv=None if va is None else train.cache(va,128,a.fold,'val'); yv=None if va is None else va.label.to_numpy()
    m=make(a.arch).to(device); opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001)
    steps=math.ceil(len(tr)/64); sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:train.lr_at(s,80*steps,3*steps)); g=torch.Generator().manual_seed(a.seed)
    hist=[]; t0=time.perf_counter(); print('PARAMETERS',sum(p.numel() for p in m.parameters()),flush=True)
    for ep in range(1,81):
        m.train(); et=time.perf_counter(); perm=torch.randperm(len(tr),generator=g); loss_sum=0.; preds=[]; targets=[]; torch.cuda.reset_peak_memory_stats()
        for j in range(0,len(perm),64):
            ids=perm[j:j+64]; opt.zero_grad(); xb=train.augment(train.batch(xtr,ids.numpy()),8); yb=ytr[ids]
            for k in range(0,len(ids),a.micro):
                xx=xb[k:k+a.micro].to(device); yy=yb[k:k+a.micro].to(device); logits=m(xx)
                loss=F.cross_entropy(logits,yy,label_smoothing=.1); (loss*len(yy)/len(ids)).backward()
                loss_sum+=loss.item()*len(yy); preds.extend(logits.detach().argmax(1).cpu().tolist()); targets.extend(yy.cpu().tolist())
            opt.step(); sched.step()
        train.sync(device); ts=time.perf_counter()-et; peak=torch.cuda.max_memory_allocated()/2**20
        row=dict(epoch=ep,train_loss=loss_sum/len(tr),train_f1=f1_score(targets,preds,average='weighted',zero_division=0),lr=opt.param_groups[0]['lr'],train_s=ts,peak_gpu_mib=peak)
        if va is not None:
            pv,inf_s=train.predict(m,xv,device,min(a.micro,64),False); met=train.metrics(yv,pv)
            row.update(inner_weighted_f1=met['weighted_f1'],inner_macro_f1=met['macro_f1'],validation_s=inf_s)
        hist.append(row)
        train.save(d/'last.pt',dict(model=train.cpu_state(m),config=cfg,epoch=ep,history=hist,elapsed_s=time.perf_counter()-t0))
        train.dump(d/'history.json',hist); print(json.dumps(row),flush=True)
    if va is not None: export(d,W2/'fixed'/a.id)
    print('FIXED TRAIN COMPLETE',a.id,flush=True)
if __name__=='__main__': main()
