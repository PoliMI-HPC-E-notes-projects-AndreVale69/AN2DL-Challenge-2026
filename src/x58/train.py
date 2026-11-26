"""Controlled development-fold training for the X58 experiments.
Baseline protocol from 08_cnn_long_training.ipynb; no outer-fold or test access.
Run from repository root via uv run --locked --no-sync python src/x58/train.py.
"""
import argparse, hashlib, json, math, os, platform, random, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from models import SmallCNN
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import galaxy_features as gf

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/runs/x58'
HASHES={'outputs/splits/split_v1.csv':'bad273c3a8f3e6e651359f2450c9636250bc3a6f0c0ec7e555d650e46e63c9db','outputs/manifests/data_manifest_v1.csv':'99caedaf0b40c0588842b82c819d60d6e68b7edadf8b255e5c3b00b7721655b9'}

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(x,indent=2)); t.replace(p)
def save(p,x):
    t=p.with_suffix(p.suffix+'.tmp'); torch.save(x,t); t.replace(p)
def cpu_state(m): return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}

def selection(inner):
    for path,h in HASHES.items(): assert digest(ROOT/path)==h, f'Unapproved {path}'
    s=pd.read_csv(ROOT/next(iter(HASHES))); m=pd.read_csv(ROOT/list(HASHES)[1]); labels=pd.read_csv(ROOT/'data/train.csv')
    assert len(s)==len(m)==len(labels)==4328 and all(t.id.is_unique for t in [s,m,labels])
    d=s.merge(m,on='id',suffixes=('_s','_m'),validate='one_to_one'); assert len(d)==4328
    assert all(d[k+'_s'].equals(d[k+'_m']) for k in ['label','fold','group','grey'])
    d=m.merge(labels,on='id',suffixes=('', '_official'),validate='one_to_one'); assert len(d)==4328 and d.label.equals(d.label_official)
    assert s.groupby('group').fold.nunique().max()==1
    clean=~m.grey & ~m.blank & m.overlay_decision.eq('clean')
    tr=m[clean & m.fold.isin([f for f in range(1,5) if f!=inner])].reset_index(drop=True); va=m[clean & m.fold.eq(inner)].reset_index(drop=True)
    assert not set(tr.group)&set(va.group) and len(tr)>0 and len(va)>0
    return tr,va

def cache(rows,size,inner,tag):
    # Only selected development images; disk-backed float32 cache, not the whole dataset.
    dest=OUT/'cache'/f'v1_{size}_inner{inner}_{tag}.npy'; dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        tmp=dest.with_suffix('.tmp.npy'); arr=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(len(rows),3,size,size))
        for i,id in enumerate(rows.id):
            with Image.open(ROOT/'data/train'/f'{id}.png') as im: x=np.asarray(im.convert('RGB'))
            assert x.shape==(256,256,3)
            z=gf.asinh_stretch(gf.normalise(x,mode='noise'),3.)
            if size==128: z=z.reshape(128,2,128,2,3).mean((1,3))
            elif size==192: z=F.interpolate(torch.from_numpy(z.transpose(2,0,1)).unsqueeze(0),size=(size,size),mode='area')[0].numpy().transpose(1,2,0)
            elif size!=256: raise ValueError(size)
            arr[i]=z.transpose(2,0,1).astype(np.float32)
        arr.flush(); del arr; tmp.replace(dest)
    x=np.load(dest,mmap_mode='r'); assert x.shape==(len(rows),3,size,size)
    return x

def dihedral(x,k,flip):
    z=torch.rot90(x,k,dims=(2,3)); return torch.flip(z,dims=(3,)) if flip else z

def augment(x,max_shift):
    # Same random draws and transformations as notebook 08; CPU before device transfer.
    k=torch.randint(0,4,(len(x),)); f=torch.rand(len(x))<.5; out=torch.empty_like(x)
    for kk in range(4):
        for ff in (False,True):
            mask=(k==kk)&(f==ff)
            if mask.any(): out[mask]=dihedral(x[mask],kk,ff)
    if max_shift:
        s=torch.randint(-max_shift,max_shift+1,(len(x),2)); out=torch.stack([torch.roll(o,(int(a),int(b)),dims=(1,2)) for o,(a,b) in zip(out,s)])
    return out

def lr_at(step,total,warm):
    return (step+1)/warm if step<warm else .5*(1+math.cos(math.pi*(step-warm)/max(1,total-warm)))

def batch(x,idx): return torch.from_numpy(np.array(x[idx],copy=True))

def sync(device):
    if device.type=='cuda': torch.cuda.synchronize()

@torch.no_grad()
def predict(m,x,device,bs,tta):
    m.eval(); out=[]; views=[(k,f) for k in range(4) for f in (False,True)] if tta else [(0,False)]
    sync(device); t=time.perf_counter()
    for i in range(0,len(x),bs):
        xb=batch(x,slice(i,i+bs)).to(device); p=sum(F.softmax(m(dihedral(xb,k,f)).float(),1) for k,f in views)/len(views); out.append(p.cpu().numpy())
    sync(device); return np.concatenate(out),time.perf_counter()-t

def metrics(y,p):
    pred=p.argmax(1); return dict(weighted_f1=f1_score(y,pred,average='weighted',zero_division=0),macro_f1=f1_score(y,pred,average='macro',labels=list(range(10)),zero_division=0),accuracy=accuracy_score(y,pred),per_class_f1=f1_score(y,pred,average=None,labels=list(range(10)),zero_division=0).tolist(),confusion_matrix=confusion_matrix(y,pred,labels=list(range(10))).tolist())

def main():
    p=argparse.ArgumentParser(); p.add_argument('--id',required=True); p.add_argument('--size',type=int,choices=[128,192,256],default=128); p.add_argument('--arch',choices=['baseline','wide','residual','multiview','c4','c4_matched'],default='baseline'); p.add_argument('--seed',type=int,default=42); p.add_argument('--inner',type=int,choices=[1,2,3,4],default=4); p.add_argument('--epochs',type=int,default=80); p.add_argument('--micro',type=int,default=64); p.add_argument('--resume',action='store_true'); a=p.parse_args(); assert 64%a.micro==0
    torch.set_num_threads(4); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda': torch.cuda.manual_seed_all(a.seed)
    d=OUT/a.id; d.mkdir(parents=True,exist_ok=True); tr,va=selection(a.inner)
    cfg=dict(vars(a)); cfg.pop('resume'); cfg.update(effective_batch=64,peak_lr=.002,weight_decay=.0001,warmup_epochs=3,label_smoothing=.1,max_shift=round(8*a.size/128),precision='fp32',class_order=list(range(10)),manifest_hashes=HASHES,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),code_hashes={f.name:digest(f) for f in Path(__file__).parent.glob('*.py')},torch=torch.__version__,python=platform.python_version(),device=str(device),gpu=torch.cuda.get_device_name() if device.type=='cuda' else None,train_n=len(tr),inner_n=len(va),train_folds=[f for f in range(1,5) if f!=a.inner],validation_fold=a.inner,outer_access=False)
    if (d/'config.json').exists():
        assert a.resume and json.loads((d/'config.json').read_text())==cfg,'Existing run or config changed; choose a new ID'
    else: dump(d/'config.json',cfg)
    print('CONFIG',json.dumps(cfg),flush=True); xtr=cache(tr,a.size,a.inner,'train'); xv=cache(va,a.size,a.inner,'val'); ytr=torch.from_numpy(tr.label.to_numpy()).long(); yv=va.label.to_numpy()
    from models import make_model
    m=make_model(a.arch).to(device); opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001); steps=math.ceil(len(tr)/64); sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:lr_at(s,a.epochs*steps,3*steps)); g=torch.Generator().manual_seed(a.seed)
    hist=[]; best=-1.; best_epoch=0; start=1; prior=0.
    if a.resume and (d/'last.pt').exists():
        ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False); m.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler']); g.set_state(ck['shuffle']); torch.set_rng_state(ck['rng']); random.setstate(ck['python_rng']); np.random.set_state(ck['numpy_rng']);
        if device.type=='cuda': torch.cuda.set_rng_state_all(ck['cuda_rng'])
        hist=ck['history']; best=ck['best']; best_epoch=ck['best_epoch']; start=ck['epoch']+1; prior=ck['elapsed_s']
    param=sum(p.numel() for p in m.parameters()); t0=time.perf_counter(); print('PARAMETERS',param,flush=True)
    for ep in range(start,a.epochs+1):
        m.train(); et=time.perf_counter(); perm=torch.randperm(len(tr),generator=g); loss_sum=0.; preds=[]; targets=[]
        if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
        for j in range(0,len(perm),64):
            ids=perm[j:j+64]; opt.zero_grad()
            # Augment the effective batch once, then microbatch if necessary. BN sees microbatches.
            xb=augment(batch(xtr,ids.numpy()),cfg['max_shift']); yb=ytr[ids]
            for k in range(0,len(ids),a.micro):
                xx=xb[k:k+a.micro].to(device); yy=yb[k:k+a.micro].to(device); logits=m(xx); loss=F.cross_entropy(logits,yy,label_smoothing=.1); (loss*len(yy)/len(ids)).backward(); loss_sum+=loss.item()*len(yy); preds.extend(logits.detach().argmax(1).cpu().tolist()); targets.extend(yy.cpu().tolist())
            opt.step(); sched.step()
        sync(device); train_s=time.perf_counter()-et; peak=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else None
        pv,inf_s=predict(m,xv,device,min(a.micro,64),False); met=metrics(yv,pv); row=dict(epoch=ep,train_loss=loss_sum/len(tr),train_f1=f1_score(targets,preds,average='weighted',zero_division=0),inner_loss=float(-np.log(np.maximum(pv[np.arange(len(yv)),yv],1e-8)).mean()),inner_weighted_f1=met['weighted_f1'],inner_macro_f1=met['macro_f1'],lr=opt.param_groups[0]['lr'],train_s=train_s,validation_s=inf_s,peak_gpu_mib=peak); hist.append(row)
        if row['inner_weighted_f1']>best:
            best=row['inner_weighted_f1']; best_epoch=ep; save(d/'best.pt',dict(model=cpu_state(m),epoch=ep,config=cfg,metrics=met))
        elapsed=prior+time.perf_counter()-t0
        save(d/'last.pt',dict(model=cpu_state(m),optimizer=opt.state_dict(),scheduler=sched.state_dict(),shuffle=g.get_state(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],python_rng=random.getstate(),numpy_rng=np.random.get_state(),history=hist,best=best,best_epoch=best_epoch,epoch=ep,elapsed_s=elapsed)); dump(d/'history.json',hist); print(json.dumps(row),flush=True)
    ck=torch.load(d/'best.pt',map_location='cpu',weights_only=False); m.load_state_dict(ck['model']); single,st=predict(m,xv,device,min(a.micro,64),False); tta,tt=predict(m,xv,device,min(a.micro,64),True)
    for name,prob in [('single',single),('tta',tta)]:
        frame=va[['id','label','group','fold']].copy(); frame['prediction']=prob.argmax(1)
        for c in range(10): frame[f'p{c}']=prob[:,c]
        frame.to_csv(d/f'inner_predictions_{name}.csv',index=False)
    dump(d/'results.json',dict(parameters=param,best_epoch=best_epoch,checkpoint_selection_f1=best,single=metrics(yv,single),tta=metrics(yv,tta),training_s=prior+time.perf_counter()-t0,peak_gpu_mib=max([r['peak_gpu_mib'] or 0 for r in hist]),single_images_s=len(va)/st,tta_images_s=len(va)/tt,status='complete',scope='inner development fold only; no outer or test results')); print('COMPLETE',a.id,flush=True)

if __name__=='__main__': main()
