"""Matched head-only vs last-block tuning with C4-cached deterministic prefix.
Only folds 1–4. Each epoch samples one of the four exact transformed inputs per
training image. Validation averages the four class-probability vectors; also
records single-view F1. No random augmentation is applied to cached tokens.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="4"
import argparse, copy, hashlib, json, math, time, threading, subprocess, resource
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import f1_score,log_loss
from hp_wave2 import W2, DEVICE, RadialPool, backbone, prefix, tail, representation, load_cache, dev, seed_all, sync, reset, hardware, atomic_json, save_probs
from hp_foundation import OUT, ROOT, SPLIT, MANIFEST, sha, git, metrics, CLASSES, load_image

class EpochMonitor:
    """Sample device-wide temperature/utilization during actual GPU training."""
    def __init__(self, enabled):
        self.enabled=enabled; self.stop=threading.Event(); self.samples=[]
    def start(self):
        if not self.enabled: return
        self.thread=threading.Thread(target=self._run,daemon=True); self.thread.start()
    def _run(self):
        while not self.stop.is_set():
            try:
                a=subprocess.check_output(["nvidia-smi","--query-gpu=temperature.gpu,utilization.gpu,memory.used","--format=csv,noheader,nounits"],text=True,timeout=3).strip().split(",")
                self.samples.append([int(v) for v in a])
            except Exception: pass
            self.stop.wait(2)
    def finish(self):
        self.stop.set()
        if not self.enabled: return {}
        self.thread.join(timeout=4)
        if not self.samples: return {"gpu_samples":0}
        a=np.asarray(self.samples)
        return {"gpu_samples":len(a),"temperature_max_c":int(a[:,0].max()),"gpu_utilization_mean_pct":float(a[:,1].mean()),"device_used_peak_mib":int(a[:,2].max())}

class LastBlockClassifier(nn.Module):
    """Train only specified final block plus linear head; frozen norm stays fixed.
    Head-only mode can use compact output features directly without GPU prefix.
    """
    def __init__(self,dim,kind,model=None):
        super().__init__()
        self.kind=kind; self.model=model; self.pool=RadialPool()
        self.head=nn.Sequential(nn.LayerNorm(dim*{"cls":1,"radial":3,"cls_radial":4}[kind],elementwise_affine=False),nn.Dropout(.1),nn.Linear(dim*{"cls":1,"radial":3,"cls_radial":4}[kind],10))
        if model is not None:
            model.requires_grad_(False); model.blocks[-1].requires_grad_(True)
    def train(self,mode=True):
        super().train(mode)
        if self.model is not None:
            self.model.eval(); self.model.blocks[-1].train(mode)
        return self
    def forward(self,x):
        if self.model is not None: x=representation(tail(self.model,x),self.pool,self.kind)
        return self.head(x)
    def train_state(self):
        return {k:p.detach().cpu().clone() for k,p in self.named_parameters() if p.requires_grad}
    def restore(self,state):
        named={k:p for k,p in self.named_parameters() if p.requires_grad}
        assert set(named)==set(state)
        with torch.no_grad():
            for k,p in named.items(): p.copy_(state[k].to(p.device))
def frozen_digest(m):
    """Hash exact frozen parameter bytes (one-time before/after run)."""
    h=hashlib.sha256()
    for name,p in m.named_parameters():
        if not p.requires_grad:
            h.update(name.encode()); h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def torch_atomic(value,path):
    tmp=path.with_suffix(path.suffix+".tmp"); torch.save(value,tmp); tmp.replace(path)
def tensor_batch(p,idx,views,device):
    # Advanced indexing selects exactly the original deterministic image orbit.
    return torch.from_numpy(np.ascontiguousarray(p[idx,views])).to(device)
def validate(model,p,idx,labels,batch,device):
    model.eval(); allp=[]; loss=0.; single=[]
    with torch.inference_mode():
        for start in range(0,len(idx),batch):
            ids=idx[start:start+batch]
            ps=[]
            for v in range(p.shape[1]):
                x=tensor_batch(p,ids,np.full(len(ids),v),device)
                ps.append(model(x).softmax(1).cpu().numpy())
            a=np.stack(ps,axis=1); allp.append(a.mean(1)); single.append(a[:,0])
    pp=np.concatenate(allp); single=np.concatenate(single); y=labels[idx]
    return pp,dict(weighted_f1=f1_score(y,pp.argmax(1),average="weighted",labels=CLASSES),macro_f1=f1_score(y,pp.argmax(1),average="macro",labels=CLASSES),val_loss=log_loss(y,pp,labels=CLASSES),single_view_f1=f1_score(y,single.argmax(1),average="weighted",labels=CLASSES))
def make_model(kind,pooling,tune,device):
    m,meta=backbone(kind); dim=m.embed_dim
    if not tune: m=None
    net=LastBlockClassifier(dim,pooling,m).to(device)
    return net,meta
def smoke(a):
    """Real-image ViT-S/B qualification, cached-prefix vs full path, optimizer groups,
    independent 8/16/32 batch training trials and finite gradient checks.
    """
    d=dev(); d=d[d.fold.isin([1,2,3])]
    seed_all(a.seed); model,meta=make_model(a.kind,"radial",True,DEVICE)
    x=torch.stack([load_image(i,224) for i in d.id.iloc[:32]]).to(DEVICE)
    y=torch.tensor(d.label.iloc[:32].to_numpy(),device=DEVICE)
    z=prefix(model.model,x)
    before=frozen_digest(model)
    initial=model.train_state(); records=[]
    for bs in (8,16,32):
        model.restore(initial)
        opt=torch.optim.AdamW([{"params":model.model.blocks[-1].parameters(),"lr":3e-5},{"params":model.head.parameters(),"lr":1e-3}],weight_decay=.01)
        model.train(); reset(); sync(); t=time.perf_counter(); losses=[]
        for step in range(4):
            opt.zero_grad(set_to_none=True)
            out=model(z[:bs]); loss=F.cross_entropy(out,y[:bs]); loss.backward()
            assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
            assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
            opt.step(); losses.append(float(loss.detach()))
        sync(); dt=time.perf_counter()-t
        assert frozen_digest(model)==before
        state=model.train_state(); changed={k:bool((v!=initial[k]).any()) for k,v in state.items()}
        assert all(changed.values())
        model.restore(initial); assert all(torch.equal(v,initial[k]) for k,v in model.train_state().items())
        rec=dict(batch=bs,steps=4,loss=losses,images_per_second=bs*4/dt,seconds=dt,hardware=hardware(),changed_tensors=sum(changed.values()),frozen_unchanged=True,restoration_exact=True)
        records.append(rec); print("SMOKE",a.kind,rec,flush=True)
    out=W2/f"qualification_{a.kind}.json"; atomic_json(out,dict(backbone=meta,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),precision="float32",records=records))
def train(a):
    tune=a.tune
    if a.single_view:
        assert not tune, "Single-view control is frozen only"
        d=dev(); c=OUT/f"cache_{a.kind}_224_1view"; meta=json.loads((c/"metadata.json").read_text())
        assert sha(c/"embeddings.npz")==meta["embedding_sha256"]
        old=np.load(c/"embeddings.npz",allow_pickle=False); ix=pd.Index(old["ids"]).get_indexer(d.id)
        assert (ix>=0).all() and np.array_equal(old["labels"][ix],d.label) and np.array_equal(old["fold"][ix],d.fold) and np.array_equal(old["groups"][ix],d.group)
        z={"cls_views":old["cls"][ix,None,:],"radial_views":old["radial"][ix,None,:]}; meta["compact_sha256"]=meta["embedding_sha256"]; rest=[]
    else: d,z,meta,*rest=load_cache(a.kind,need_prefix=tune)
    device=DEVICE if tune else torch.device("cpu")
    if tune: p=rest[0]
    else:
        if a.pool=="cls": p=z["cls_views"]
        elif a.pool=="radial": p=z["radial_views"]
        else: p=np.concatenate([z["cls_views"],z["radial_views"]],axis=-1)
    labels=d.label.to_numpy(); tr=np.flatnonzero(d.fold.ne(a.fold).to_numpy()); va=np.flatnonzero(d.fold.eq(a.fold).to_numpy())
    assert not set(d.group.iloc[tr])&set(d.group.iloc[va])
    out=W2/"finetune"/f"{a.id}_{a.kind}_{a.pool}_fold{a.fold}_seed{a.seed}"
    out.mkdir(parents=True,exist_ok=True)
    if (out/"metrics.json").exists(): print("ALREADY COMPLETE",out,flush=True); return
    seed_all(a.seed); net,base=make_model(a.kind,a.pool,tune,device)
    groups=[{"params":list(net.head.parameters()),"lr":a.head_lr}]
    if tune: groups.insert(0,{"params":list(net.model.blocks[-1].parameters()),"lr":a.backbone_lr})
    expected={id(p) for p in net.parameters() if p.requires_grad}; actual=[id(p) for g in groups for p in g["params"]]
    assert set(actual)==expected and len(actual)==len(expected)
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    # Linear warm-up followed by cosine decay, per optimizer update.
    effective=a.batch*a.accum; updates=math.ceil(math.ceil(len(tr)/a.batch)/a.accum)
    warm=max(1,2*updates); total=a.epochs*updates
    def scale(step):
        if step<warm: return (step+1)/warm
        return .5*(1+math.cos(math.pi*min(1,(step-warm)/max(1,total-warm))))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,scale)
    config=dict(experiment=a.id,backbone=a.kind,model=base,trainable_blocks=int(tune),pooling=a.pool,fold=a.fold,seed=a.seed,epochs=a.epochs,batch=a.batch,effective_batch=effective,accumulation=a.accum,backbone_lr=a.backbone_lr,head_lr=a.head_lr,optimizer="AdamW",weight_decay=.01,warmup_epochs=2,schedule="cosine",dropout=.1,precision="float32",device=str(device),training_views="single original view" if a.single_view else "uniform random C4 view per image per epoch",validation_views="single original view" if a.single_view else "C4 mean class probabilities",train_count=len(tr),val_count=len(va),trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),total_backbone_parameters=base["parameters"],split_sha256=sha(SPLIT),manifest_sha256=sha(MANIFEST),cache_sha256=meta["compact_sha256"],prefix_sha256=meta["prefix_sha256"] if tune else None,git_commit=git("rev-parse","HEAD"),script_sha256=sha(Path(__file__)),pooling_script_sha256=sha(Path(__file__).with_name("hp_wave2.py")))
    if (out/"config.json").exists(): assert json.loads((out/"config.json").read_text())==config
    else: atomic_json(out/"config.json",config)
    frozen_before=frozen_digest(net); initial=net.train_state(); hist=[]; best=-1; first=0; elapsed=0
    if (out/"last.pt").exists():
        ck=torch.load(out/"last.pt",map_location="cpu",weights_only=True)
        net.restore(ck["state"]); opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"]); hist=ck["history"]; best=ck["best"]; first=ck["epoch"]; elapsed=ck["elapsed_seconds"]
        print("RESUMING",out,first,flush=True)
    for ep in range(first,a.epochs):
        seed_all(a.seed+ep+1000); rng=np.random.default_rng(a.seed+ep+1000)
        ix=rng.permutation(tr); view=rng.integers(0,p.shape[1],size=len(ix)); net.train()
        if tune: reset()
        if tune: sync()
        monitor=EpochMonitor(tune and device.type=="cuda"); monitor.start(); start=time.perf_counter(); loss_sum=0.; seen=0; opt.zero_grad(set_to_none=True); batches=math.ceil(len(ix)/a.batch)
        for j,st in enumerate(range(0,len(ix),a.batch)):
            ids=ix[st:st+a.batch]; xx=tensor_batch(p,ids,view[st:st+a.batch],device); yy=torch.from_numpy(labels[ids]).long().to(device)
            logits=net(xx); loss=F.cross_entropy(logits,yy,reduction="sum")
            # Normalize by actual examples in this accumulation window, including final partial window.
            window_start=(j//a.accum)*a.accum*a.batch
            window_n=min(effective,len(ix)-window_start)
            (loss/window_n).backward(); loss_sum+=float(loss.detach()); seen+=len(ids)
            if j==0 and ep==first:
                assert all(q.grad is None for q in net.parameters() if not q.requires_grad)
                assert all(q.grad is not None and torch.isfinite(q.grad).all().item() for q in net.parameters() if q.requires_grad)
            if (j+1)%a.accum==0 or j+1==batches:
                nn.utils.clip_grad_norm_([q for q in net.parameters() if q.requires_grad],1.0,error_if_nonfinite=True)
                opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        if tune: sync()
        train_time=time.perf_counter()-start; train_hw=hardware() if tune else {"cpu_max_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
        train_hw.update(monitor.finish())
        probs,val=validate(net,p,va,labels,a.batch,device)
        if tune: sync()
        rec=dict(epoch=ep+1,train_loss=loss_sum/seen,train_seconds=train_time,epoch_seconds=time.perf_counter()-start,train_images_per_second=seen/train_time,lrs=[g["lr"] for g in opt.param_groups],hardware=train_hw,**val)
        assert math.isfinite(rec["train_loss"]) and math.isfinite(rec["val_loss"])
        hist.append(rec); elapsed+=rec["epoch_seconds"]
        if val["weighted_f1"]>best:
            best=val["weighted_f1"]; torch_atomic({"state":net.train_state(),"epoch":ep+1,"config":config},out/"best.pt")
            save_probs(out,d.iloc[va],probs)
        torch_atomic(dict(state=net.train_state(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),history=hist,epoch=ep+1,best=best,elapsed_seconds=elapsed),out/"last.pt")
        atomic_json(out/"history.json",hist)
        print("EPOCH",a.id,a.kind,a.pool,a.fold,ep+1,rec,flush=True)
    ck=torch.load(out/"best.pt",map_location="cpu",weights_only=True); net.restore(ck["state"])
    probs,val=validate(net,p,va,labels,a.batch,device); assert abs(val["weighted_f1"]-best)<1e-7
    assert frozen_digest(net)==frozen_before
    changed={k:bool((v!=initial[k]).any()) for k,v in net.train_state().items()}
    assert all(changed.values())
    save_probs(out,d.iloc[va],probs)
    result=dict(**config,best_epoch=ck["epoch"],seconds=elapsed,peak_vram_mib=max((r["hardware"].get("peak_allocated_mib",0) for r in hist),default=0) if tune else None,peak_reserved_mib=max((r["hardware"].get("peak_reserved_mib",0) for r in hist),default=0) if tune else None,frozen_unchanged=True,changed_trainable_tensors=sum(changed.values()),checkpoint_bytes=(out/"best.pt").stat().st_size,history=hist,**metrics(labels[va],probs))
    atomic_json(out/"metrics.json",result); print("TRAIN COMPLETE",a.id,a.kind,a.pool,a.fold,{k:result[k] for k in ("weighted_f1","macro_f1","best_epoch","seconds","peak_vram_mib")},flush=True)
def main():
    p=argparse.ArgumentParser(); p.add_argument("stage",choices=["smoke","train"]); p.add_argument("--kind",choices=["small","base"],default="small"); p.add_argument("--id",default="HP-W2-smoke"); p.add_argument("--pool",choices=["cls","radial","cls_radial"],default="radial"); p.add_argument("--tune",action="store_true"); p.add_argument("--single-view",action="store_true"); p.add_argument("--fold",type=int,choices=[1,2,3,4],default=4); p.add_argument("--seed",type=int,default=42); p.add_argument("--epochs",type=int,default=20); p.add_argument("--batch",type=int,default=32); p.add_argument("--accum",type=int,default=1); p.add_argument("--head-lr",type=float,default=.001); p.add_argument("--backbone-lr",type=float,default=3e-5); a=p.parse_args(); torch.set_num_threads(4)
    (smoke if a.stage=="smoke" else train)(a)
if __name__=="__main__": main()
