"""Fixed schedule training and portable inference for DINOv2. Never select on held-out fold.
For Wave 3, approved original manifest and only folds 1-4. New manifests require
a distinct cache and explicit digest; direct mode is provided for that use.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import argparse,json,time,math,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image
from hp_foundation import ROOT,OUT,SPLIT,MANIFEST,MEAN,STD,sha,git,load_image
from hp_wave2 import DEVICE,W2,dev,backbone,prefix,tail,representation,seed_all,reset,sync,hardware,atomic_json,WEIGHT_HASH
from hp_wave2_train import LastBlockClassifier,frozen_digest,torch_atomic,tensor_batch,EpochMonitor
from hp_wave3 import W3 as OLD_W3,COLS,PC,save,score,aggregate,eval_logits,readprob
from hp_wave2_summary import paired
from hp_wave1_summary import grouped_ci

W3=OUT/"wave4"

class AdaptedClassifier(LastBlockClassifier):
    def __init__(self,m,pooling,blocks):
        super().__init__(m.embed_dim,pooling,m)
        self.blocks=blocks
        for b in self.model.blocks[-blocks:]:b.requires_grad_(True)
    def train(self,mode=True):
        super().train(mode)
        for b in self.model.blocks[-self.blocks:]:b.train(mode)
        return self
    def forward(self,z):return self.head(representation(tail(self.model,z,self.blocks),self.pool,self.kind))
    def images(self,x):return self(prefix(self.model,x,self.blocks))

def ids_hash(d):return hashlib.sha256("\n".join(d.id).encode()).hexdigest()
def cache_path(blocks):return W2/"prefix_base_224_c4" if blocks==1 else (OLD_W3 if blocks==2 else W3)/f"prefix_base_blocks{blocks}_224_c4"
def prepare(blocks,batch=16):
    assert blocks in (2,4,6)
    d=dev();out=cache_path(blocks);out.mkdir(parents=True,exist_ok=True)
    if (out/"metadata.json").exists():return
    m,meta=backbone("base");m=m.to(DEVICE).eval();D=m.embed_dim
    identity=dict(blocks=blocks,prefix_blocks=12-blocks,ids_sha256=ids_hash(d),checkpoint_sha256=meta["checkpoint_sha256"],manifest_sha256=sha(MANIFEST),split_sha256=sha(SPLIT),views=[0,90,180,270],preprocessing="Wave 1 full RGB bicubic resize 224, ImageNet mean/std",precision="float32")
    progress=out/"progress.json"; start=0; prior=0
    if progress.exists():
        st=json.loads(progress.read_text());assert st["identity"]==identity;start=st["completed"];prior=st["seconds"];p=np.lib.format.open_memmap(out/"prefix.npy",mode="r+")
    else:
        p=np.lib.format.open_memmap(out/"prefix.npy",mode="w+",dtype=np.float32,shape=(len(d),4,257,D));d[COLS].to_csv(out/"ids.csv",index=False)
    x=torch.stack([load_image(i,224) for i in d[d.fold.ne(4)].id.iloc[:32]]).to(DEVICE)
    with torch.no_grad():
        z=prefix(m,x,blocks);v=tail(m,z,blocks);full=m.forward_features(x)
        error=float((v[:,0]-full["x_norm_clstoken"]).abs().max());pe=float((v[:,1:]-full["x_norm_patchtokens"]).abs().max())
        assert torch.allclose(v[:,0],full["x_norm_clstoken"],atol=2e-5,rtol=2e-5) and torch.allclose(v[:,1:],full["x_norm_patchtokens"],atol=2e-5,rtol=2e-5)
    net=AdaptedClassifier(m,"cls",blocks).to(DEVICE);net.train();initial=net.train_state();frozen=frozen_digest(net)
    opt=torch.optim.AdamW([q for q in net.parameters() if q.requires_grad],lr=3e-5)
    reset();loss=net(z).square().mean();loss.backward();assert torch.isfinite(loss)
    assert all(q.grad is None for q in net.parameters() if not q.requires_grad)
    assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in net.parameters() if q.requires_grad)
    opt.step();assert frozen_digest(net)==frozen and all((v!=initial[k]).any() for k,v in net.train_state().items())
    net.restore(initial);assert all(torch.equal(v,initial[k]) for k,v in net.train_state().items());m.eval();m.zero_grad(set_to_none=True)
    atomic_json(out/"qualification.json",dict(cls_max_abs=error,patch_max_abs=pe,batch=32,trainable_blocks=blocks,frozen_unchanged=True,all_trainable_changed=True,hardware=hardware()))
    del opt,net,z,v,full,x,initial; m.requires_grad_(False);reset();t=time.perf_counter()
    for i in range(start,len(d),batch):
        x=torch.stack([load_image(j,224) for j in d.id.iloc[i:i+batch]]).to(DEVICE)
        with torch.no_grad():
            for v in range(4):
                a=prefix(m,torch.rot90(x,v,(-2,-1)),blocks);assert torch.isfinite(a).all();p[i:i+len(x),v]=a.cpu().numpy()
        if i%(batch*10)==0 or i+len(x)==len(d):
            p.flush();st=dict(identity=identity,completed=i+len(x),total=len(d),seconds=prior+time.perf_counter()-t,hardware=hardware());atomic_json(progress,st);print("PREFIX",blocks,st["completed"],st["total"],flush=True)
    sync();dt=prior+time.perf_counter()-t
    atomic_json(out/"metadata.json",dict(**identity,model=meta,prefix_sha256=sha(out/"prefix.npy"),ids_csv_sha256=sha(out/"ids.csv"),shape=list(p.shape),seconds=dt,hardware=hardware(),git_commit=git("rev-parse","HEAD"),script_sha256=sha(Path(__file__))))
    print("PREFIX COMPLETE",blocks,dt,flush=True)
def load_prefix(blocks,d):
    c=cache_path(blocks);m=json.loads((c/"metadata.json").read_text());assert m["prefix_blocks"]==12-blocks and m["checkpoint_sha256"]==WEIGHT_HASH["base"]
    assert m["manifest_sha256"]==sha(MANIFEST) and m["split_sha256"]==sha(SPLIT)
    assert pd.read_csv(c/"ids.csv").equals(d[COLS].reset_index(drop=True))
    assert m["ids_csv_sha256"]==sha(c/"ids.csv")
    p=np.load(c/"prefix.npy",mmap_mode="r");assert p.shape==(len(d),4,257,768) and p.dtype==np.float32
    return p,m
def approved_manifest(path,digest):
    """Explicitly approved input: no new labels or folds silently introduced.
    Direct training supports an approved subset of original clean development rows.
    New selection containing other rows must have a separately reviewed protocol.
    """
    assert sha(path)==digest
    a=pd.read_csv(path); assert set(COLS)<=set(a.columns) and a.id.is_unique
    assert set(a.fold)<={1,2,3,4};base=dev().set_index("id")
    assert set(a.id)<=set(base.index)
    for k in ("label","fold","group"):assert np.array_equal(a[k],base.loc[a.id,k])
    return a[COLS].sort_values("id").reset_index(drop=True)
def train(a):
    d=dev() if not a.manifest else approved_manifest(Path(a.manifest),a.manifest_sha256)
    if a.manifest:assert a.direct,"Explicit manifest uses direct rendering, not an unrelated cache"
    if a.fold==-1:
        assert a.manifest and a.direct, "All-development final fitting requires explicitly approved manifest and direct mode"
    tr=np.flatnonzero(d.fold.ne(a.fold).to_numpy());va=np.flatnonzero(d.fold.eq(a.fold).to_numpy()); assert len(tr)>0 and (len(va)>0 or a.fold==-1) and not set(d.group.iloc[tr])&set(d.group.iloc[va])
    out=W3/"train"/f"{a.id}_b{a.blocks}_{a.pool}_fold{a.fold}_seed{a.seed}";out.mkdir(parents=True,exist_ok=True)
    if (out/"metrics.json").exists():return
    p,meta=load_prefix(a.blocks,d) if not a.direct else (None,{})
    seed_all(a.seed);m,base=backbone("base");net=AdaptedClassifier(m,a.pool,a.blocks).to(DEVICE)
    params=[q for b in net.model.blocks[-a.blocks:] for q in b.parameters()]
    groups=[{"params":params,"lr":3e-5},{"params":list(net.head.parameters()),"lr":.001}]
    assert {id(q) for g in groups for q in g["params"]}=={id(q) for q in net.parameters() if q.requires_grad}
    if getattr(a,"llrd",False):
        groups=[{"params":list(b.parameters()),"lr":3e-5*.8**(a.blocks-1-i)} for i,b in enumerate(net.model.blocks[-a.blocks:])]+[{"params":list(net.head.parameters()),"lr":.001}]
    opt=torch.optim.AdamW(groups,weight_decay=.01);effective=a.batch*a.accum;assert effective==32
    updates=math.ceil(math.ceil(len(tr)/a.batch)/a.accum);warm=max(1,2*updates);total=a.epochs*updates
    def scale(step):
        return (step+1)/warm if step<warm else .5*(1+math.cos(math.pi*min(1,(step-warm)/max(1,total-warm))))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,scale)
    config=dict(experiment=a.id,model=base,blocks=a.blocks,pooling=a.pool,fold=a.fold,seed=a.seed,epochs=a.epochs,batch=a.batch,accum=a.accum,effective_batch=effective,backbone_lr=3e-5,head_lr=.001,weight_decay=.01,dropout=.1,warmup_epochs=2,precision="float32",checkpoint_policy="predetermined final epoch only; held-out fold evaluated once after training",train_count=len(tr),val_count=len(va),train_ids_sha256=ids_hash(d.iloc[tr]),validation_ids_sha256=ids_hash(d.iloc[va]),manifest_sha256=a.manifest_sha256 if a.manifest else sha(MANIFEST),split_sha256=sha(SPLIT),prefix_sha256=meta.get("prefix_sha256"),preprocessing="Wave 1 full RGB bicubic resize 224, ImageNet mean/std",training_views="random C4",inference="C4 probability",trainable_parameters=sum(q.numel() for q in net.parameters() if q.requires_grad),git_commit=git("rev-parse","HEAD"),script_sha256=sha(Path(__file__)))
    config["layerwise_lr_decay"]=.8 if getattr(a,"llrd",False) else None
    config["optimizer_group_base_lrs"]=[g["initial_lr"] for g in opt.param_groups]
    config["microbatch_note"]="effective batch32; dropout RNG and floating-point accumulation may differ" if a.accum>1 else "unchanged batch32"
    cp=out/"config.json"
    if cp.exists():assert json.loads(cp.read_text())==config
    else:atomic_json(cp,config)
    frozen=frozen_digest(net);initial=net.train_state();hist=[];first=0
    if (out/"last.pt").exists():
        ck=torch.load(out/"last.pt",map_location="cpu",weights_only=True);assert ck["config"]==config;net.restore(ck["state"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"]);hist=ck["history"];first=ck["epoch"]
    labels=d.label.to_numpy()
    def batch_tokens(ii,views):
        if p is not None:return tensor_batch(p,ii,views,DEVICE)
        x=torch.stack([torch.rot90(load_image(d.id.iloc[i],224),int(v),(-2,-1)) for i,v in zip(ii,views)]).to(DEVICE)
        return prefix(net.model,x,a.blocks)
    for ep in range(first,a.epochs):
        seed_all(a.seed+ep+1000);rng=np.random.default_rng(a.seed+ep+1000);ix=rng.permutation(tr);views=rng.integers(0,4,size=len(ix));net.train()
        reset();sync();mon=EpochMonitor(True);mon.start();t=time.perf_counter();loss_sum=0.;opt.zero_grad(set_to_none=True);batches=math.ceil(len(ix)/a.batch)
        for j,st in enumerate(range(0,len(ix),a.batch)):
            ii=ix[st:st+a.batch];xx=batch_tokens(ii,views[st:st+a.batch]);yy=torch.from_numpy(labels[ii]).long().to(DEVICE)
            loss=F.cross_entropy(net(xx),yy,reduction="sum");n=min(effective,len(ix)-(j//a.accum)*a.accum*a.batch);(loss/n).backward();loss_sum+=float(loss.detach())
            if j==0 and ep==first:
                assert all(q.grad is None for q in net.parameters() if not q.requires_grad) and all(q.grad is not None and torch.isfinite(q.grad).all() for q in net.parameters() if q.requires_grad)
            if (j+1)%a.accum==0 or j+1==batches:
                nn.utils.clip_grad_norm_([q for q in net.parameters() if q.requires_grad],1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);sched.step()
        sync();dt=time.perf_counter()-t;h=hardware();h.update(mon.finish());rec=dict(epoch=ep+1,train_loss=loss_sum/len(tr),seconds=dt,images_per_second=len(tr)/dt,hardware=h,lrs=[g["lr"] for g in opt.param_groups]);assert math.isfinite(rec["train_loss"]);hist.append(rec)
        torch_atomic(dict(state=net.train_state(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),history=hist,epoch=ep+1,config=config),out/"last.pt");atomic_json(out/"history.json",hist);print("TRAIN",a.id,a.fold,a.seed,rec,flush=True)
    ck=torch.load(out/"last.pt",map_location="cpu",weights_only=True);assert ck["epoch"]==a.epochs;net.restore(ck["state"]);assert frozen_digest(net)==frozen
    assert all((v!=initial[k]).any() for k,v in net.train_state().items());torch_atomic(dict(state=net.train_state(),epoch=a.epochs,config=config),out/"final.pt")
    if a.fold==-1:
        atomic_json(out/"metrics.json",dict(**config,epoch=a.epochs,seconds=sum(h["seconds"] for h in hist),peak_vram_mib=max(h["hardware"]["peak_allocated_mib"] for h in hist),frozen_unchanged=True,checkpoint_sha256=sha(out/"final.pt"),evaluation="none; all supplied approved development rows used for training"));return
    net.eval();reset();sync();t=time.perf_counter();ll=[]
    with torch.inference_mode():
        for j in range(0,len(va),a.batch):
            ii=va[j:j+a.batch];ll.append(np.stack([net(batch_tokens(ii,np.full(len(ii),v))).cpu().numpy() for v in range(4)],1))
    l=np.concatenate(ll);sync();dt=time.perf_counter()-t;np.savez_compressed(out/"logits.npz",ids=d.id.iloc[va].to_numpy(dtype=str),c4=l)
    s=save(out,d.iloc[va],aggregate(l,"prob"),dict(**config,epoch=a.epochs,seconds=sum(h["seconds"] for h in hist),inference_seconds=dt,peak_vram_mib=max(h["hardware"]["peak_allocated_mib"] for h in hist),frozen_unchanged=True,checkpoint_sha256=sha(out/"final.pt")));print("FINAL",a.id,a.fold,a.seed,s["weighted_f1"],s["macro_f1"],flush=True)
def summary():
    d=dev().set_index("id");groups={};result=[]
    for f in (W3/"train").glob("*/metrics.json"):
        m=json.loads(f.read_text());
        if m["fold"]==-1:continue
        k=(m["experiment"],m["blocks"],m["pooling"],m["seed"]);groups.setdefault(k,[]).append((m,readprob(f.parent/"probabilities.csv")))
        result.append({n:m[n] for n in ("experiment","blocks","pooling","seed","fold","weighted_f1","macro_f1","nll","ece15","seconds","peak_vram_mib")})
    pd.DataFrame(result).to_csv(W3/"train_folds.csv",index=False)
    refpath=W3/"inference_oof/HP-W3-002/probabilities.csv"
    if not refpath.exists():return
    ref=readprob(refpath);full=[];frames={42:ref}
    for k,v in groups.items():
        if {m["fold"] for m,_ in v}!={1,2,3,4}:continue
        f=pd.concat([p for _,p in v]).sort_values("id");assert f.id.is_unique and set(f.id)==set(d.index)
        for col in ("label","fold","group"):assert np.array_equal(f[col],d.loc[f.id,col])
        out=W3/"train_oof"/f"{k[0]}_b{k[1]}_{k[2]}_seed{k[3]}";s=save(out,f,f[PC].to_numpy(),dict(experiment=k[0],blocks=k[1],pooling=k[2],seed=k[3],fold_mean=float(np.mean([m["weighted_f1"] for m,_ in v])),fold_sd=float(np.std([m["weighted_f1"] for m,_ in v],ddof=1)),seconds=sum(m["seconds"] for m,_ in v),peak_vram_mib=max(m["peak_vram_mib"] for m,_ in v),paired_vs_seed42=paired(f,ref,d)))
        full.append(s)
        if k[1]==1 and k[2]=="cls" and k[3] in (43,44):frames[k[3]]=f
    if set(frames)=={42,43,44}:
        ordered=[frames[k].set_index("id").loc[ref.id].reset_index() for k in (42,43,44)];p=np.mean([f[PC].to_numpy() for f in ordered],0)
        s=save(W3/"train_oof/three_seed_ensemble",ref,p,dict(seeds=[42,43,44],checkpoint_policy="fixed epoch 20",individual_f1=[score(f,f[PC].to_numpy())["weighted_f1"] for f in ordered],pairwise_error_disagreement={f"{i}-{j}":float(np.mean((ordered[i].prediction==ordered[i].label)!=(ordered[j].prediction==ordered[j].label))) for i,j in [(0,1),(0,2),(1,2)]}))
        q=ref.copy();q["prediction"]=p.argmax(1);s["paired_vs_seed42"]=paired(q,ref,d);s["seed_mean_weighted_f1"]=float(np.mean(s["individual_f1"]));s["seed_sd_weighted_f1"]=float(np.std(s["individual_f1"],ddof=1));s["pairwise_prediction_agreement"]={f"{i}-{j}":float(np.mean(ordered[i].prediction==ordered[j].prediction)) for i,j in [(0,1),(0,2),(1,2)]};atomic_json(W3/"train_oof/three_seed_ensemble/metrics.json",s)
    print("SUMMARY",len(result),"completed fits",len(full),"complete CV configurations",flush=True)
def predict_development(a):
    """Portable checkpoint replay on permitted development images, no test access."""
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True);cfg=ck["config"];assert ck["epoch"]==cfg["epochs"]
    m,_=backbone("base");net=AdaptedClassifier(m,cfg["pooling"],cfg["blocks"]).to(DEVICE);net.restore(ck["state"]);net.eval()
    d=dev();d=d[d.fold.eq(cfg["fold"])].reset_index(drop=True).iloc[:a.limit];ls=[]
    with torch.inference_mode():
        for i in range(0,len(d),a.batch):
            x=torch.stack([load_image(j,224) for j in d.id.iloc[i:i+a.batch]]).to(DEVICE)
            ls.append(np.stack([net.images(torch.rot90(x,v%4,(-2,-1)).flip(-1) if v>=4 else torch.rot90(x,v,(-2,-1))).cpu().numpy() for v in range(a.views)],1))
    p=aggregate(np.concatenate(ls),"prob");out=W3/"readiness"/"dev_replay";save(out,d,p,dict(checkpoint_sha256=sha(Path(a.checkpoint)),views=a.views,scope="development only"))
    # Test formatting using synthetic IDs, never read test images or write a real submission.
    pd.DataFrame({"id":[f"synthetic_{i:05d}" for i in range(len(p))],"label":p.argmax(1)}).to_csv(out/"submission_format_smoke.csv",index=False)
    print("DEVELOPMENT REPLAY PASS",len(d),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prepare","train","summary","replay"]);p.add_argument("--blocks",type=int,choices=[1,2,4,6],default=1);p.add_argument("--id",default="HP-W3-seed");p.add_argument("--pool",choices=["cls","radial","cls_radial"],default="cls");p.add_argument("--fold",type=int,choices=[-1,1,2,3,4],default=4);p.add_argument("--seed",type=int,default=42);p.add_argument("--epochs",type=int,default=20);p.add_argument("--batch",type=int,default=32);p.add_argument("--accum",type=int,default=1);p.add_argument("--direct",action="store_true");p.add_argument("--llrd",action="store_true");p.add_argument("--manifest");p.add_argument("--manifest-sha256");p.add_argument("--checkpoint");p.add_argument("--views",type=int,choices=[4,8],default=4);p.add_argument("--limit",type=int,default=16);a=p.parse_args();torch.set_num_threads(4)
    if a.stage=="prepare":raise ValueError("Use hp_wave4_pipeline cache qualification")
    elif a.stage=="train":
        assert a.fold in (1,2,3,4) and not a.manifest and not a.direct and a.epochs==20
        train(a)
    elif a.stage=="summary":raise ValueError("Use hp_wave4_pipeline summary")
    else:raise ValueError("Replay disabled in Wave 4 runner")
if __name__=="__main__":main()
