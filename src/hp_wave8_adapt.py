"""HP Wave 8 restricted adaptation: DINOv3 ViT-S+/16, final two blocks trainable (conditional arm).

HP6 recipe transferred unchanged except the backbone/trainable depth: CLS pooling with the
HP6 head (non-affine LayerNorm, dropout .1, linear), FP32, effective batch 32 (micro 32,
no accumulation needed), AdamW backbone 3e-5 / head 1e-3, wd .01, 2 warmup epochs + cosine,
clip 1.0, 20 epochs, random C4 training rotations, C4 probability-mean inference, seed 42
with per-epoch reseed seed+ep+1000. The first ten blocks are frozen and computed under
no_grad on the fly (no multi-GiB prefix cache); final LayerNorm frozen as in HP6.
"""
import os,sys
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import argparse,json,time,math,shutil
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
import torch.nn.functional as F
from hp_foundation import ROOT,sha,load_image
from hp_wave5_audit import STRICT,load_strict
from hp_wave2 import DEVICE,seed_all,reset,sync,hardware,atomic_json
from hp_wave2_train import EpochMonitor,torch_atomic,frozen_digest
from hp_wave3 import PC,COLS,score
from hp_wave5_train import enrich
from hp_wave8_features import R8,load,read,cond_images
NAME="dinov3_vitsp16";TRAIN_BLOCKS=2;B=32;EPOCHS=20
class Adapted(nn.Module):
    def __init__(s,m):
        super().__init__();s.m=m;m.requires_grad_(False)
        for b in m.blocks[-TRAIN_BLOCKS:]:b.requires_grad_(True)
        d=m.embed_dim;s.head=nn.Sequential(nn.LayerNorm(d,elementwise_affine=False),nn.Dropout(.1),nn.Linear(d,10))
    def train(s,mode=True):
        super().train(mode);s.m.eval()
        for b in s.m.blocks[-TRAIN_BLOCKS:]:b.train(mode)
        return s
    def forward(s,x):
        m=s.m
        with torch.no_grad():
            z=m.patch_embed(x);z,rope=m._pos_embed(z);z=m.norm_pre(z)
            for b in m.blocks[:-TRAIN_BLOCKS]:z=b(z,rope=rope)
        for b in m.blocks[-TRAIN_BLOCKS:]:z=b(z,rope=rope)
        return s.head(m.norm(z)[:,0])
    def train_state(s):return {k:p.detach().cpu().clone() for k,p in s.named_parameters() if p.requires_grad}
    def restore(s,st):
        with torch.no_grad():
            for k,p in s.named_parameters():
                if p.requires_grad:p.copy_(st[k].to(p.device))
def build(seed=42):
    seed_all(seed);m,meta=load(NAME);net=Adapted(m).to(DEVICE);return net,meta
def optim(net,n):
    head=list(net.head.parameters());base=[p for p in net.m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([{"params":base,"lr":3e-5},{"params":head,"lr":1e-3}],weight_decay=.01);u=math.ceil(n/B);warm=2*u;total=EPOCHS*u
    return opt,torch.optim.lr_scheduler.LambdaLR(opt,lambda s:(s+1)/warm if s<warm else .5*(1+math.cos(math.pi*min(1,(s-warm)/max(1,total-warm))))),u
def batch(d,ii,views,res=256):
    x=torch.stack([load_image(d.id.iloc[i],res) for i in ii]);return torch.stack([torch.rot90(a,int(v),(-2,-1)) for a,v in zip(x,views)]).to(DEVICE)
def step(net,d,ii,views,opt,sch):
    y=torch.from_numpy(d.label.to_numpy()[ii]).long().to(DEVICE);opt.zero_grad(set_to_none=True);loss=F.cross_entropy(net(batch(d,ii,views)),y);assert torch.isfinite(loss)
    loss.backward();nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1.,error_if_nonfinite=True);opt.step();sch.step();return float(loss)
def qualify():
    d=load_strict();out=R8/"adapt"/"qualification";out.mkdir(parents=True,exist_ok=True);tr=np.flatnonzero(d.fold.ne(4))
    net,meta=build();opt,sch,u=optim(net,len(tr));fd=frozen_digest(net);init=net.train_state();rng=np.random.default_rng(1942)
    net.train();reset();sync();mon=EpochMonitor(True);mon.start();t=time.perf_counter();ls=[]
    for k in range(8):ii=rng.choice(tr,B,replace=False);ls.append(step(net,d,ii,rng.integers(0,4,B),opt,sch))
    sync();secs=time.perf_counter()-t;h=hardware();h.update(mon.finish());assert frozen_digest(net)==fd and all((v!=init[k]).any() for k,v in net.train_state().items())
    tot=torch.cuda.get_device_properties(0).total_memory/2**20;safe=h["peak_reserved_mib"]<tot-256 and h.get("temperature_max_c",0)<88
    r=dict(qualified=bool(safe),trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),losses=ls,seconds=secs,images_per_second=8*B/secs,estimated_fold_training_seconds=secs/8*u*EPOCHS,hardware=h,meta=meta,frozen_unchanged=True)
    atomic_json(out/"qualification.json",r);print("QUALIFIED",json.dumps({k:r[k] for k in ("qualified","trainable_parameters","images_per_second","estimated_fold_training_seconds")}),flush=True)
@torch.inference_mode()
def evaluate(net,d,va,cond=None):
    net.eval();ps=[]
    for j in range(0,len(va),16):
        ii=va[j:j+16];x=torch.stack([load_image(d.id.iloc[i],256) for i in ii]) if cond is None else cond_images(d,d.id.iloc[ii],256,cond);x=x.to(DEVICE)
        ps.append(torch.stack([net(torch.rot90(x,v,(-2,-1))).softmax(-1) for v in range(4)]).mean(0).cpu().numpy())
    return np.concatenate(ps)
def fit(fold,seed=42):
    d=load_strict();q=read(R8/"adapt/qualification/qualification.json");assert q["qualified"]
    out=R8/"adapt"/f"{NAME}_last{TRAIN_BLOCKS}"/f"fold{fold}";out.mkdir(parents=True,exist_ok=True)
    if (out/"metrics.json").exists():return
    tr=np.flatnonzero(d.fold.ne(fold));va=np.flatnonzero(d.fold.eq(fold));assert set(d.group.iloc[tr]).isdisjoint(d.group.iloc[va])
    net,meta=build(seed);opt,sch,u=optim(net,len(tr));fd=frozen_digest(net);hist=[];first=0;last=out/"last.pt"
    if last.exists():
        ck=torch.load(last,map_location="cpu",weights_only=True);net.restore(ck["state"]);opt.load_state_dict(ck["optimizer"]);sch.load_state_dict(ck["scheduler"]);hist=ck["history"];first=ck["epoch"]
    for ep in range(first,EPOCHS):
        h=hardware()
        while h.get("temperature_c",0)>84:time.sleep(10);h=hardware()
        assert shutil.disk_usage(R8).free>6*2**30
        seed_all(seed+ep+1000);rng=np.random.default_rng(seed+ep+1000);ii=rng.permutation(tr);views=rng.integers(0,4,len(ii))
        net.train();reset();sync();mon=EpochMonitor(True);mon.start();t=time.perf_counter();ls=0.
        for j in range(0,len(ii),B):ls+=step(net,d,ii[j:j+B],views[j:j+B],opt,sch)*len(ii[j:j+B])
        sync();secs=time.perf_counter()-t;h=hardware();h.update(mon.finish());hist.append(dict(epoch=ep+1,train_loss=ls/len(ii),seconds=secs,hardware=h))
        torch_atomic(dict(state=net.train_state(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),epoch=ep+1,history=hist),last);print("TRAIN",fold,hist[-1]["epoch"],round(hist[-1]["train_loss"],4),round(secs,1),h.get("temperature_max_c"),flush=True)
        assert h.get("temperature_max_c",0)<92,"thermal safety stop; last epoch saved"
    assert frozen_digest(net)==fd;torch_atomic(dict(state=net.train_state(),epoch=EPOCHS),out/"final.pt")
    t=time.perf_counter();p=evaluate(net,d,va);isecs=time.perf_counter()-t
    for c in ("mixture_A","blur_1.5"):
        q2=d.iloc[va][COLS].reset_index(drop=True).copy();q2[PC]=evaluate(net,d,va,c);q2.to_csv(out/f"cond_{c}.csv",index=False)
    f=d.iloc[va][COLS].reset_index(drop=True).copy();f[PC]=p;f.to_csv(out/"probabilities.csv",index=False)
    m=enrich(score(d.iloc[va],p));m.update(backbone=NAME,trainable_blocks=TRAIN_BLOCKS,fold=fold,seed=seed,train_seconds=sum(x["seconds"] for x in hist),temperature_max_c=max(x["hardware"].get("temperature_max_c",0) for x in hist),
        inference_seconds=isecs,trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),checkpoint_sha256=sha(out/"final.pt"),probabilities_sha256=sha(out/"probabilities.csv"),pretrained=meta,strict_sha256=sha(STRICT),
        recipe="HP6 recipe, final 2 of 12 DINOv3 ViT-S+ blocks, 256px native, CLS")
    atomic_json(out/"metrics.json",m);last.unlink();print("FIT COMPLETE",fold,m["weighted_f1"],m["macro_f1"],flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=["qualify","fit"]);ap.add_argument("--fold",type=int,default=4);a=ap.parse_args();torch.set_num_threads(4);assert DEVICE.type=="cuda"
    qualify() if a.stage=="qualify" else fit(a.fold)
