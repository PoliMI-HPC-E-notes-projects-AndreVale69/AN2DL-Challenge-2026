"""Seed variant of hp_wave5_train.py (2026-12-03): identical HP6 recipe/code; only the init/order/view seed (42 -> --seed) and output dir (train_s{seed}) change. HP6 seed-bag experiment."""
"""Strict-only Wave 5 adaptation pilots. Fixed epoch20; no final or test CLI.

HP4 is the exact Wave 4 optimizer/architecture control. Six-block uses 16x2.
Hybrid adds rank8 Q,V LoRA to blocks 7–8 before the ordinary trainable final
four; full Q,V LoRA freezes original transformer weights and adapts all 12.
All training uses FP32; no changes to the validated environment.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import argparse,math,time,json,sys,gc
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from hp_wave5_audit import W5,ROOT,STRICT,load_strict,cache_info
from hp_foundation import sha,git,load_image
from hp_wave2 import DEVICE,backbone,prefix,representation,seed_all,reset,sync,hardware,atomic_json
from hp_wave2_train import tensor_batch,torch_atomic,frozen_digest,EpochMonitor
from hp_wave4_train import AdaptedClassifier,ids_hash
from hp_wave3 import aggregate,save,score,PC
from hp_runtime_safety import ThermalGovernor  # seed variant: unchanged 90 C hard limit
GOV=None
from hp_wave2_summary import paired

# The budget, rank, learning rates and memory thresholds are fixed before any candidate result.
SPECS={
 "hp4_control":dict(blocks=4,pooling="cls",micro=32,mode="conventional",checkpointing=False),
 "six_block":dict(blocks=6,pooling="cls",micro=16,mode="conventional",checkpointing=False),
 "hybrid_qv_r8":dict(blocks=6,pooling="cls",micro=16,mode="hybrid",checkpointing=False),
 "full_qv_r8":dict(blocks=12,pooling="cls",micro=8,mode="full_lora",checkpointing=True),
 "hp4_cls_radial":dict(blocks=4,pooling="cls_radial",micro=32,mode="conventional",checkpointing=False)}
RANK=8;ALPHA=16;ADAPTER_LR=3e-4;B=32;EPOCHS=20
class QVLoRA(nn.Module):
    """Keep the original fused QKV linear layer frozen; rank-8 deltas on Q,V only.
    B=0 makes the initial wrapped network identical to the pretrained one.
    No delta is added to K. Scale alpha/rank=2.
    """
    def __init__(self,base):
        super().__init__();self.base=base;self.base.requires_grad_(False);d=base.in_features
        assert base.out_features==3*d
        self.aq=nn.Parameter(torch.empty(RANK,d));self.av=nn.Parameter(torch.empty(RANK,d))
        self.bq=nn.Parameter(torch.zeros(d,RANK));self.bv=nn.Parameter(torch.zeros(d,RANK))
        nn.init.kaiming_uniform_(self.aq,a=math.sqrt(5));nn.init.kaiming_uniform_(self.av,a=math.sqrt(5))
    def forward(self,x):
        q,k,v=self.base(x).chunk(3,-1);scale=ALPHA/RANK
        q=q+F.linear(F.linear(x,self.aq),self.bq)*scale
        v=v+F.linear(F.linear(x,self.av),self.bv)*scale
        return torch.cat([q,k,v],-1)
    def merged(self):
        # A new linear module; do not mutate the trained/original weights.
        m=nn.Linear(self.base.in_features,self.base.out_features,bias=self.base.bias is not None,device=self.base.weight.device,dtype=self.base.weight.dtype)
        with torch.no_grad():
            m.weight.copy_(self.base.weight);q,k,v=m.weight.chunk(3,0)
            q.add_(self.bq@self.aq,alpha=ALPHA/RANK);v.add_(self.bv@self.av,alpha=ALPHA/RANK)
            if m.bias is not None:m.bias.copy_(self.base.bias)
        return m
class LoRAClassifier(AdaptedClassifier):
    def __init__(self,m,spec):
        super().__init__(m,spec["pooling"],spec["blocks"]);self.spec=spec
        m.requires_grad_(False)
        if spec["mode"]=="hybrid":
            for block in m.blocks[-4:]:block.requires_grad_(True)
            indices=[6,7]
        else:indices=list(range(12))
        for i in indices:m.blocks[i].attn.qkv=QVLoRA(m.blocks[i].attn.qkv)
        self.adapter_indices=indices
    def forward(self,z):
        for b in self.model.blocks[-self.blocks:]:
            if self.training and self.spec["checkpointing"]:z=checkpoint(b,z,use_reentrant=False)
            else:z=b(z)
        return self.head(representation(self.model.norm(z),self.pool,self.kind))
def new(spec):
    m,meta=backbone("base")
    if spec["mode"]=="conventional":net=AdaptedClassifier(m,spec["pooling"],spec["blocks"])
    else:net=LoRAClassifier(m,spec)
    net=net.to(DEVICE);assert all(not p.requires_grad for p in net.model.norm.parameters())
    if spec["mode"]=="conventional":assert [any(p.requires_grad for p in b.parameters()) for b in net.model.blocks]==[False]*(12-spec["blocks"])+[True]*spec["blocks"]
    if spec["mode"]=="hybrid":assert sum(p.numel() for p in net.parameters() if p.requires_grad)==28365322+2*4*RANK*768
    if spec["mode"]=="full_lora":assert sum(p.numel() for p in net.parameters() if p.requires_grad)==7690+12*4*RANK*768
    return net,meta
def optimizer(net,n,spec):
    adapter=[];base=[];head=list(net.head.parameters())
    for name,p in net.model.named_parameters():
        if not p.requires_grad:continue
        (adapter if name.split(".")[-1] in {"aq","av","bq","bv"} else base).append(p)
    groups=[]
    if base:groups.append({"params":base,"lr":3e-5})
    if adapter:groups.append({"params":adapter,"lr":ADAPTER_LR})
    groups.append({"params":head,"lr":.001})
    assert {id(p) for g in groups for p in g["params"]}=={id(p) for p in net.parameters() if p.requires_grad}
    opt=torch.optim.AdamW(groups,weight_decay=.01);updates=math.ceil(n/B);warm=2*updates;total=EPOCHS*updates
    def scale(step):return (step+1)/warm if step<warm else .5*(1+math.cos(math.pi*min(1,(step-warm)/max(1,total-warm))))
    return opt,torch.optim.lr_scheduler.LambdaLR(opt,scale),updates
class Input:
    """Only strict IDs are ever indexed. Full-depth adapters have no reusable block cache."""
    def __init__(self,d,spec):
        self.d=d;self.spec=spec;self.cache=None;self.meta=None
        if spec["blocks"] in (4,6):
            path,self.meta,ids,self.cache=cache_info(spec["blocks"]);self.ix=pd.Index(ids.id).get_indexer(d.id);assert (self.ix>=0).all()
    def __call__(self,net,ii,views,reflection=False):
        if self.cache is not None and not reflection:return tensor_batch(self.cache,self.ix[ii],views,DEVICE)
        x=torch.stack([torch.rot90(load_image(self.d.id.iloc[i],224),int(v),(-2,-1)) for i,v in zip(ii,views)]).to(DEVICE)
        if reflection:x=x.flip(-1)
        return prefix(net.model,x,self.spec["blocks"])
def gradients(net):
    return {n:p.grad.detach().cpu().clone() for n,p in net.named_parameters() if p.requires_grad}
def check_gradients(net):
    assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
def updates(net,inp,d,indices,views,opt,sched,micro,*,label_smoothing=0.):
    labels=d.label.to_numpy();loss_sum=0.;exposures=0
    for start in range(0,len(indices),B):
        batch=indices[start:start+B];opt.zero_grad(set_to_none=True)
        for j in range(0,len(batch),micro):
            ii=batch[j:j+micro];z=inp(net,ii,views[start+j:start+j+len(ii)])
            yy=torch.from_numpy(labels[ii]).long().to(DEVICE);loss=F.cross_entropy(net(z),yy,reduction="sum",label_smoothing=label_smoothing)
            assert torch.isfinite(loss);(loss/len(batch)).backward();loss_sum+=float(loss.detach());exposures+=len(ii)
            if GOV is not None:GOV.step()
        check_gradients(net);nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
        opt.step();sched.step()
    opt.zero_grad(set_to_none=True);return loss_sum,exposures
def qualify(name):
    d=load_strict();s=SPECS[name];out=W5/"qualification"/name;out.mkdir(parents=True,exist_ok=False)
    seed_all(42);net,meta=new(s);inp=Input(d,s);train=np.flatnonzero(d.fold.ne(4));n=len(train);rng=np.random.default_rng(1942)
    # Test exact effective batch gradient accumulation with dropout disabled. For six-block
    # and LoRA, compare two feasible partitions of 32 rather than attempting known OOM 32.
    net.eval();ii=rng.choice(train,32,replace=False);v=rng.integers(0,4,32);micro=s["micro"];gg=[]
    for b in (micro,max(1,micro//2)):
        net.zero_grad(set_to_none=True)
        for j in range(0,32,b):
            k=ii[j:j+b];z=inp(net,k,v[j:j+b]);yy=torch.from_numpy(d.label.to_numpy()[k]).long().to(DEVICE)
            (F.cross_entropy(net(z),yy,reduction="sum")/32).backward()
        check_gradients(net);gg.append(gradients(net))
    sq=sum(float((gg[0][k]-gg[1][k]).double().square().sum()) for k in gg[0]);den=sum(float(gg[0][k].double().square().sum()) for k in gg[0])
    rel=math.sqrt(sq/max(den,1e-30));assert rel<2e-4,rel
    del gg;net.zero_grad(set_to_none=True)
    # Realistic repeated training updates on original strict training rows.
    opt,sched,steps=optimizer(net,n,s);initial=net.train_state();frozen=frozen_digest(net);net.train();reset();sync();t=time.perf_counter();losses=[]
    for step in range(4):
        ii=rng.choice(train,32,replace=False);v=rng.integers(0,4,32);ls,_=updates(net,inp,d,ii,v,opt,sched,micro);sync();losses.append(ls/32)
    seconds=time.perf_counter()-t;h=hardware();assert frozen_digest(net)==frozen
    changed={k:bool((p!=initial[k]).any()) for k,p in net.train_state().items()};assert all(changed.values()),[k for k,v in changed.items() if not v]
    # Store an exact optimizer/weight restoration check. LoRA merged inference uses only dev training rows.
    state=net.train_state();cp=out/"qualification.pt";torch_atomic(dict(state=state,optimizer=opt.state_dict(),scheduler=sched.state_dict()),cp)
    r=torch.load(cp,map_location="cpu",weights_only=True);net.restore(initial);net.restore(r["state"]);opt.load_state_dict(r["optimizer"]);sched.load_state_dict(r["scheduler"]);assert all(torch.equal(p,state[k]) for k,p in net.train_state().items())
    merge=None
    if s["mode"]!="conventional":
        net.eval();ii=train[:4]
        with torch.inference_mode():
            z=inp(net,ii,np.zeros(len(ii),int));original=net(z);old=[]
            for i in net.adapter_indices:
                b=net.model.blocks[i];old.append((b,b.attn.qkv));b.attn.qkv=b.attn.qkv.merged()
            merged=net(z);merge=float((original-merged).abs().max())
            for b,q in old:b.attn.qkv=q
        assert torch.allclose(original,merged,atol=3e-5,rtol=3e-5),merge
    # Full realistic peak must leave room below 4 GiB; host-reported used includes display.
    total=torch.cuda.get_device_properties(0).total_memory/2**20 if DEVICE.type=="cuda" else None
    safe=DEVICE.type=="cuda" and h["peak_reserved_mib"]<total-256 and h.get("device_used_mib",0)<total-128
    result=dict(experiment=name,spec=s,trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),effective_batch=32,accum=32//micro,gradient_equivalence_microbatches=[micro,max(1,micro//2)],gradient_relative_l2=rel,gradient_equivalence_scope="dropout disabled, same 32 examples; stochastic dropout/rounding differ during actual training",optimizer_updates=4,training_losses=losses,seconds=seconds,images_per_second=128/seconds,estimated_fold_training_seconds=seconds/4*steps*20,hardware=h,physical_gpu_mib=total,safe=bool(safe),frozen_unchanged=True,all_trainable_tensors_changed=True,restore_exact=True,merge_max_abs_logit_error=merge,checkpoint_sha256=sha(cp),strict_manifest_sha256=sha(STRICT),pretrained=meta)
    atomic_json(out/"qualification.json",result);print("QUALIFIED",json.dumps(result),flush=True)
def enrich(m):
    c=np.array(m["confusion"]);m["confusion_normalized"]=np.divide(c,c.sum(1,keepdims=True),out=np.zeros_like(c,dtype=float),where=c.sum(1,keepdims=True)!=0).tolist()
    m["targeted_confusions"]={"0_7":int(c[0,7]+c[7,0]),"6_7":int(c[6,7]+c[7,6])};return m
def fit(name,fold):
    d=load_strict();s=SPECS[name];q=json.loads((W5/"qualification"/name/"qualification.json").read_text());assert q["safe"]
    tr=np.flatnonzero(d.fold.ne(fold));va=np.flatnonzero(d.fold.eq(fold));assert set(d.group.iloc[tr]).isdisjoint(d.group.iloc[va])
    out=W5/f"train_s{SEED}"/name/f"fold{fold}";out.mkdir(parents=True,exist_ok=False)
    seed_all(SEED);net,meta=new(s);inp=Input(d,s);opt,sched,nupdates=optimizer(net,len(tr),s);frozen=frozen_digest(net);initial=net.train_state();hist=[]
    cfg=dict(experiment=name,fold=fold,seed=SEED,spec=s,epochs=20,precision="float32",effective_batch=32,accum=32//s["micro"],optimizer="AdamW",backbone_lr=3e-5,head_lr=.001,adapter_lr=ADAPTER_LR if s["mode"]!="conventional" else None,lora_rank=RANK if s["mode"]!="conventional" else None,lora_alpha=ALPHA if s["mode"]!="conventional" else None,adapter_indices=getattr(net,"adapter_indices",[]),weight_decay=.01,dropout=.1,warmup_epochs=2,schedule="Wave4 warmup+cosine",clip_grad_norm=1.,training_views="random C4",inference="C4 probability mean",train_count=len(tr),evaluation_count=len(va),train_ids_sha256=ids_hash(d.iloc[tr]),eval_ids_sha256=ids_hash(d.iloc[va]),strict_manifest_sha256=sha(STRICT),pretrained=meta,prefix_sha256=inp.meta["prefix_sha256"] if inp.meta else None,prefix_boundary=12-s["blocks"],trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),source_sha256=sha(Path(__file__)),qualification_sha256=sha(W5/"qualification"/name/"qualification.json"),no_validation_selection=True)
    d.iloc[tr].to_csv(out/"training_membership.csv",index=False);d.iloc[va].to_csv(out/"evaluation_membership.csv",index=False);atomic_json(out/"config.json",cfg)
    # Match reference seed, permutation, views, optimizer exposures and fixed final epoch.
    for ep in range(20):
        GOV.cool();seed_all(SEED+ep+1000);rng=np.random.default_rng(SEED+ep+1000);ii=rng.permutation(tr);views=rng.integers(0,4,len(ii));net.train();reset();sync();mon=EpochMonitor(DEVICE.type=="cuda");mon.start();start=time.perf_counter()
        ls,ex=updates(net,inp,d,ii,views,opt,sched,s["micro"]);sync();secs=time.perf_counter()-start;h=hardware();h.update(mon.finish());assert ex==len(tr)
        row=dict(epoch=ep+1,train_loss=ls/ex,seconds=secs,exposures=ex,optimizer_updates=nupdates,images_per_second=ex/secs,hardware=h,lrs=[g["lr"] for g in opt.param_groups]);hist.append(row)
        torch_atomic(dict(state=net.train_state(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),epoch=ep+1,history=hist,config=cfg),out/"last.pt");atomic_json(out/"history.json",hist);print("TRAIN",name,fold,row,flush=True)
    assert frozen_digest(net)==frozen and all((p!=initial[k]).any() for k,p in net.train_state().items())
    torch_atomic(dict(state=net.train_state(),epoch=20,config=cfg),out/"final.pt");r=torch.load(out/"final.pt",map_location="cpu",weights_only=True);net.restore(r["state"]);assert all(torch.equal(p,r["state"][k]) for k,p in net.train_state().items())
    net.eval();reset();sync();start=time.perf_counter();ll=[];refl=[]
    # C4 inference uses exactly the original frozen-prefix views or full-depth raw rendering.
    # Additional one-view reflection diagnostic on fold4 only; no selection on it.
    with torch.inference_mode():
        for j in range(0,len(va),16):
            ii=va[j:j+16];ll.append(np.stack([net(inp(net,ii,np.full(len(ii),v))).cpu().numpy() for v in range(4)],1))
        sync();inf_time=time.perf_counter()-start
        if fold==4:
            for j in range(0,len(va),16):
                ii=va[j:j+16];refl.append(net(inp(net,ii,np.zeros(len(ii),int),reflection=True)).cpu().numpy())
    l=np.concatenate(ll);p=aggregate(l,"prob");np.savez_compressed(out/"view_logits.npz",ids=d.id.iloc[va].to_numpy(dtype=str),logits=l,rotation_degrees=np.array([0,90,180,270]),class_order=np.arange(10))
    single=score(d.iloc[va],aggregate(l,"single"));extra=dict(experiment=name,fold=fold,seed=SEED,trainable_parameters=cfg["trainable_parameters"],seconds=sum(x["seconds"] for x in hist),peak_allocated_mib=max(x["hardware"].get("peak_allocated_mib",0) for x in hist),peak_reserved_mib=max(x["hardware"].get("peak_reserved_mib",0) for x in hist),training_exposures=sum(x["exposures"] for x in hist),optimizer_updates=sum(x["optimizer_updates"] for x in hist),final_loss=hist[-1]["train_loss"],checkpoint_sha256=sha(out/"final.pt"),strict_manifest_sha256=sha(STRICT),inference_seconds=inf_time,inference_images_per_second=len(va)/inf_time,single_view_weighted_f1=single["weighted_f1"],view_argmax_agreement=float((l.argmax(-1)==p.argmax(-1)[:,None]).mean()),frozen_unchanged=True,restore_exact=True)
    if refl:
        rp=torch.from_numpy(np.concatenate(refl)).softmax(-1).numpy();extra["reflection_stress"]=dict(weighted_f1=score(d.iloc[va],rp)["weighted_f1"],agreement_vs_identity=float((rp.argmax(1)==l[:,0].argmax(1)).mean()),scope="single horizontal reflection vs identity, no fitting");np.save(out/"reflection_probabilities.npy",rp)
    m=enrich(save(out,d.iloc[va],p,extra));atomic_json(out/"metrics.json",m);print("FINAL",name,fold,m["weighted_f1"],m["macro_f1"],flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=["qualify","fit"]);ap.add_argument("name",choices=SPECS);ap.add_argument("--fold",type=int,choices=[1,2,3,4],default=4);ap.add_argument("--seed",type=int,required=True);a=ap.parse_args();global SEED,GOV;SEED=a.seed;assert SEED!=42;(W5/f"train_s{SEED}").mkdir(parents=True,exist_ok=True);GOV=ThermalGovernor(heartbeat=W5/f"train_s{SEED}"/"heartbeat.json");torch.set_num_threads(4);assert DEVICE.type=="cuda","GPU unavailable in authorized host environment"
    if a.stage=="qualify":qualify(a.name)
    else:fit(a.name,a.fold)
if __name__=="__main__":main()
