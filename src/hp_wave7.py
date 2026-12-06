"""HP Wave 7 — development-only seed diversity and label-smoothing curriculum fits.

Strict folds 1-4 only; fold 0 and test images are never loaded. Every arm uses the
validated Wave5 HP6 ``six_block`` recipe (DINOv2 ViT-B/14, last six blocks trainable,
CLS, FP32, micro16 x accum2, AdamW 3e-5/1e-3, wd .01, dropout .1, 2 warmup epochs +
cosine, clip 1.0, 20 epochs, random C4 training views, C4 probability-mean inference)
through the *same* functions in ``hp_wave5_train`` (new/optimizer/updates/Input).
Only the seed and the label-smoothing epsilon per epoch differ between arms.

Seed convention (identical to Wave5 for seed 42): seed_all(seed) before model
construction; each 0-based epoch ``ep`` reseeds torch/numpy/python with
``seed+ep+1000`` and draws the row permutation and C4 views from
``np.random.default_rng(seed+ep+1000)``. Reseeding at each epoch boundary makes
resume from an epoch checkpoint exact.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import argparse,json,time,shutil,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
from hp_foundation import ROOT,sha,git
from hp_wave5_audit import W5,STRICT,load_strict,cache_info
from hp_wave2 import DEVICE,prefix,seed_all,reset,sync,hardware,atomic_json
from hp_wave2_train import frozen_digest,EpochMonitor,torch_atomic,tensor_batch
from hp_wave5_train import new,optimizer,updates,enrich,SPECS,Input
from hp_wave4_train import ids_hash
from hp_wave3 import PC,COLS,aggregate,score

R=ROOT/"outputs/runs/hp/wave7_seed_diversity_20261127"
W6=ROOT/"outputs/runs/hp/wave6_robust_foundation_20261127"
ASTRA_TRAJ=ROOT/"outputs/runs/hp/hp6_trajectory_diagnostic"
ASTRA_SMOOTH=ROOT/"outputs/runs/hp/hp6_trajectory_diagnostic_smooth0.1"
EVAL_EPOCHS=(4,8,12,16,20)
# Frozen before any Wave7 outcome. full_states: epochs whose complete optimizer/
# scheduler/model state is retained for exact continuation (disk budget).
ARMS={
 "hp6_s43":dict(seed=43,smoothing="none",full_states=[16],stage="A"),
 "hp6_ls4_s42":dict(seed=42,smoothing="switch4",full_states=[4],stage="D"),
 "hp6_lsdecay_s42":dict(seed=42,smoothing="decay5_8",full_states=[],stage="E"),
 "hp6_ls4_s43":dict(seed=43,smoothing="switch4",full_states=[],stage="F-seed"),
}
def epsilon(kind,epoch):
    """Label-smoothing epsilon for 1-based epoch. Constant within an epoch."""
    if kind=="none":return 0.
    if kind=="switch4":return .1 if epoch<=4 else 0.
    if kind=="decay5_8":
        if epoch<=4:return .1
        if epoch<=8:return round(.1*(9-epoch)/5,10)   # .08,.06,.04,.02
        return 0.
    raise ValueError(kind)
def read(p):return json.loads(Path(p).read_text())
def resources():
    assert shutil.disk_usage(R).free>6*2**30,"disk reserve 6GiB"
    h=hardware();assert h.get("temperature_c",0)<92,"thermal stop";return h
def cool(limit=84):
    # Never alters device limits: only waits at an epoch/condition boundary.
    for _ in range(60):
        h=hardware()
        if h.get("temperature_c",0)<=limit:return
        time.sleep(10)
    raise RuntimeError("GPU failed to cool to 84C")
def config(arm,fold,d,tr,va,inp,net,meta,frozen):
    a=ARMS[arm];s=SPECS["six_block"]
    return dict(experiment=arm,base_recipe="wave5 six_block (HP6)",fold=fold,seed=a["seed"],spec=s,epochs=20,precision="float32",effective_batch=32,accum=32//s["micro"],
        optimizer="AdamW",backbone_lr=3e-5,head_lr=.001,weight_decay=.01,dropout=.1,warmup_epochs=2,schedule="Wave4/5 per-update linear warmup (2 epochs) + cosine to 0 at epoch 20",
        clip_grad_norm=1.,training_views="random C4 from default_rng(seed+ep+1000)",inference="C4 probability mean",
        label_smoothing=a["smoothing"],label_smoothing_by_epoch=[epsilon(a["smoothing"],e) for e in range(1,21)],
        eval_epochs=list(EVAL_EPOCHS),full_state_epochs=a["full_states"],
        train_count=len(tr),evaluation_count=len(va),train_ids_sha256=ids_hash(d.iloc[tr]),eval_ids_sha256=ids_hash(d.iloc[va]),strict_manifest_sha256=sha(STRICT),
        pretrained=meta,prefix_sha256=inp.meta["prefix_sha256"],prefix_boundary=6,trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),frozen_sha256=frozen,
        source_sha256=sha(Path(__file__)),wave5_train_sha256=sha(ROOT/"src/hp_wave5_train.py"),protocol_sha256=sha(R/"protocol.json"),no_validation_selection=True)
@torch.inference_mode()
def evaluate(net,inp,d,va):
    net.eval();reset();sync();t=time.perf_counter();ll=[]
    for j in range(0,len(va),16):
        ii=va[j:j+16];ll.append(np.stack([net(inp(net,ii,np.full(len(ii),v))).cpu().numpy() for v in range(4)],1))
    sync();return np.concatenate(ll),time.perf_counter()-t
def record(out,d,va,e,l,secs,net_meta):
    p=aggregate(l,"prob");assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5)
    np.savez_compressed(out/f"view_logits_epoch{e}.npz",ids=d.id.iloc[va].to_numpy(dtype=str),logits=l,rotation_degrees=np.array([0,90,180,270]),class_order=np.arange(10))
    f=d.iloc[va][COLS].reset_index(drop=True).copy();f[PC]=p;f.to_csv(out/f"probabilities_epoch{e}.csv",index=False)
    m=enrich(score(d.iloc[va],p));y=d.label.to_numpy()[va];c=p.max(1);ok=p.argmax(1)==y
    m.update(epoch=e,inference_seconds=secs,inference_images_per_second=len(va)/secs,single_view_weighted_f1=score(d.iloc[va],aggregate(l,"single"))["weighted_f1"],
        view_argmax_agreement=float((l.argmax(-1)==p.argmax(1)[:,None]).mean()),mean_confidence_correct=float(c[ok].mean()),mean_confidence_incorrect=float(c[~ok].mean()),
        errors=int((~ok).sum()),errors_conf_gt_0_9=int(((~ok)&(c>.9)).sum()),checkpoint_sha256=sha(out/f"epoch{e}.pt"),probabilities_sha256=sha(out/f"probabilities_epoch{e}.csv"),**net_meta)
    atomic_json(out/f"metrics_epoch{e}.json",m);print("EVAL",out.parent.name,out.name,e,m["weighted_f1"],m["macro_f1"],m["nll"],flush=True);return m
def fit(arm,fold):
    a=ARMS[arm];s=SPECS["six_block"];seed=a["seed"];d=load_strict()
    tr=np.flatnonzero(d.fold.ne(fold));va=np.flatnonzero(d.fold.eq(fold));assert set(d.group.iloc[tr]).isdisjoint(d.group.iloc[va]) and 0 not in set(d.fold)
    out=R/"train"/arm/f"fold{fold}";out.mkdir(parents=True,exist_ok=True);assert not (out/"metrics.json").exists(),"already complete"
    # Training membership must equal the Wave5 HP6 fold membership exactly.
    ref=read(W5/"train/six_block"/f"fold{fold}"/"config.json")
    seed_all(seed);net,meta=new(s);inp=Input(d,s);opt,sched,nupd=optimizer(net,len(tr),s);frozen=frozen_digest(net);initial=net.train_state()
    c=config(arm,fold,d,tr,va,inp,net,meta,frozen)
    for k in ("train_ids_sha256","eval_ids_sha256","strict_manifest_sha256","prefix_sha256","trainable_parameters","effective_batch","accum","backbone_lr","head_lr","weight_decay","dropout","warmup_epochs","clip_grad_norm","epochs","precision","optimizer"):
        assert c[k]==ref[k],(k,c[k],ref[k])
    assert c["pretrained"]==ref["pretrained"] and c["spec"]==ref["spec"]
    for n,frame in [("training_membership.csv",d.iloc[tr]),("evaluation_membership.csv",d.iloc[va])]:
        p=out/n
        if p.exists():assert pd.read_csv(p).equals(frame.reset_index(drop=True))
        else:frame.to_csv(p,index=False)
        assert sha(p)==sha(W5/"train/six_block"/f"fold{fold}"/n),n
    if (out/"config.json").exists():assert read(out/"config.json")==c,"config drift on resume"
    else:atomic_json(out/"config.json",c)
    hist=[];first=0;last=out/"last.pt"
    if last.exists():
        ck=torch.load(last,map_location="cpu",weights_only=True);assert ck["config"]==c;net.restore(ck["state"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"]);hist=ck["history"];first=ck["epoch"];assert first==len(hist);del ck
        # Evaluate any checkpoint whose evaluation was interrupted, then restore training state.
        miss=[e for e in EVAL_EPOCHS if e<=first and not (out/f"metrics_epoch{e}.json").exists()]
        if miss:
            cur={k:v.clone() for k,v in net.train_state().items()}
            for e in miss:
                ck=torch.load(out/f"epoch{e}.pt",map_location="cpu",weights_only=True);assert ck["epoch"]==e;net.restore(ck["state"]);l,secs=evaluate(net,inp,d,va);record(out,d,va,e,l,secs,{})
            net.restore(cur)
        print("RESUME",arm,fold,"from epoch",first,flush=True)
    for ep in range(first,20):
        e=ep+1;cool();resources();eps=epsilon(a["smoothing"],e)
        seed_all(seed+ep+1000);rng=np.random.default_rng(seed+ep+1000);ii=rng.permutation(tr);views=rng.integers(0,4,len(ii))
        net.train();reset();sync();mon=EpochMonitor(DEVICE.type=="cuda");mon.start();t=time.perf_counter()
        ls,ex=updates(net,inp,d,ii,views,opt,sched,s["micro"],label_smoothing=eps);sync();secs=time.perf_counter()-t;h=hardware();h.update(mon.finish());assert ex==len(tr)
        row=dict(epoch=e,label_smoothing=eps,train_loss=ls/ex,seconds=secs,exposures=ex,optimizer_updates=nupd,images_per_second=ex/secs,hardware=h,lrs=[g["lr"] for g in opt.param_groups],
                 order_sha256=hashlib.sha256(ii.astype(np.int64).tobytes()+views.astype(np.int64).tobytes()).hexdigest())
        hist.append(row)
        if e in EVAL_EPOCHS:torch_atomic(dict(state=net.train_state(),epoch=e,config=c),out/f"epoch{e}.pt")
        if e in a["full_states"]:torch_atomic(dict(state=net.train_state(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),epoch=e,history=hist,config=c,rng_note="epoch-boundary reseed seed+ep+1000; no other RNG state needed"),out/f"epoch{e}_full.pt")
        torch_atomic(dict(state=net.train_state(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),epoch=e,history=hist,config=c),last);atomic_json(out/"history.json",hist)
        print("TRAIN",arm,fold,{k:row[k] for k in ("epoch","label_smoothing","train_loss","seconds")},h.get("temperature_max_c"),flush=True)
        if e in EVAL_EPOCHS:
            l,isecs=evaluate(net,inp,d,va);record(out,d,va,e,l,isecs,{})
        assert h.get("temperature_max_c",0)<92,"thermal safety stop; last epoch saved"
    assert frozen_digest(net)==frozen and all((v!=initial[k]).any() for k,v in net.train_state().items())
    ck=torch.load(out/"epoch20.pt",map_location="cpu",weights_only=True);assert all(torch.equal(v,ck["state"][k]) for k,v in net.train_state().items())
    m=read(out/"metrics_epoch20.json");m.update(experiment=arm,fold=fold,seed=seed,label_smoothing=a["smoothing"],trainable_parameters=c["trainable_parameters"],
        seconds=sum(x["seconds"] for x in hist),peak_allocated_mib=max(x["hardware"].get("peak_allocated_mib",0) for x in hist),peak_reserved_mib=max(x["hardware"].get("peak_reserved_mib",0) for x in hist),
        temperature_max_c=max(x["hardware"].get("temperature_max_c",0) for x in hist),training_exposures=sum(x["exposures"] for x in hist),optimizer_updates=sum(x["optimizer_updates"] for x in hist),
        final_loss=hist[-1]["train_loss"],strict_manifest_sha256=sha(STRICT),frozen_unchanged=True,restore_exact=True,git_revision=git("rev-parse","HEAD"))
    # Replication check: the switch4 seed42 fold4 arm is identical to Astra's eps=.1 run through epoch 4.
    if arm=="hp6_ls4_s42" and fold==4 and (ASTRA_SMOOTH/"epoch4.npy").exists():
        p4=pd.read_csv(out/"probabilities_epoch4.csv")[PC].to_numpy();q=np.load(ASTRA_SMOOTH/"epoch4.npy")
        m["astra_smooth_epoch4_replication"]=dict(max_abs=float(np.abs(p4-q).max()),argmax_agreement=float((p4.argmax(1)==q.argmax(1)).mean()))
    atomic_json(out/"metrics.json",m)
    last.unlink()   # epoch-20 full state is not needed: model-only epoch20.pt + epoch*_full.pt retained.
    atomic_json(out/"artifact_manifest.json",{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!="artifact_manifest.json"})
    print("FIT COMPLETE",arm,fold,m["weighted_f1"],m["macro_f1"],flush=True)

# --------------------------- corruption benchmark ---------------------------
def model_for(name,fold):
    if name=="hp6_s42":
        root=W5/"train/six_block"/f"fold{fold}";m=read(root/"metrics.json");assert sha(root/"final.pt")==m["checkpoint_sha256"];ck_path=root/"final.pt";prob=root/"probabilities.csv"
    else:
        root=R/"train"/name/f"fold{fold}";m=read(root/"metrics.json");ck_path=root/"epoch20.pt";assert sha(ck_path)==m["checkpoint_sha256"];prob=root/"probabilities_epoch20.csv"
    net,_=new(SPECS["six_block"]);ck=torch.load(ck_path,map_location="cpu",weights_only=True);assert ck["epoch"]==20;net.restore(ck["state"]);net.eval()
    return net,sha(ck_path),prob
def bench(fold,names):
    from hp_wave6_train import CONDS,render,raw
    from hp_wave6_audit import checked
    d=load_strict();va=d[d.fold.eq(fold)].reset_index(drop=True);allowed=set(d.id);models={};meta={}
    for n in names:
        o=R/"bench"/n/f"fold{fold}";o.mkdir(parents=True,exist_ok=True)
        if (o/"benchmark.json").exists():continue
        src=W6/"bench/six_block"/f"fold{fold}"
        if n=="hp6_s42" and (src/"benchmark.json").exists():
            # Reuse the verified Wave6 seed42 benchmark (same model, same conditions/source).
            b=read(src/"benchmark.json");assert b["checkpoint_sha256"]==read(W5/"train/six_block"/f"fold{fold}"/"metrics.json")["checkpoint_sha256"]
            for k in CONDS:
                assert sha(src/f"{k}.csv")==b["conditions"][k]["probabilities_sha256"];shutil.copyfile(src/f"{k}.csv",o/f"{k}.csv");shutil.copyfile(src/f"{k}.json",o/f"{k}.json")
            b["reused_from"]=str(src.relative_to(ROOT));atomic_json(o/"benchmark.json",b);continue
        net,ck,prob=model_for(n,fold);models[n]=net;meta[n]=(ck,prob,o)
    if not models:return
    raws=[raw(i,allowed) for i in va.id]
    for cond in CONDS:
        todo=[n for n in models if not (meta[n][2]/f"{cond}.json").exists()]
        if not todo:continue
        cool();resources();sync();t=time.perf_counter();x_all=torch.stack([render(a,i,cond) for a,i in zip(raws,va.id)]);ls={n:[] for n in todo}
        with torch.inference_mode():
            for j in range(0,len(va),16):
                x=x_all[j:j+16].to(DEVICE);vv={n:[] for n in todo}
                for v in range(4):
                    z=prefix(models[todo[0]].model,torch.rot90(x,v,(-2,-1)),6)   # frozen prefix is the identical pretrained network for every arm
                    for n in todo:vv[n].append(models[n](z).cpu().numpy())
                for n in todo:ls[n].append(np.stack(vv[n],1))
        sync();secs=time.perf_counter()-t
        for n in todo:
            ck,prob,o=meta[n];l=np.concatenate(ls[n]);p=aggregate(l,"prob")
            err=None
            if cond=="identity":
                old=checked(prob,va);err=float(np.abs(p-old).max());assert np.allclose(p,old,atol=2e-5,rtol=2e-5),(n,err)
            q=va[COLS].copy();q[PC]=p;q.to_csv(o/f"{cond}.csv",index=False);s=enrich(score(va,p))
            s.update(condition=cond,checkpoint_sha256=ck,probabilities_sha256=sha(o/f"{cond}.csv"),strict_manifest_sha256=sha(STRICT),shared_wall_seconds=secs,shared_with=todo,identity_replay_max_abs=err,hardware=hardware())
            atomic_json(o/f"{cond}.json",s);print("BENCH",n,fold,cond,round(s["weighted_f1"],4),flush=True)
        del x_all
    for n,(ck,prob,o) in meta.items():
        a={k:read(o/f"{k}.json") for k in CONDS};atomic_json(o/"benchmark.json",dict(experiment=n,fold=fold,checkpoint_sha256=ck,conditions=a,strict_sha256=sha(STRICT),scope="Wave6 native conditions; C4 probability mean; shared wall time"))
    # Ensure checkpoint prefix assumption: frozen prefix identical across arms.
    fd={frozen_digest(m) for m in models.values()};assert len(fd)==1
def main():
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=["fit","bench"]);ap.add_argument("names",nargs="+");ap.add_argument("--fold",type=int,choices=[1,2,3,4],required=True);q=ap.parse_args()
    torch.set_num_threads(4);assert DEVICE.type=="cuda","GPU unavailable"
    if q.stage=="fit":
        assert len(q.names)==1 and q.names[0] in ARMS;fit(q.names[0],q.fold)
    else:bench(q.fold,q.names)
if __name__=="__main__":main()
