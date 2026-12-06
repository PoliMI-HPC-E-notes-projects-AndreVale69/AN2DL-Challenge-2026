"""Wave 3: fixed-epoch confirmation and inference-only ablations, development only."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="4"
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss
from hp_foundation import ROOT,OUT,SPLIT,MANIFEST,sha,git,metrics,CLASSES,load_image
from hp_wave2 import W2,DEVICE,dev,backbone,prefix,tail,representation,RadialPool,atomic_json,reset,sync,hardware,WEIGHT_HASH
from hp_wave2_train import LastBlockClassifier,tensor_batch
from hp_wave2_summary import paired
from hp_wave1_summary import grouped_ci
W3=OUT/"wave3"
PC=[f"p{i}" for i in CLASSES]
COLS=["id","label","fold","group"]
def audit():
    W3.mkdir(parents=True,exist_ok=True)
    a=json.loads((W2/"audit.json").read_text())
    for n,h in a["files"].items():
        f=ROOT/n
        actual=hashlib.sha256(f.read_bytes()[:16402]).hexdigest() if n=="src/RESEARCH_LOG_HP.md" else sha(f)
        assert actual==h,n
    m=json.loads((W2/"final_transfer_manifest.json").read_text())
    for n,h in m.items():
        f=ROOT/n if n.startswith("src/") else W2/n
        if n=="src/RESEARCH_LOG_HP.md":
            # Wave 2 log is append-only; initial audit before adding W3.
            assert sha(f)==h,n
        else: assert sha(f)==h,n
    c=W2/"prefix_base_224_c4"; meta=json.loads((c/"metadata.json").read_text())
    assert sha(c/"prefix.npy")==meta["prefix_sha256"]
    assert sha(SPLIT)==meta["split_sha256"] and sha(MANIFEST)==meta["manifest_sha256"]
    assert meta["checkpoint_sha256"]==WEIGHT_HASH["base"]
    d=dev(); assert pd.read_csv(c/"ids.csv").equals(d[COLS].reset_index(drop=True))
    ck={}
    for f in (1,2,3,4):
        path=W2/"finetune"/f"HP-W2-014_base_cls_fold{f}_seed42"; cfg=json.loads((path/"config.json").read_text())
        assert cfg["fold"]==f and cfg["seed"]==42 and cfg["epochs"]==20 and cfg["trainable_blocks"]==1
        assert cfg["prefix_sha256"]==meta["prefix_sha256"] and cfg["manifest_sha256"]==sha(MANIFEST) and cfg["split_sha256"]==sha(SPLIT)
        assert cfg["script_sha256"]==sha(ROOT/"src/hp_wave2_train.py")
        assert cfg["pooling_script_sha256"]==sha(ROOT/"src/hp_wave2.py")
        train=d[d.fold!=f]; val=d[d.fold==f]
        assert len(train)==cfg["train_count"] and len(val)==cfg["val_count"] and not set(train.group)&set(val.group)
        state=torch.load(path/"last.pt",map_location="cpu",weights_only=True);assert state["epoch"]==20 and len(state["history"])==20
        ck[str(f)]={"last_sha256":sha(path/"last.pt"),"config_sha256":sha(path/"config.json"),"train_ids_sha256":hashlib.sha256("\n".join(train.id).encode()).hexdigest(),"validation_ids_sha256":hashlib.sha256("\n".join(val.id).encode()).hexdigest(),"last_recorded_f1":state["history"][-1]["weighted_f1"]}
    atomic_json(W3/"audit.json",dict(wave1_files=len(a["files"]),wave2_files=len(m),prefix_sha256=meta["prefix_sha256"],checkpoints=ck,git_commit=git("rev-parse","HEAD"),rules_recheck="Kaggle CLI returned HTTP 403 on 2026-11-25; prior verified Wave 2 rules retained; no new pretrained models or external data used"))
    print("AUDIT PASS",len(a["files"]),len(m),ck,flush=True)
def softmax(x):
    x=x-x.max(-1,keepdims=True); e=np.exp(x);return e/e.sum(-1,keepdims=True)
def score(d,p):
    y=d.label.to_numpy(); result=metrics(y,p)
    conf=p.max(1); correct=p.argmax(1)==y
    ece=0.; bins=[]
    for lo,hi in zip(np.linspace(0,1,16)[:-1],np.linspace(0,1,16)[1:]):
        mask=(conf>=lo)&(conf<hi if hi<1 else conf<=hi)
        if mask.any():
            a=float(correct[mask].mean()); c=float(conf[mask].mean());ece+=mask.mean()*abs(a-c);bins.append(dict(lo=lo,hi=hi,n=int(mask.sum()),accuracy=a,confidence=c))
    result.update(nll=log_loss(y,p,labels=CLASSES),ece15=ece,brier=float(((p-np.eye(10)[y])**2).sum(1).mean()),calibration_bins=bins)
    return result
def save(out,d,p,extra=None):
    out.mkdir(parents=True,exist_ok=True); assert len(d)==len(p) and set(d.fold)<=set([1,2,3,4])
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5)
    frame=d[COLS].reset_index(drop=True).copy()
    for i,k in enumerate(PC):frame[k]=p[:,i]
    frame.to_csv(out/"probabilities.csv",index=False)
    s=score(d,p);s.update(extra or {});atomic_json(out/"metrics.json",s);return s
def eval_logits(net,p,idx,batch=32):
    logits=[]; net.eval()
    with torch.inference_mode():
        for j in range(0,len(idx),batch):
            ii=idx[j:j+batch]; logits.append(np.stack([net(tensor_batch(p,ii,np.full(len(ii),v),DEVICE)).cpu().numpy() for v in range(4)],1))
    return np.concatenate(logits)
def reflection_logits(net,d,batch=16):
    result=[]; net.eval()
    with torch.inference_mode():
        for j in range(0,len(d),batch):
            x=torch.stack([load_image(i,224) for i in d.id.iloc[j:j+batch]]).to(DEVICE)
            result.append(np.stack([net(prefix(net.model,torch.rot90(x,v,(-2,-1)).flip(-1),1)).cpu().numpy() for v in range(4)],1))
            if j%(batch*10)==0:print("REFLECTION",int(d.fold.iloc[0]),j+len(x),len(d),flush=True)
    return np.concatenate(result)
def aggregate(a,mode):
    if mode=="single":return softmax(a[:,0])
    if mode=="prob":return softmax(a).mean(1)
    if mode=="logit":return softmax(a.mean(1))
    raise ValueError(mode)
def consistency(c,r,mode):
    p=aggregate(c,mode); q=aggregate(np.roll(c,1,1),mode); f=aggregate(r,mode)
    return dict(rotation_agreement=float((p.argmax(1)==q.argmax(1)).mean()),rotation_probability_mae=float(np.abs(p-q).mean()),reflection_agreement=float((p.argmax(1)==f.argmax(1)).mean()),reflection_probability_mae=float(np.abs(p-f).mean()),scope="exact orbit permutation for rotations/reflections; reflected inputs actually extracted")
def reconstruct():
    d=dev(); c=W2/"prefix_base_224_c4"; cache=np.load(c/"prefix.npy",mmap_mode="r")
    a=json.loads((W3/"audit.json").read_text())
    m,meta=backbone("base"); net=LastBlockClassifier(m.embed_dim,"cls",m).to(DEVICE)
    modes=[("HP-W3-001",4,"single"),("HP-W3-002",4,"prob"),("HP-W3-003",8,"prob"),("HP-W3-004",4,"logit"),("HP-W3-005",8,"logit")]
    for f in (1,2,3,4):
        src=W2/"finetune"/f"HP-W2-014_base_cls_fold{f}_seed42"; out=W3/"inference"/f"fold{f}";out.mkdir(parents=True,exist_ok=True)
        assert sha(src/"last.pt")==a["checkpoints"][str(f)]["last_sha256"]
        ck=torch.load(src/"last.pt",map_location="cpu",weights_only=True);assert ck["epoch"]==20
        net.restore(ck["state"]); idx=np.flatnonzero(d.fold.eq(f).to_numpy()); va=d.iloc[idx].reset_index(drop=True)
        reset();sync();t=time.perf_counter(); l=eval_logits(net,cache,idx);sync();csec=time.perf_counter()-t
        p=aggregate(l,"prob"); actual=metrics(va.label,p)["weighted_f1"]; assert abs(actual-ck["history"][-1]["weighted_f1"])<1e-7,(actual,ck["history"][-1])
        # Persist fixed-schedule C4 immediately; never wait on optional reflected extraction.
        s=save(out/"HP-W3-002",va,p,dict(experiment="HP-W3-002",fold=f,seed=42,epoch=20,trainable_blocks=1,inference="C4 probability",cached_seconds=csec,hardware=hardware(),checkpoint_sha256=sha(src/"last.pt")))
        print("FIXED C4",f,s["weighted_f1"],s["macro_f1"],flush=True)
        sync();t=time.perf_counter();r=reflection_logits(net,va);sync();rsec=time.perf_counter()-t
        np.savez_compressed(out/"logits.npz",ids=va.id.to_numpy(dtype=str),c4=l,reflected_c4=r)
        for eid,n,mode in modes:
            x=l if n==4 else np.concatenate([l,r],1); ref=r if n==4 else np.concatenate([r,l],1)
            pp=aggregate(x,mode);s=save(out/eid,va,pp,dict(experiment=eid,fold=f,seed=42,epoch=20,trainable_blocks=1,inference=("single" if mode=="single" else ("C4" if n==4 else "D4")+" "+mode),cached_c4_seconds=csec,raw_reflections_seconds=rsec,hardware=hardware(),checkpoint_sha256=sha(src/"last.pt"),consistency=consistency(x,ref,mode)))
            print("INFERENCE",eid,f,s["weighted_f1"],s["macro_f1"],s["nll"],flush=True)
    summarize_inference()
def readprob(path):
    f=pd.read_csv(path);f["prediction"]=f[PC].to_numpy().argmax(1);return f
def summarize_inference():
    d=dev().set_index("id"); table=[]; frames={}
    for eid in ("HP-W3-001","HP-W3-002","HP-W3-003","HP-W3-004","HP-W3-005"):
        paths=sorted((W3/"inference").glob(f"fold*/{eid}/probabilities.csv"))
        if len(paths)!=4:continue
        f=pd.concat([readprob(x) for x in paths]).sort_values("id");assert f.id.is_unique and set(f.id)==set(d.index)
        assert np.array_equal(f.label,d.loc[f.id,"label"]) and np.array_equal(f.fold,d.loc[f.id,"fold"]) and np.array_equal(f.group,d.loc[f.id,"group"])
        out=W3/"inference_oof"/eid; s=save(out,f,f[PC].to_numpy(),dict(experiment=eid,fold_scores=[json.loads((x.parent/"metrics.json").read_text())["weighted_f1"] for x in paths],seed=42,epoch=20,trainable_blocks=1))
        s["fold_mean"]=float(np.mean(s["fold_scores"]));s["fold_sd"]=float(np.std(s["fold_scores"],ddof=1));s["ci95"]=grouped_ci(f,d.loc[f.id,"group"].to_numpy());atomic_json(out/"metrics.json",s)
        frames[eid]=f;table.append({k:s[k] for k in ("experiment","fold_mean","fold_sd","weighted_f1","macro_f1","nll","ece15","brier")})
    if "HP-W3-002" in frames:
        old=pd.read_csv(W2/"oof_HP-W2-014_base_cls_seed42.csv");checks=[dict(candidate="HP-W3-002",reference="W2 exploratory best",**paired(frames["HP-W3-002"],old,d))]
        for eid,f in frames.items():
            if eid!="HP-W3-002":checks.append(dict(candidate=eid,reference="HP-W3-002",**paired(f,frames["HP-W3-002"],d)))
        atomic_json(W3/"inference_paired.json",checks)
    pd.DataFrame(table).to_csv(W3/"inference_summary.csv",index=False);print(pd.DataFrame(table).to_string(index=False),flush=True)
if __name__=="__main__":
    torch.set_num_threads(4);p=argparse.ArgumentParser();p.add_argument("stage",choices=["audit","reconstruct","summary"]);a=p.parse_args();{"audit":audit,"reconstruct":reconstruct,"summary":summarize_inference}[a.stage]()
