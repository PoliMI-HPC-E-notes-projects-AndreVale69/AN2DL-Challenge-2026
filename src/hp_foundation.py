"""HP frozen DINOv2 experiments; execute from repository root with uv run --locked --no-sync.
Only official images and the approved group split. Fold 0 features are cached but not scored
during development. Official backbone source/weights live in ignored outputs.
"""
import os
os.environ.setdefault("XFORMERS_DISABLED", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import argparse, hashlib, json, subprocess, sys, time, platform, copy
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from sklearn.svm import SVC
import sklearn, joblib
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/runs/hp"
VENDOR = OUT / "vendor"
SPLIT = ROOT / "outputs/splits/split_v1.csv"
MANIFEST = ROOT / "outputs/manifests/data_manifest_v1.csv"
HASHES = {SPLIT: "bad273c3a8f3e6e651359f2450c9636250bc3a6f0c0ec7e555d650e46e63c9db", MANIFEST: "99caedaf0b40c0588842b82c819d60d6e68b7edadf8b255e5c3b00b7721655b9"}
WEIGHTS = {"small": ("dinov2_vits14", "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"), "base": ("dinov2_vitb14", None)}
MEAN = np.array([.485,.456,.406], np.float32)
STD = np.array([.229,.224,.225], np.float32)
CLASSES = list(range(10))
def sha(p):
    with open(p,"rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def dump(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, default=str)+"\n")
def git(*args, cwd=ROOT):
    return subprocess.check_output(["git",*args],cwd=cwd,text=True).strip()
def rows():
    for p,h in HASHES.items(): assert sha(p)==h, p
    s=pd.read_csv(SPLIT); m=pd.read_csv(MANIFEST)
    assert s.id.is_unique and m.id.is_unique
    assert len(s)==len(m)==4328
    a=s.set_index("id").sort_index(); b=m.set_index("id").sort_index()
    pd.testing.assert_frame_equal(a[["label","group","grey","fold","role"]],b[["label","group","grey","fold","role"]])
    assert s.groupby("group").fold.nunique().max()==1
    labels=pd.read_csv(ROOT/"data/train.csv").set_index("id").sort_index()
    assert labels.label.equals(b.label)
    clean=m.loc[~m.grey & ~m.blank & m.overlay_decision.eq("clean")].sort_values("id").reset_index(drop=True)
    assert len(clean)==2985 and sum(clean.fold.eq(0))==603 and sum(clean.fold.isin([1,2,3]))==1779
    return clean
def load_image(id, res):
    with Image.open(ROOT/"data/train"/f"{id}.png") as im:
        assert im.size==(256,256) and im.mode=="RGB"
        a=np.asarray(im.resize((res,res),Image.Resampling.BICUBIC),dtype=np.float32)/255
    return torch.from_numpy(((a-MEAN)/STD).transpose(2,0,1).copy())
def model_load(kind):
    name,expected=WEIGHTS[kind]; weight=VENDOR/f"{name}_pretrain.pth"
    digest=sha(weight)
    if expected: assert digest==expected
    sys.path.insert(0,str(VENDOR/"dinov2"))
    from dinov2.hub import backbones
    model=getattr(backbones,name)(pretrained=False)
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
    return model.eval().requires_grad_(False), {"model":name,"checkpoint_sha256":digest,"checkpoint_url":f"https://dl.fbaipublicfiles.com/dinov2/{name}/{name}_pretrain.pth","revision":git("rev-parse","HEAD",cwd=VENDOR/"dinov2"),"source":"https://github.com/facebookresearch/dinov2","license_code":"Apache-2.0","license_weights":"Apache-2.0","pretraining":"DINOv2 self-supervised teacher-student distillation, LVD-142M general-purpose","parameters":sum(p.numel() for p in model.parameters())}
def sync(device):
    if device.type=="cuda": torch.cuda.synchronize()
def peak(device):
    return torch.cuda.max_memory_allocated()/2**20 if device.type=="cuda" else None
def reset(device):
    if device.type=="cuda": torch.cuda.reset_peak_memory_stats()
def benchmark(model,device,dim,res):
    """Real synthetic forward/backward qualification; FP16 is tested via autocast, not assumed faster."""
    records=[]; ref=None
    model.to(device)
    for bs in (1,4,8,16,32):
        for amp in (False,True) if device.type=="cuda" else (False,):
            try:
                torch.manual_seed(42)
                x=torch.randn(bs,3,res,res,device=device)
                with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=amp):
                    z=model.forward_features(x)["x_norm_clstoken"]
                    sync(device); reset(device); t=time.perf_counter()
                    for _ in range(3): z=model.forward_features(x)["x_norm_clstoken"]
                    sync(device)
                dt=(time.perf_counter()-t)/3
                finite=bool(torch.isfinite(z).all())
                if bs==1 and not amp: ref=z.float().cpu()
                cosine=float(nn.functional.cosine_similarity(ref,z.float().cpu()).item()) if bs==1 and amp and ref is not None else None
                records.append(dict(batch=bs,amp=amp,images_per_second=bs/dt,peak_mib=peak(device),finite=finite,cosine_to_fp32=cosine))
                print("BENCH",records[-1],flush=True)
                del x,z
            except (RuntimeError,torch.OutOfMemoryError) as e:
                records.append(dict(batch=bs,amp=amp,error=str(e))); print("BENCH FAILED",records[-1],flush=True)
                if device.type=="cuda": torch.cuda.empty_cache()
    # Frozen prefix + trainable final block and head, one optimizer step.
    for bs in (1,4,8):
        try:
            model.blocks[-1].requires_grad_(True); head=nn.Linear(dim,10).to(device)
            optim=torch.optim.AdamW([*model.blocks[-1].parameters(),*head.parameters()],lr=1e-4)
            x=torch.randn(bs,3,res,res,device=device); target=torch.arange(bs,device=device)%10
            before=next(model.blocks[-1].parameters()).detach().clone()
            reset(device); sync(device); t=time.perf_counter()
            loss=nn.functional.cross_entropy(head(model.forward_features(x)["x_norm_clstoken"]),target)
            loss.backward(); optim.step(); sync(device)
            records.append(dict(batch=bs,training_last_block=True,seconds=time.perf_counter()-t,peak_mib=peak(device),finite=bool(torch.isfinite(loss)),changed=bool((before!=next(model.blocks[-1].parameters())).any())))
            print("TRAIN BENCH",records[-1],flush=True)
            # Reload original weights before any extraction; benchmark updates must not contaminate features.
            del optim,head,x,target,before,loss
        except RuntimeError as e:
            records.append(dict(batch=bs,training_last_block=True,error=str(e))); print("TRAIN BENCH FAILED",records[-1],flush=True)
        finally:
            model.requires_grad_(False); model.zero_grad(set_to_none=True)
            if device.type=="cuda": torch.cuda.empty_cache()
    return records
def features(args):
    df=rows(); out=OUT/f"cache_{args.kind}_{args.res}_{args.views}view"; out.mkdir(parents=True,exist_ok=True)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model,meta=model_load(args.kind); dim=model.embed_dim
    if args.benchmark:
        b=benchmark(model,device,dim,args.res)
        dump(out/"benchmark.json",b)
        del model
        if device.type=="cuda": torch.cuda.empty_cache()
        model,meta=model_load(args.kind)
    model.to(device); reset(device)
    n=args.res//14; axis=torch.arange(n,device=device)-(n-1)/2
    r=(axis[:,None]**2+axis[None,:]**2).sqrt().flatten()/(n/2)
    rings=[r<.35,(r>=.35)&(r<.7),r>=.7]
    feats={k:[] for k in ("cls","mean","max","radial","intermediate")}
    t=time.perf_counter()
    for start in range(0,len(df),args.batch):
        x=torch.stack([load_image(i,args.res) for i in df.id.iloc[start:start+args.batch]]).to(device)
        views=[]
        with torch.inference_mode():
            for v in range(args.views):
                xx=torch.rot90(x,v%4,(-2,-1))
                if v>=4: xx=xx.flip(-1)
                # One forward computes intermediate and final tokens without redundant backbone passes.
                layers=model.get_intermediate_layers(xx,n=[5,8,11],return_class_token=True)
                p,c=layers[-1]
                views.append({"cls":c,"mean":p.mean(1),"max":p.amax(1),"radial":torch.cat([p[:,m].mean(1) for m in rings],1),"intermediate":torch.cat([l[1] for l in layers[:-1]],1)})
            for k in feats:
                z=torch.stack([v[k] for v in views]).mean(0).float().cpu().numpy()
                assert np.isfinite(z).all()
                feats[k].append(z)
        if start% (args.batch*20)==0: print(f"EXTRACT {start+len(x)}/{len(df)} {time.perf_counter()-t:.1f}s",flush=True)
    sync(device)
    elapsed=time.perf_counter()-t
    file=out/"embeddings.npz"
    np.savez_compressed(file,ids=df.id.to_numpy(dtype=str),labels=df.label.to_numpy(),fold=df.fold.to_numpy(),groups=df.group.to_numpy(),**{k:np.concatenate(v) for k,v in feats.items()})
    meta.update(dict(commit=git("rev-parse","HEAD"),script_sha256=sha(Path(__file__)),split_sha256=sha(SPLIT),manifest_sha256=sha(MANIFEST),resolution=args.res,preprocessing="PIL full image bicubic resize; RGB /255; ImageNet mean/std; no crop",views=args.views,seed=42,device=str(device),gpu=torch.cuda.get_device_name() if device.type=="cuda" else None,precision="float32",batch=args.batch,seconds=elapsed,images_per_second=len(df)/elapsed,peak_vram_mib=peak(device),sample_count=len(df),feature_dimensions={k:len(v[0][0]) for k,v in feats.items()},embedding_sha256=sha(file),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,python=platform.python_version()))
    dump(out/"metadata.json",meta); print("EXTRACTION COMPLETE",meta,flush=True)
def metrics(y,p):
    pred=p.argmax(1)
    return dict(weighted_f1=f1_score(y,pred,average="weighted"),macro_f1=f1_score(y,pred,average="macro",labels=CLASSES),accuracy=accuracy_score(y,pred),per_class=classification_report(y,pred,labels=CLASSES,output_dict=True,zero_division=0),confusion=confusion_matrix(y,pred,labels=CLASSES).tolist())
def torch_probe(x,y,v,vy,kind,seed):
    torch.manual_seed(seed); torch.set_num_threads(4)
    scaler=StandardScaler().fit(x); a=torch.tensor(scaler.transform(x),dtype=torch.float32); b=torch.tensor(scaler.transform(v),dtype=torch.float32); labels=torch.tensor(y,dtype=torch.long)
    d=a.shape[1]
    model=nn.Linear(d,10) if kind=="linear" else nn.Sequential(nn.LayerNorm(d),nn.Linear(d,128),nn.GELU(),nn.Dropout(.3),nn.Linear(128,10))
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01); gen=torch.Generator().manual_seed(seed)
    # Fixed 60 epochs; no selection on held-out evaluation fold.
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
    hist=[]
    for epoch in range(60):
        model.train(); losses=[]
        for idx in torch.randperm(len(a),generator=gen).split(64):
            opt.zero_grad(); loss=nn.functional.cross_entropy(model(a[idx]),labels[idx]); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        schedule.step(); hist.append(dict(epoch=epoch+1,loss=float(np.mean(losses))))
    model.eval()
    with torch.inference_mode(): p=model(b).softmax(1).numpy()
    return p,dict(state_dict=model.state_dict(),scaler=scaler,architecture=kind,input_dim=d),sum(q.numel() for q in model.parameters()),hist
def probes(args):
    cache=OUT/f"cache_{args.kind}_{args.res}_{args.views}view"; meta=json.loads((cache/"metadata.json").read_text()); z=np.load(cache/"embeddings.npz",allow_pickle=False)
    assert sha(cache/"embeddings.npz")==meta["embedding_sha256"]
    df=rows(); assert np.array_equal(z["ids"],df.id.to_numpy(dtype=str))
    y=z["labels"]; folds=z["fold"]
    reps={k:z[k] for k in ("cls","mean","max","radial","intermediate")}; reps["cls_mean"]=np.concatenate([reps["cls"],reps["mean"]],1)
    configs=[("HP-001","cls","logreg"),("HP-002","cls","linear"),("HP-003","cls","mlp"),("HP-004","mean","logreg"),("HP-005","cls_mean","logreg"),("HP-006","cls","svm"),("HP-008","intermediate","logreg"),("HP-009","radial","logreg"),("HP-009b","max","logreg"),("HP-001b","cls","logreg_l2")]
    if args.only: configs=[c for c in configs if c[0] in args.only.split(",")]
    results=[]
    for fold in args.folds:
        assert fold in (1,2,3,4)
        tr=np.isin(folds,[f for f in (1,2,3,4) if f!=fold]); va=folds==fold
        assert not set(z["groups"][tr])&set(z["groups"][va])
        for eid,rep,kind in configs:
            out=OUT/f"{eid}_{args.kind}_{args.res}_{args.views}v_{rep}_{kind}_fold{fold}_seed{args.seed}"; out.mkdir(parents=True,exist_ok=True)
            t=time.perf_counter(); x=reps[rep]; hist=[]
            if kind in ("linear","mlp"):
                p,obj,n,hist=torch_probe(x[tr],y[tr],x[va],y[va],kind,args.seed)
                torch.save(obj,out/"classifier.pt")
            else:
                if kind=="svm": clf=make_pipeline(StandardScaler(),SVC(C=3,probability=True,random_state=args.seed))
                else: clf=make_pipeline(Normalizer() if kind=="logreg_l2" else StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=args.seed))
                clf.fit(x[tr],y[tr]); assert list(clf.classes_)==CLASSES
                p=clf.predict_proba(x[va]); joblib.dump(clf,out/"classifier.joblib")
                n=int(clf[-1].coef_.size+clf[-1].intercept_.size) if kind!="svm" else None
            assert p.shape==(sum(va),10) and np.isfinite(p).all() and np.allclose(p.sum(1),1)
            data=dict(experiment=eid,backbone=meta["model"],rep=rep,classifier=kind,fold=fold,seed=args.seed,trainable_parameters=n,backbone_parameters=meta["parameters"],seconds=time.perf_counter()-t,peak_vram_mib=0,train_count=int(tr.sum()),val_count=int(va.sum()),classes=CLASSES,cache=meta,history=hist,**metrics(y[va],p))
            dump(out/"metrics.json",data)
            pd.DataFrame(dict(id=z["ids"][va],label=y[va],prediction=p.argmax(1),**{f"p{i}":p[:,i] for i in CLASSES})).to_csv(out/"predictions.csv",index=False)
            results.append({k:data[k] for k in ("experiment","backbone","rep","classifier","fold","seed","trainable_parameters","weighted_f1","macro_f1","accuracy","seconds","peak_vram_mib")})
            print("PROBE",results[-1],flush=True)
    table=pd.DataFrame(results); table.to_csv(cache/f"probes_folds{'-'.join(map(str,args.folds))}_seed{args.seed}_{args.only or 'all'}.csv",index=False); print(table.to_string(index=False),flush=True)
def main():
    p=argparse.ArgumentParser(); p.add_argument("stage",choices=["features","probes"]); p.add_argument("--kind",choices=WEIGHTS,default="small"); p.add_argument("--res",type=int,default=224); p.add_argument("--views",type=int,choices=[1,4,8],default=1); p.add_argument("--batch",type=int,default=16); p.add_argument("--benchmark",action="store_true"); p.add_argument("--folds",type=int,nargs="+",default=[4]); p.add_argument("--seed",type=int,default=42); p.add_argument("--only"); a=p.parse_args(); assert a.res%14==0; torch.set_num_threads(4); (features if a.stage=="features" else probes)(a)
if __name__=="__main__": main()
