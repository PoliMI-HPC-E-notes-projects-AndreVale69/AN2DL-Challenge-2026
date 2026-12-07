"""Wave 2: rotation-aware DINOv2 and cached-prefix domain adaptation.
Only development folds 1–4. Wave 1 artifacts are read-only. The cache stores exact
FP32 tokens after the frozen prefix for each discrete rotation; it is never used
with a different augmentation or preprocessing. Execute from the repository root.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="4"
import argparse, json, time, subprocess, resource, math, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
import joblib
from hp_foundation import ROOT, OUT, VENDOR, SPLIT, MANIFEST, rows, sha, dump, git, load_image, model_load, metrics, CLASSES
W2=OUT/"wave2"
PIN="7764ea0f912e53c92e82eb78a2a1631e92725fc8"
WEIGHT_HASH={"small":"b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9","base":"0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"}
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
def dev():
    d=rows(); d=d[d.fold.isin([1,2,3,4])].reset_index(drop=True)
    assert len(d)==2382 and d.groupby("group").fold.nunique().max()==1
    return d
def backbone(kind):
    m,meta=model_load(kind)
    assert meta["checkpoint_sha256"]==WEIGHT_HASH[kind] and meta["revision"]==PIN
    assert not m.chunked_blocks and m.num_register_tokens==0 and len(m.blocks)==12
    return m,meta
def sync():
    if DEVICE.type=="cuda": torch.cuda.synchronize()
def hardware():
    result={"cpu_max_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
    if DEVICE.type=="cuda":
        result.update(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        try:
            s=subprocess.check_output(["nvidia-smi","--query-gpu=temperature.gpu,utilization.gpu,memory.used","--format=csv,noheader,nounits"],text=True).strip().split(",")
            result.update(temperature_c=int(s[0]),gpu_utilization_pct=int(s[1]),device_used_mib=int(s[2]))
        except Exception: pass
    return result
def reset():
    if DEVICE.type=="cuda": torch.cuda.reset_peak_memory_stats()
def atomic_json(path,value):
    path=Path(path); temp=path.with_suffix(path.suffix+".tmp")
    dump(temp,value); temp.replace(path)
def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if DEVICE.type=="cuda": torch.cuda.manual_seed_all(seed)
class RadialPool(nn.Module):
    """Exact Wave 1 annuli, row-major 16x16 patch grid, output (B,3*D).
    Boolean selection + mean is differentiable with respect to every patch token.
    """
    def __init__(self,n=16):
        super().__init__()
        axis=torch.arange(n,dtype=torch.float32)-(n-1)/2
        r=(axis[:,None]**2+axis[None,:]**2).sqrt().flatten()/(n/2)
        self.register_buffer("rings",torch.stack([r<.35,(r>=.35)&(r<.7),r>=.7]))
        assert self.rings.sum(0).eq(1).all()
    def forward(self,p):
        assert p.ndim==3 and p.shape[1]==self.rings.shape[1]
        return torch.cat([p[:,mask].mean(1) for mask in self.rings],1)
def prefix(m,x,blocks=1):
    """No gradients for frozen patch embed/position and earlier blocks."""
    with torch.no_grad():
        x=m.prepare_tokens_with_masks(x)
        for block in m.blocks[:-blocks]: x=block(x)
    return x
def tail(m,z,blocks=1):
    for block in m.blocks[-blocks:]: z=block(z)
    return m.norm(z)
def representation(z,pool,kind):
    c=z[:,0]; p=z[:,1:]
    if kind=="cls": return c
    r=pool(p)
    if kind=="radial": return r
    if kind=="cls_radial": return torch.cat([c,r],1)
    raise ValueError(kind)
def qualification(m,pool,x):
    """Check exact decomposition and differentiable pooling on real images."""
    m.eval(); m.requires_grad_(False)
    with torch.no_grad():
        original=m.forward_features(x)
        z=prefix(m,x); v=tail(m,z)
        p=original["x_norm_patchtokens"]; old=torch.cat([p[:,mask].mean(1) for mask in pool.rings],1)
        e={"cls_max_abs":float((v[:,0]-original["x_norm_clstoken"]).abs().max()),"patch_max_abs":float((v[:,1:]-p).abs().max()),"pool_max_abs":float((old-pool(v[:,1:])).abs().max()),"ring_sizes":pool.rings.sum(1).tolist()}
        assert torch.allclose(v[:,0],original["x_norm_clstoken"],atol=2e-5,rtol=2e-5)
        assert torch.allclose(v[:,1:],p,atol=2e-5,rtol=2e-5)
        assert torch.allclose(old,pool(v[:,1:]),atol=2e-5,rtol=2e-5)
        for k in range(4):
            assert torch.equal(pool.rings.reshape(3,16,16),torch.rot90(pool.rings.reshape(3,16,16),k,(-2,-1)))
        assert torch.equal(pool.rings.reshape(3,16,16),pool.rings.reshape(3,16,16).flip(-1))
    m.blocks[-1].requires_grad_(True)
    head=nn.Linear(m.embed_dim*3,10).to(DEVICE)
    loss=head(pool(tail(m,z)[:,1:])).square().mean(); loss.backward()
    frozen=[p for p in m.parameters() if not p.requires_grad]
    trainable=[p for p in m.parameters() if p.requires_grad]
    e.update(frozen_grad_none=all(p.grad is None for p in frozen),trainable_grad_finite=all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in trainable),trainable_grad_nonzero=sum(int(p.grad.abs().sum()>0) for p in trainable))
    assert e["frozen_grad_none"] and e["trainable_grad_finite"] and e["trainable_grad_nonzero"]==len(trainable)
    m.zero_grad(set_to_none=True); m.requires_grad_(False)
    return e
def prepare(a):
    d=dev(); out=W2/f"prefix_{a.kind}_224_c4"; out.mkdir(parents=True,exist_ok=True)
    if (out/"metadata.json").exists():
        print("Already complete:",out,flush=True); return
    m,meta=backbone(a.kind); m=m.to(DEVICE); pool=RadialPool().to(DEVICE)
    D=m.embed_dim; N=len(d); B=a.batch
    identity=dict(kind=a.kind,ids_sha256=__import__("hashlib").sha256("\n".join(d.id).encode()).hexdigest(),checkpoint_sha256=meta["checkpoint_sha256"],script_sha256=sha(Path(__file__)),split_sha256=sha(SPLIT),manifest_sha256=sha(MANIFEST),resolution=224,views=[0,90,180,270],precision="float32",prefix_blocks=11,preprocessing="Wave 1 full RGB bicubic resize 224, ImageNet mean/std")
    progress=out/"progress.json"
    if progress.exists():
        state=json.loads(progress.read_text()); assert state["identity"]==identity; start=state["completed"]
        arr=np.lib.format.open_memmap(out/"prefix.npy",mode="r+")
        cls=np.lib.format.open_memmap(out/"cls_views.npy",mode="r+")
        rad=np.lib.format.open_memmap(out/"radial_views.npy",mode="r+")
        elapsed_before=state["elapsed_seconds"]
    else:
        start=0; elapsed_before=0
        arr=np.lib.format.open_memmap(out/"prefix.npy",mode="w+",dtype=np.float32,shape=(N,4,257,D))
        cls=np.lib.format.open_memmap(out/"cls_views.npy",mode="w+",dtype=np.float32,shape=(N,4,D))
        rad=np.lib.format.open_memmap(out/"radial_views.npy",mode="w+",dtype=np.float32,shape=(N,4,3*D))
        d[["id","label","fold","group"]].to_csv(out/"ids.csv",index=False)
    x=torch.stack([load_image(i,224) for i in d.id.iloc[:2]]).to(DEVICE)
    q=qualification(m,pool,x); print("QUALIFICATION",q,flush=True); atomic_json(out/"qualification.json",q)
    reset(); t=time.perf_counter()
    for i in range(start,N,B):
        x=torch.stack([load_image(id,224) for id in d.id.iloc[i:i+B]]).to(DEVICE)
        with torch.no_grad():
            for k in range(4):
                z=prefix(m,torch.rot90(x,k,(-2,-1))); v=tail(m,z)
                assert torch.isfinite(v).all()
                arr[i:i+len(x),k]=z.cpu().numpy(); cls[i:i+len(x),k]=v[:,0].cpu().numpy(); rad[i:i+len(x),k]=pool(v[:,1:]).cpu().numpy()
        if i%(B*10)==0 or i+len(x)==N:
            arr.flush(); cls.flush(); rad.flush()
            st=dict(identity=identity,completed=i+len(x),total=N,elapsed_seconds=elapsed_before+time.perf_counter()-t,hardware=hardware())
            atomic_json(progress,st); print("CACHE",a.kind,st["completed"],"/",N,round(st["elapsed_seconds"],1),st["hardware"],flush=True)
    sync(); elapsed=elapsed_before+time.perf_counter()-t
    # Wave 1 equivalence restricted to development only; never score outer rows.
    w=np.load(OUT/f"cache_{a.kind}_224_1view/embeddings.npz",allow_pickle=False)
    ids=pd.Index(w["ids"]); idx=ids.get_indexer(d.id); assert (idx>=0).all()
    e={"cls_max_abs":float(np.max(np.abs(cls[:,0]-w["cls"][idx]))),"radial_max_abs":float(np.max(np.abs(rad[:,0]-w["radial"][idx])))}
    assert np.allclose(cls[:,0],w["cls"][idx],atol=1e-3,rtol=1e-3) and np.allclose(rad[:,0],w["radial"][idx],atol=1e-3,rtol=1e-3),e
    compact=out/"rotation_embeddings.npz"
    np.savez_compressed(compact,ids=d.id.to_numpy(dtype=str),labels=d.label.to_numpy(),fold=d.fold.to_numpy(),groups=d.group.to_numpy(),cls_views=np.asarray(cls),radial_views=np.asarray(rad),cls_mean=cls.mean(1),radial_mean=rad.mean(1),radial_max=rad.max(1))
    # Reflection and rotation diagnostic on a fixed, development-training-only subset.
    chosen=np.flatnonzero(d.fold.ne(4).to_numpy())[:32]; refl=[]
    with torch.no_grad():
        for i in range(0,len(chosen),B):
            x=torch.stack([load_image(id,224) for id in d.id.iloc[chosen[i:i+B]]]).to(DEVICE).flip(-1)
            v=[representation(tail(m,prefix(m,torch.rot90(x,k,(-2,-1)))),pool,"radial").cpu().numpy() for k in range(4)]
            refl.append(np.stack(v,1))
    np.savez_compressed(out/"reflection_diagnostic.npz",indices=chosen,radial_views=np.concatenate(refl))
    meta.update(identity,parameters=meta["parameters"],sample_count=N,prefix_shape=list(arr.shape),prefix_bytes=(out/"prefix.npy").stat().st_size,prefix_sha256=sha(out/"prefix.npy"),compact_sha256=sha(compact),ids_csv_sha256=sha(out/"ids.csv"),equivalence=e,qualification=q,seconds=elapsed,images_per_second=N*4/elapsed,hardware=hardware(),git_commit=git("rev-parse","HEAD"),torch=torch.__version__,device=str(DEVICE),batch=B)
    atomic_json(out/"metadata.json",meta); print("PREPARE COMPLETE",a.kind,meta,flush=True)
def load_cache(kind,need_prefix=False):
    d=dev(); c=W2/f"prefix_{kind}_224_c4"; meta=json.loads((c/"metadata.json").read_text())
    assert meta["checkpoint_sha256"]==WEIGHT_HASH[kind] and meta["split_sha256"]==sha(SPLIT) and meta["manifest_sha256"]==sha(MANIFEST)
    assert sha(c/"rotation_embeddings.npz")==meta["compact_sha256"] and sha(c/"ids.csv")==meta["ids_csv_sha256"]
    z=np.load(c/"rotation_embeddings.npz",allow_pickle=False)
    for k,col in [("ids","id"),("labels","label"),("fold","fold"),("groups","group")]: assert np.array_equal(z[k],d[col].to_numpy())
    if need_prefix:
        p=np.load(c/"prefix.npy",mmap_mode="r")
        assert list(p.shape)==meta["prefix_shape"] and p.dtype==np.float32
        return d,z,meta,p
    return d,z,meta
def save_probs(out,d,p):
    assert p.shape==(len(d),10) and np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5)
    pd.DataFrame(dict(id=d.id,label=d.label,prediction=p.argmax(1),**{f"p{i}":p[:,i] for i in CLASSES})).to_csv(out/"predictions.csv",index=False)
def rotation(a):
    d,z,meta=load_cache("base"); root=W2/"rotation"; root.mkdir(exist_ok=True)
    y=d.label.to_numpy(); folds=d.fold.to_numpy()
    for fold in a.folds:
        tr=folds!=fold; va=~tr; assert not set(d.group[tr])&set(d.group[va])
        for eid,key,mode in [("HP-W2-001","radial_views","single"),("HP-W2-002","cls_views","mean"),("HP-W2-003","radial_views","mean"),("HP-W2-004","radial_views","probability"),("HP-W2-004b","radial_views","max")]:
            out=root/f"{eid}_fold{fold}"; out.mkdir(exist_ok=True)
            t=time.perf_counter(); v=z[key]; clf=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=42))
            if mode=="probability":
                clf.fit(v[tr].reshape(-1,v.shape[-1]),np.repeat(y[tr],4))
                p=clf.predict_proba(v[va].reshape(-1,v.shape[-1])).reshape(-1,4,10).mean(1)
            else:
                x=v[:,0] if mode=="single" else v.mean(1) if mode=="mean" else v.max(1)
                clf.fit(x[tr],y[tr]); p=clf.predict_proba(x[va])
            assert list(clf.classes_)==CLASSES
            save_probs(out,d[va],p); joblib.dump(clf,out/"classifier.joblib")
            result=dict(experiment=eid,fold=fold,representation=key,aggregation=mode,trainable_parameters=clf[-1].coef_.size+clf[-1].intercept_.size,seconds=time.perf_counter()-t,cache=meta,**metrics(y[va],p))
            # Consistency under cyclic permutation of the four already extracted views.
            if key=="radial_views" and mode in ("single","mean","max","probability"):
                rd=np.load(W2/"prefix_base_224_c4"/"reflection_diagnostic.npz")
                k=rd["indices"]; u=v[k]; r=rd["radial_views"]
                def predict(vv):
                    if mode=="probability": return clf.predict_proba(vv.reshape(-1,vv.shape[-1])).reshape(-1,4,10).mean(1)
                    xx=vv[:,0] if mode=="single" else vv.mean(1) if mode=="mean" else vv.max(1)
                    return clf.predict_proba(xx)
                p0=predict(u); pr=predict(np.roll(u,1,axis=1)); pf=predict(r)
                result["consistency"]={"n":len(k),"rotation_mean_abs_probability_delta":float(np.abs(p0-pr).mean()),"rotation_label_agreement":float((p0.argmax(1)==pr.argmax(1)).mean()),"reflection_mean_abs_probability_delta":float(np.abs(p0-pf).mean()),"reflection_label_agreement":float((p0.argmax(1)==pf.argmax(1)).mean()),"scope":"fixed development subset; rotation permutes complete C4 orbit; reflection actually re-extracted"}
            atomic_json(out/"metrics.json",result); print("ROT",eid,fold,result["weighted_f1"],result["macro_f1"],flush=True)
def main():
    p=argparse.ArgumentParser(); p.add_argument("stage",choices=["prepare","rotation"]); p.add_argument("--kind",choices=["small","base"],default="base"); p.add_argument("--batch",type=int,default=16); p.add_argument("--folds",type=int,nargs="+",default=[4,1,2,3]); a=p.parse_args(); torch.set_num_threads(4); W2.mkdir(parents=True,exist_ok=True)
    assert all(f in [1,2,3,4] for f in a.folds)
    (prepare if a.stage=="prepare" else rotation)(a)
if __name__=="__main__": main()
