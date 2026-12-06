"""Controlled one-view preprocessing ablations, development only.
The fixed photometric renderings are proposed experimental choices, not tuned
from validation pixels. Use the same common scaling across RGB channels to
preserve relative residual flux before clipping/nonlinear stretching.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="4"
import argparse, json, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib
from hp_wave2 import W2, DEVICE, RadialPool, backbone, dev, atomic_json, save_probs, reset, sync, hardware
from hp_foundation import ROOT, OUT, MEAN, STD, SPLIT, MANIFEST, sha, git, metrics, CLASSES, load_image
from galaxy_features import sky_and_noise
VARIANTS={
 "sky":("HP-W2-030",224,"per-channel 16px border median subtraction; divide by common median of RGB sky levels (floor 1); clip(0.15+0.20*z,0,1), round to uint8"),
 "asinh":("HP-W2-031",224,"per-channel 16px border median subtraction; divide by common median of RGB MAD noise (floor 0.5); clip(0.15+0.15*asinh(z/3),0,1), round to uint8"),
 "res252":("HP-W2-032",252,"raw RGB, full-image 252px bicubic resize; no photometric transformation")
}
def render(id,variant,res):
    if variant=="res252": return load_image(id,res),(0.,0.)
    with Image.open(ROOT/"data/train"/f"{id}.png") as im: raw=np.asarray(im,dtype=np.float32)
    stats=np.array([sky_and_noise(raw[...,c]) for c in range(3)],dtype=np.float32)
    if variant=="sky":
        z=(raw-stats[:,0])/max(float(np.median(stats[:,0])),1.)
        v=.15+.20*z
    elif variant=="asinh":
        z=(raw-stats[:,0])/max(float(np.median(stats[:,1])),.5)
        v=.15+.15*np.arcsinh(z/3.)
    else: raise ValueError(variant)
    clipped=(float(np.mean(v<0)),float(np.mean(v>1)))
    im=Image.fromarray(np.rint(np.clip(v,0,1)*255).astype(np.uint8),"RGB")
    a=np.asarray(im.resize((res,res),Image.Resampling.BICUBIC),dtype=np.float32)/255
    return torch.from_numpy(((a-MEAN)/STD).transpose(2,0,1).copy()),clipped
def extract(variant,batch):
    d=dev(); eid,res,description=VARIANTS[variant]; out=W2/"preprocess_cache"/variant; out.mkdir(parents=True,exist_ok=True)
    if (out/"metadata.json").exists(): return
    m,meta=backbone("base"); m=m.to(DEVICE); pool=RadialPool(res//14).to(DEVICE)
    rr=[]; cc=[]; clips=[]; reset(); sync(); t=time.perf_counter()
    for i in range(0,len(d),batch):
        items=[render(id,variant,res) for id in d.id.iloc[i:i+batch]]
        x=torch.stack([v[0] for v in items]).to(DEVICE); clips.extend(v[1] for v in items)
        with torch.inference_mode():
            f=m.forward_features(x); rr.append(pool(f["x_norm_patchtokens"]).cpu().numpy()); cc.append(f["x_norm_clstoken"].cpu().numpy())
        if i%(batch*20)==0: print("PREPROCESS",variant,i+len(x),len(d),time.perf_counter()-t,flush=True)
    sync(); seconds=time.perf_counter()-t
    r=np.concatenate(rr); c=np.concatenate(cc); assert np.isfinite(r).all() and np.isfinite(c).all()
    file=out/"embeddings.npz"; np.savez_compressed(file,ids=d.id.to_numpy(dtype=str),labels=d.label.to_numpy(),fold=d.fold.to_numpy(),groups=d.group.to_numpy(),radial=r,cls=c)
    clip=np.array(clips); tr=d.fold.ne(4).to_numpy()
    meta.update(variant=variant,description=description,normalization="ImageNet mean/std after uint8 RGB bicubic resize",resolution=res,views=1,ring_sizes=pool.rings.sum(1).tolist(),precision="float32",batch=batch,sample_count=len(d),seconds=seconds,images_per_second=len(d)/seconds,hardware=hardware(),train_fold_clip_mean=clip[tr].mean(0).tolist(),split_sha256=sha(SPLIT),manifest_sha256=sha(MANIFEST),git_commit=git("rev-parse","HEAD"),script_sha256=sha(Path(__file__)),embedding_sha256=sha(file))
    atomic_json(out/"metadata.json",meta);print("PREPROCESS CACHE COMPLETE",variant,meta,flush=True)
def fit(variant,fold):
    d=dev(); eid,res,_=VARIANTS[variant]; cache=W2/"preprocess_cache"/variant; meta=json.loads((cache/"metadata.json").read_text()); z=np.load(cache/"embeddings.npz",allow_pickle=False)
    assert sha(cache/"embeddings.npz")==meta["embedding_sha256"] and meta["split_sha256"]==sha(SPLIT) and meta["manifest_sha256"]==sha(MANIFEST)
    for k,col in [("ids","id"),("labels","label"),("fold","fold"),("groups","group")]: assert np.array_equal(z[k],d[col].to_numpy())
    tr=d.fold.ne(fold).to_numpy(); va=~tr; assert not set(d.group[tr])&set(d.group[va])
    out=W2/"preprocess"/f"{eid}_{variant}_fold{fold}"; out.mkdir(parents=True,exist_ok=True)
    if (out/"metrics.json").exists(): return json.loads((out/"metrics.json").read_text())
    t=time.perf_counter(); x=z["radial"]; y=z["labels"]; clf=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=42)); clf.fit(x[tr],y[tr]); assert list(clf.classes_)==CLASSES
    p=clf.predict_proba(x[va]); save_probs(out,d[va],p);joblib.dump(clf,out/"classifier.joblib")
    m=dict(experiment=eid,backbone="base",pooling="radial",variant=variant,fold=fold,seed=42,trainable_blocks=0,trainable_parameters=clf[-1].coef_.size+clf[-1].intercept_.size,seconds=time.perf_counter()-t,peak_vram_mib=None,cache=meta,**metrics(y[va],p))
    atomic_json(out/"metrics.json",m);print("PREPROCESS PROBE",variant,fold,m["weighted_f1"],m["macro_f1"],flush=True);return m
def main():
    p=argparse.ArgumentParser();p.add_argument("--wait-primary",action="store_true");p.add_argument("--batch",type=int,default=16);p.add_argument("--variants",nargs="+",choices=VARIANTS,default=list(VARIANTS));a=p.parse_args();torch.set_num_threads(4)
    if a.wait_primary:
        t=time.monotonic()
        while True:
            state=json.loads((W2/"pipeline_status.json").read_text())
            if state["stage"]=="primary_experiments_complete": break
            if state["stage"]=="failed": raise RuntimeError("primary pipeline failed; do not contend with recovery")
            if time.monotonic()-t>12*3600: raise TimeoutError("primary pipeline not complete")
            time.sleep(15)
    ref=json.loads((W2/"rotation"/"HP-W2-001_fold4"/"metrics.json").read_text())["weighted_f1"]
    for variant in a.variants:
        extract(variant,a.batch); result=fit(variant,4)
        if result["weighted_f1"]>ref+.005:
            for fold in (1,2,3):fit(variant,fold)
        atomic_json(W2/"preprocess_status.json",dict(last_variant=variant,fold4_weighted_f1=result["weighted_f1"],reference=ref,promoted_to_cv=result["weighted_f1"]>ref+.005))
    print("PREPROCESS SCREEN COMPLETE",flush=True)
if __name__=="__main__":main()
