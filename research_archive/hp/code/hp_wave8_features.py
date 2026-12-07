"""HP Wave 8 — frozen DINOv3 / DINOv2 feature extraction on strict development images only.

Only the 2,104 IDs of the strict development manifest (folds 1-4) are ever opened; fold 0
and test images are never loaded. Features are deterministic per image and per C4 view
(0/90/180/270 deg rotation of the normalised image), shared by all folds; every fitted
transformation (scaler, classifier, head) is fitted inside each fold by the consumers.

Backbones (general-purpose only, no astronomy/satellite checkpoints):
  dinov3_vitsp16 : timm vit_small_plus_patch16_dinov3.lvd1689m (DINOv3 ViT-S+/16, LVD-1689M web)
  dinov3_vits16  : timm vit_small_patch16_dinov3.lvd1689m      (DINOv3 ViT-S/16, LVD-1689M web)
  dinov2_vitb14  : existing pinned DINOv2 ViT-B/14 (HP6 backbone)  -- matched control
  dinov2_vits14  : existing pinned DINOv2 ViT-S/14                 -- size-matched control
Native preprocessing: DINOv3 at its pretrained 256 px (images are natively 256 px, no resize);
DINOv2 at 224 px bicubic exactly as in HP1-HP6 (hp_foundation.load_image).
Stored per image/view: final-norm CLS and mean-patch tokens at blocks 6, 9, 12 and, for
token backbones, 2x2 average-pooled final-norm patch tokens on an 8x8 grid (+ final CLS) in FP16.
"""
import os,sys
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import argparse,json,time,hashlib,shutil
from pathlib import Path
import numpy as np,pandas as pd,torch
import torch.nn.functional as F
from hp_foundation import ROOT,sha,load_image,git
from hp_wave5_audit import STRICT,load_strict
from hp_wave2 import DEVICE,backbone,sync,reset,hardware,atomic_json
from hp_wave2_train import EpochMonitor
R8=ROOT/"outputs/runs/hp/wave8_new_foundation_recurrence_20261127"
sys.path.insert(0,str(R8/"vendor/pylib"))
BACKBONES={
 "dinov3_vitsp16":dict(kind="timm",name="vit_small_plus_patch16_dinov3",tag="lvd1689m",res=256,dim=384,grid=16,tokens=True,
     sha256="423e7b4b1103de4100a5c19a436cc00f1a994d82835ed51623b209ccfd1e9615",hf_repo="timm/vit_small_plus_patch16_dinov3.lvd1689m",hf_commit="c35074f0e1a65242948168c9358ce26705c4deb2"),
 "dinov3_vits16":dict(kind="timm",name="vit_small_patch16_dinov3",tag="lvd1689m",res=256,dim=384,grid=16,tokens=False,
     sha256="2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040",hf_repo="timm/vit_small_patch16_dinov3.lvd1689m",hf_commit="3bf4720a82ec2066db88137180ff1f83a675cef0"),
 "dinov2_vitb14":dict(kind="dinov2",name="base",res=224,dim=768,grid=16,tokens=True),
 "dinov2_vits14":dict(kind="dinov2",name="small",res=224,dim=384,grid=16,tokens=False),
}
LAYERS=(5,8,11)   # 0-based: blocks 6, 9, 12
FEAT=R8/"features"
def read(p):return json.loads(Path(p).read_text())
def load(name):
    b=BACKBONES[name]
    if b["kind"]=="dinov2":
        m,meta=backbone(b["name"]);m.eval();return m.to(DEVICE),meta
    import timm,safetensors.torch as st
    w=R8/"weights"/f"{b['name']}.{b['tag']}"/"model.safetensors";assert sha(w)==b["sha256"],"checkpoint hash"
    m=timm.create_model(b["name"],pretrained=False,num_classes=0);m.load_state_dict(st.load_file(str(w)),strict=True)
    # Match the official checkpoint behaviour: original RoPE periods are a bfloat16 buffer (timm model card).
    m.rope.periods=m.rope.periods.to(torch.bfloat16).to(torch.float32)
    m.eval()
    meta=dict(model=b["name"]+"."+b["tag"],checkpoint_sha256=b["sha256"],source="https://huggingface.co/"+b["hf_repo"],hf_commit=b["hf_commit"],original="https://github.com/facebookresearch/dinov3",
              license="DINOv3 License (custom, Meta; LICENSE.md stored with weights)",pretraining="DINOv3 self-supervised, distilled from ViT-7B on LVD-1689M general web images (not SAT-493M)",
              parameters=sum(p.numel() for p in m.parameters()),blocks=len(m.blocks),embed_dim=m.embed_dim,prefix_tokens=m.num_prefix_tokens,timm_version=timm.__version__,rope_periods="bf16-truncated as original")
    return m.to(DEVICE),meta
@torch.inference_mode()
def forward(name,m,x):
    """x: (N,3,H,W) normalised. Returns globals (N,6,D) [cls6,cls9,cls12,mean6,mean9,mean12] and pooled tokens (N,65,D)."""
    b=BACKBONES[name]
    if b["kind"]=="dinov2":
        out=m.get_intermediate_layers(x,n=list(LAYERS),reshape=False,return_class_token=True,norm=True)
        pats=[o[0] for o in out];clss=[o[1] for o in out]
    else:
        out=m.forward_intermediates(x,indices=list(LAYERS),norm=True,output_fmt="NLC",return_prefix_tokens=True,intermediates_only=True)
        pats=[o[0] for o in out];clss=[o[1][:,0] for o in out]
    g=torch.stack(clss+[p.mean(1) for p in pats],1)
    p=pats[-1];n,l,d=p.shape;s=int(round(l**.5));assert s*s==l==b["grid"]**2
    t=F.avg_pool2d(p.transpose(1,2).reshape(n,d,s,s),2).flatten(2).transpose(1,2)   # (N,64,D)
    return g.float(),torch.cat([clss[-1][:,None],t],1).float()
def images(d,ids,res):return torch.stack([load_image(i,res) for i in ids])
def qualify(name,n=32):
    """Throughput/VRAM/temperature for FP32 vs FP16 autocast; determinism; numerical agreement."""
    d=load_strict();b=BACKBONES[name];out=R8/"qualification"/name;out.mkdir(parents=True,exist_ok=True)
    m,meta=load(name);ids=d.id.iloc[np.flatnonzero(d.fold.ne(4))[:n]]
    x=images(d,ids,b["res"])
    if b["res"]==256:
        import PIL.Image as I
        raw=np.asarray(I.open(ROOT/"data/train"/f"{ids.iloc[0]}.png"),np.float32)/255;from hp_foundation import MEAN,STD
        assert torch.equal(torch.from_numpy(((raw-MEAN)/STD).transpose(2,0,1).copy()),x[0]),"256 path must be the untouched native image"
    res={}
    for prec in ("fp32","fp16_autocast","bf16_autocast"):
        try:
            reset();sync();mon=EpochMonitor(True);mon.start();t=time.perf_counter();gs=[]
            for rep in range(3):
                for v in range(4):
                    xx=torch.rot90(x,v,(-2,-1)).to(DEVICE)
                    if prec=="fp32":g,_=forward(name,m,xx)
                    else:
                        with torch.autocast("cuda",dtype=torch.float16 if prec.startswith("fp16") else torch.bfloat16):g,_=forward(name,m,xx)
                    gs.append(g.cpu())
            sync();secs=time.perf_counter()-t;h=hardware();h.update(mon.finish())
            res[prec]=dict(images_per_second=3*4*n/secs,seconds=secs,hardware=h,first=gs[0],det=float((gs[0]-gs[4]).abs().max()))
        except Exception as e:res[prec]=dict(error=repr(e))
    ref=res["fp32"]["first"]
    for k,v in res.items():
        if "first" in v:
            f=v.pop("first");v["max_abs_vs_fp32"]=float((f-ref).abs().max());v["min_cosine_vs_fp32"]=float(F.cosine_similarity(f.flatten(1),ref.flatten(1)).min());v["finite"]=bool(torch.isfinite(f).all())
            v["repeat_max_abs"]=v.pop("det")
    fp=res["fp32"];alt=[k for k in ("fp16_autocast","bf16_autocast") if "error" not in res[k] and res[k]["images_per_second"]>=1.3*fp["images_per_second"] and res[k]["min_cosine_vs_fp32"]>.9999]
    chosen=alt[0] if alt else "fp32"
    est=4*len(d)/res[chosen]["images_per_second"]
    r=dict(backbone=name,meta=meta,precision=res,chosen_precision=chosen,rule="lower precision only if >=1.3x faster and min cosine >0.9999 vs FP32 (frozen before measurement)",estimated_full_extraction_seconds=est,
           disk_bytes_estimate=dict(globals=len(d)*4*6*b["dim"]*4,tokens=len(d)*4*65*b["dim"]*2 if b["tokens"] else 0),strict_sha256=sha(STRICT))
    atomic_json(out/"qualification.json",r);print("QUALIFIED",name,chosen,json.dumps({k:{a:v.get(a) for a in ("images_per_second","max_abs_vs_fp32","min_cosine_vs_fp32","repeat_max_abs","error")} for k,v in res.items()}),flush=True);return r
COND_SOURCE="hp_wave6_train (Wave6 native transforms: mixture_A seeded per ID, blur sigma 1.5 at native 256 px)"
def cond_images(d,ids,res,cond):
    """Corrupted rendering identical to the Wave6 benchmark; DINOv3 keeps native 256 px (no resize)."""
    from hp_wave6_train import render,raw,spec,normalize,T
    allowed=set(d.id);out=[]
    for i in ids:
        a=raw(i,allowed)
        out.append(render(a,i,cond) if res==224 else normalize(T.apply(a,spec(i,cond))))
    return torch.stack(out)
def extract(name,cond="identity"):
    d=load_strict();b=BACKBONES[name];q=read(R8/"qualification"/name/"qualification.json");prec=q["chosen_precision"]
    tokens=b["tokens"] and (cond=="identity" or name=="dinov3_vitsp16")
    out=FEAT/(name if cond=="identity" else f"{name}__{cond}");out.mkdir(parents=True,exist_ok=True)
    if (out/"metadata.json").exists():print("EXISTS",name);return
    assert shutil.disk_usage(R8).free>6*2**30+sum(q["disk_bytes_estimate"].values()),"disk reserve"
    m,meta=load(name);N=len(d);G=np.lib.format.open_memmap(out/"globals.npy.tmp",mode="w+",dtype=np.float32,shape=(N,4,6,b["dim"]))
    T=np.lib.format.open_memmap(out/"tokens.npy.tmp",mode="w+",dtype=np.float16,shape=(N,4,65,b["dim"])) if tokens else None
    bs=16;reset();sync();mon=EpochMonitor(True);mon.start();t=time.perf_counter()
    for j in range(0,N,bs):
        if j%(bs*20)==0:
            h=hardware()
            while h.get("temperature_c",0)>84:time.sleep(10);h=hardware()   # cooldown, never alters limits
        x=images(d,d.id.iloc[j:j+bs],b["res"]) if cond=="identity" else cond_images(d,d.id.iloc[j:j+bs],b["res"],cond)
        for v in range(4):
            xx=torch.rot90(x,v,(-2,-1)).to(DEVICE)
            if prec=="fp32":g,tk=forward(name,m,xx)
            else:
                with torch.autocast("cuda",dtype=torch.float16 if prec.startswith("fp16") else torch.bfloat16):g,tk=forward(name,m,xx)
            G[j:j+len(x),v]=g.cpu().numpy()
            if T is not None:T[j:j+len(x),v]=tk.cpu().numpy().astype(np.float16)
    sync();secs=time.perf_counter()-t;h=hardware();h.update(mon.finish())
    G.flush();del G;os.replace(out/"globals.npy.tmp",out/"globals.npy")
    if T is not None:T.flush();del T;os.replace(out/"tokens.npy.tmp",out/"tokens.npy")
    g=np.load(out/"globals.npy",mmap_mode="r");assert np.isfinite(g).all()
    d[["id","label","fold","group"]].to_csv(out/"ids.csv",index=False)
    meta.update(backbone=name,resolution=b["res"],precision=prec,views=[0,90,180,270],layers_1based=[l+1 for l in LAYERS],globals_layout="[cls6,cls9,cls12,mean6,mean9,mean12], final LayerNorm applied",
        tokens_layout="[final CLS, 8x8 grid of 2x2-avg-pooled final-norm patch tokens row-major]" if b["tokens"] else None,seconds=secs,images_per_second=4*N/secs,hardware=h,
        strict_sha256=sha(STRICT),ids_sha256=sha(out/"ids.csv"),globals_sha256=sha(out/"globals.npy"),tokens_sha256=sha(out/"tokens.npy") if tokens else None,condition=cond,condition_source=COND_SOURCE if cond!="identity" else None,source_sha256=sha(Path(__file__)),git_revision=git("rev-parse","HEAD"),
        scope="strict development IDs only (folds 1-4); no fold0/test images")
    atomic_json(out/"metadata.json",meta);print("EXTRACTED",name,secs,flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=["qualify","extract"]);ap.add_argument("name",choices=list(BACKBONES));ap.add_argument("--cond",default="identity",choices=["identity","mixture_A","blur_1.5"]);a=ap.parse_args()
    torch.set_num_threads(4);assert DEVICE.type=="cuda"
    qualify(a.name) if a.stage=="qualify" else extract(a.name,a.cond)
