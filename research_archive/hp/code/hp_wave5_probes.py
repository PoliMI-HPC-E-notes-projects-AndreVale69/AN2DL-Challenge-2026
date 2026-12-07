"""Strict fold-4 frozen-feature screening; compact pinned DINOv2 banks only."""
import json, time,sys
import numpy as np,pandas as pd,torch
from torch import nn
from hp_wave5_audit import W5,W2,load_strict,cache_info,STRICT
from hp_foundation import sha
from hp_wave2 import RadialPool,atomic_json,seed_all,WEIGHT_HASH,PIN
from hp_wave3 import save,PC
from hp_wave2_summary import paired
OUT=W5/"probes"
def features(kind,d):
    c=W2/f"prefix_{kind}_224_c4";m=json.loads((c/"metadata.json").read_text())
    f=c/"rotation_embeddings.npz";assert sha(f)==m["compact_sha256"] and m["checkpoint_sha256"]==WEIGHT_HASH[kind] and m["revision"]==PIN and m["views"]==[0,90,180,270]
    z=np.load(f,allow_pickle=False);ix=pd.Index(z["ids"]).get_indexer(d.id);assert (ix>=0).all()
    assert np.array_equal(z["labels"][ix],d.label) and np.array_equal(z["fold"][ix],d.fold)
    return z["cls_views"][ix],z["radial_views"][ix],m["compact_sha256"]
def run(name,z,d,identity):
    out=OUT/name;out.mkdir();seed_all(42);t=time.perf_counter();tr=np.flatnonzero(d.fold.ne(4));va=np.flatnonzero(d.fold.eq(4));dim=z.shape[-1]
    model=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,10));opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=24)
    hist=[];updates=0
    for ep in range(24):
        rng=np.random.default_rng(42+ep+1000);ii=rng.permutation(tr);v=rng.integers(0,4,len(ii));model.train();losses=0.
        for j in range(0,len(ii),64):
            k=ii[j:j+64];xx=torch.from_numpy(z[k,v[j:j+64]]);yy=torch.from_numpy(d.label.to_numpy()[k]);opt.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(model(xx),yy);loss.backward();opt.step();updates+=1;losses+=float(loss.detach())*len(k)
        hist.append(losses/len(tr));sch.step()
    model.eval()
    with torch.inference_mode():p=model(torch.from_numpy(z[va].reshape(-1,dim))).softmax(-1).reshape(len(va),4,10).mean(1).numpy()
    q=save(out,d.iloc[va],p,dict(experiment=name,representation=identity,seed=42,epochs=24,batch=64,train_count=len(tr),val_count=len(va),exposures=24*len(tr),updates=updates,trainable_parameters=sum(x.numel() for x in model.parameters()),seconds=time.perf_counter()-t,strict_manifest_sha256=sha(STRICT)))
    atomic_json(out/"history.json",hist);torch.save(model.state_dict(),out/"head.pt");print("PROBE",name,q["weighted_f1"],q["macro_f1"],flush=True);return q
def main():
    torch.set_num_threads(4);d=load_strict();OUT.mkdir();bc,br,bh=features("base",d);sc,sr,sh=features("small",d)
    # Extract annular means from verified intermediate block-8 tokens. No new image decode.
    path,m,ids,p=cache_info(4);ix=pd.Index(ids.id).get_indexer(d.id);assert (ix>=0).all();pool=RadialPool();out=[]
    for j in range(0,len(ix),32):
        a=torch.from_numpy(np.array(p[ix[j:j+32]],copy=True)).reshape(-1,257,768)
        with torch.inference_mode():out.append(pool(a[:,1:]).reshape(-1,4,2304).numpy())
    ir=np.concatenate(out);assert ir.shape==(2104,4,2304)
    arms=[("base_cls",bc,bh),("base_radial",br,bh),("base_cls_radial",np.concatenate([bc,br],-1),bh),("small_cls_radial",np.concatenate([sc,sr],-1),sh),("base_cls_radial_intermediate8",np.concatenate([bc,br,ir],-1),[bh,m["prefix_sha256"]])]
    scores=[]
    for n,z,h in arms:scores.append(run(n,z,d,h))
    summarize(d)
def summarize(d):
    scores=[json.loads((OUT/n/"metrics.json").read_text()) for n in ["base_cls","base_radial","base_cls_radial","small_cls_radial","base_cls_radial_intermediate8"]]
    ref=pd.read_csv(OUT/"base_cls/probabilities.csv");ref["prediction"]=ref[PC].to_numpy().argmax(1);summary=[]
    for s in scores:
        a=pd.read_csv(OUT/s["experiment"]/"probabilities.csv");a["prediction"]=a[PC].to_numpy().argmax(1);ci=paired(a,ref,d.set_index("id"))
        summary.append({k:s[k] for k in ["experiment","weighted_f1","macro_f1","nll","ece15","trainable_parameters","seconds","exposures","updates"]}|{"paired_vs_cls":ci})
    # Spatial adaptation is a hypothesis only; use final-layer CLS+radial if its probe exceeds CLS by .01.
    b={s["experiment"]:s for s in summary};gate=b["base_cls_radial"]["weighted_f1"]>=b["base_cls"]["weighted_f1"]+.01 and b["base_cls_radial"]["macro_f1"]>=b["base_cls"]["macro_f1"]
    atomic_json(OUT/"summary.json",dict(results=summary,spatial_gate=bool(gate),rule="base final CLS+radial must gain >=0.01 weighted and nondecreasing macro vs base CLS; independent HP4 fine-tuning screen then required",alternative_backbone_scope="Existing pinned general-purpose DINOv2-S vs B. Other foundation families deferred pending current eligibility and budget; no download.",intermediate_note="Block-8 annular means concatenated with final CLS/radial; probe only."));print("PROBES COMPLETE",gate,flush=True)
if __name__=="__main__":
    if "--summarize-existing" in sys.argv:summarize(load_strict())
    else:main()
