"""HP Wave 8 heads on frozen features (strict folds 1-4 only).

Stage B probes: StandardScaler + multinomial LogisticRegression(C=1, as HP-001/HP-005) or a
small MLP, fitted inside each fold on all four C4 views of each training image; evaluation is
the C4 probability mean. Stage C recurrent heads on 65 frozen tokens (final CLS + 8x8 pooled
patches). All hyperparameters below were fixed before any Wave8 result.
"""
import os,sys
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import argparse,json,time,math
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from hp_foundation import ROOT,sha
from hp_wave5_audit import STRICT,load_strict
from hp_wave2 import atomic_json,seed_all,hardware,sync,reset
from hp_wave3 import PC,COLS,score
from hp_wave5_train import enrich
from hp_wave8_features import R8,FEAT,BACKBONES,read
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
REPRS={"cls":[2],"mean":[5],"cls_mean":[2,5],"fusion":[0,1,2,5]}   # globals layout [cls6,cls9,cls12,mean6,mean9,mean12]
MLP=dict(hidden=256,dropout=.2,lr=1e-3,wd=1e-2,epochs=60,batch=128,seed=42)
REC=dict(d=256,heads=4,mlp_ratio=2,dropout=.1,lr=5e-4,wd=.05,epochs=40,warmup=2,batch=64,clip=1.,seeds=[42,43,44])
VARIANTS={"R0":dict(loops=0,independent=False),"R1":dict(loops=1,independent=False),"R2":dict(loops=2,independent=False),"R3":dict(loops=3,independent=False),
          "I3":dict(loops=3,independent=True),"R3mix":dict(loops=3,independent=False,mix=True)}
def check_ids(name,d):
    m=read(FEAT/name/"metadata.json");ids=pd.read_csv(FEAT/name/"ids.csv");assert sha(FEAT/name/"ids.csv")==m["ids_sha256"] and ids.id.equals(d.id) and m["strict_sha256"]==sha(STRICT);return m
def save(out,d,p,extra):
    out.mkdir(parents=True,exist_ok=True);assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-4)
    f=d[COLS].reset_index(drop=True).copy();f[PC]=p;f.to_csv(out/"probabilities.csv",index=False)
    s=enrich(score(d,p));s.update(extra);s["probabilities_sha256"]=sha(out/"probabilities.csv");atomic_json(out/"metrics.json",s);return s
# ------------------------------------------------------------------ Stage B
def probe(name,rep,clf,fold):
    d=load_strict();meta=check_ids(name,d);out=R8/"probes"/f"{name}_{rep}_{clf}"/f"fold{fold}"
    if (out/"metrics.json").exists():return read(out/"metrics.json")
    G=np.load(FEAT/name/"globals.npy",mmap_mode="r");X=np.asarray(G[:,:,REPRS[rep]]).reshape(len(d),4,-1)
    tr=np.flatnonzero(d.fold.ne(fold));va=np.flatnonzero(d.fold.eq(fold));assert set(d.group.iloc[tr]).isdisjoint(d.group.iloc[va])
    y=d.label.to_numpy();xt=X[tr].reshape(-1,X.shape[-1]);yt=np.repeat(y[tr],4);t=time.perf_counter()
    sc=StandardScaler().fit(xt);xt=sc.transform(xt);xv=sc.transform(X[va].reshape(-1,X.shape[-1]))
    if clf=="logreg":
        m=LogisticRegression(C=1,max_iter=3000,random_state=42).fit(xt,yt);pv=m.predict_proba(xv);predict=lambda z:m.predict_proba(z)
    else:
        seed_all(MLP["seed"]);net=nn.Sequential(nn.Linear(xt.shape[1],MLP["hidden"]),nn.GELU(),nn.Dropout(MLP["dropout"]),nn.Linear(MLP["hidden"],10))
        opt=torch.optim.AdamW(net.parameters(),lr=MLP["lr"],weight_decay=MLP["wd"]);a=torch.tensor(xt,dtype=torch.float32);b=torch.tensor(yt);g=torch.Generator().manual_seed(MLP["seed"])
        steps=MLP["epochs"]*math.ceil(len(a)/MLP["batch"]);sch=torch.optim.lr_scheduler.OneCycleLR(opt,MLP["lr"],total_steps=steps,pct_start=.1)
        for ep in range(MLP["epochs"]):
            net.train();perm=torch.randperm(len(a),generator=g)
            for j in range(0,len(a),MLP["batch"]):
                ii=perm[j:j+MLP["batch"]];loss=F.cross_entropy(net(a[ii]),b[ii]);opt.zero_grad();loss.backward();opt.step();sch.step()
        net.eval()
        predict=lambda z:net(torch.tensor(z,dtype=torch.float32)).softmax(-1).detach().numpy()
        with torch.no_grad():pv=predict(xv)
    p=pv.reshape(len(va),4,10).mean(1);secs=time.perf_counter()-t
    conds(name,lambda Z:predict(sc.transform(np.asarray(Z[va][:,:,REPRS[rep]]).reshape(len(va)*4,-1))).reshape(len(va),4,10).mean(1),out,d.iloc[va],"globals")
    return save(out,d.iloc[va],p,dict(backbone=name,rep=rep,classifier=clf,fold=fold,train_count=len(tr),features=int(X.shape[-1]),fit_seconds=secs,feature_sha256=meta["globals_sha256"],config=MLP if clf=="mlp" else dict(C=1,scaler="standard",views="all four C4 views as samples")))
CONDS=("mixture_A","blur_1.5")
def conds(name,fn,out,dv,kind):
    """Evaluate a fitted head on corrupted features of the same evaluation images (if extracted)."""
    for c in CONDS:
        f=FEAT/f"{name}__{c}"
        if not (f/"metadata.json").exists() or (kind=="tokens" and read(f/"metadata.json").get("tokens_sha256") is None):continue
        Z=np.load(f/f"{kind}.npy",mmap_mode="r");p=fn(Z);out.mkdir(parents=True,exist_ok=True)
        q=dv[COLS].reset_index(drop=True).copy();q[PC]=p;q.to_csv(out/f"cond_{c}.csv",index=False)
# ------------------------------------------------------------------ Stage C
class Block(nn.Module):
    def __init__(s,d,h,r,p):
        super().__init__();s.n1=nn.LayerNorm(d);s.attn=nn.MultiheadAttention(d,h,dropout=p,batch_first=True);s.n2=nn.LayerNorm(d)
        s.mlp=nn.Sequential(nn.Linear(d,r*d),nn.GELU(),nn.Dropout(p),nn.Linear(r*d,d));s.drop=nn.Dropout(p)
    def forward(s,x):
        h=s.n1(x);x=x+s.drop(s.attn(h,h,h,need_weights=False)[0]);return x+s.drop(s.mlp(s.n2(x)))
class RecurrentHead(nn.Module):
    """frozen tokens -> LN -> Linear(D,d) + learned position -> [shared or independent pre-LN blocks] -> LN -> [CLS, mean patch] -> classifier."""
    def __init__(s,D,v):
        super().__init__();c=REC;d=c["d"];s.v=v
        s.inp=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,d));s.pos=nn.Parameter(torch.randn(1,65,d)*.02)
        n=0 if v["loops"]==0 else (v["loops"] if v["independent"] else 1)
        s.blocks=nn.ModuleList([Block(d,c["heads"],c["mlp_ratio"],c["dropout"]) for _ in range(n)])
        s.mix=nn.Parameter(torch.zeros(v["loops"])) if v.get("mix") else None
        s.norm=nn.LayerNorm(d)
        s.head=nn.Sequential(nn.Dropout(c["dropout"]),nn.Linear(2*d,10)) if v["loops"] else nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Dropout(c["dropout"]),nn.Linear(d,10))
    def forward(s,t):
        x=s.inp(t)+s.pos;outs=[]
        for i in range(s.v["loops"]):
            x=s.blocks[i if s.v["independent"] else 0](x);outs.append(x)
        if s.mix is not None:x=(torch.stack(outs,0)*s.mix.softmax(0)[:,None,None,None]).sum(0)
        x=s.norm(x);return s.head(torch.cat([x[:,0],x[:,1:].mean(1)],1))
def subsample(d,tr,fraction,fold):
    """Class-stratified safety-group subsample of the training families (fixed before results)."""
    if fraction==1:return tr
    rng=np.random.default_rng(20261128+fold);keep=[]
    sub=d.iloc[tr];groups=sub.groupby("group").label.first()
    for k,gs in groups.groupby(groups):
        g=np.sort(gs.index.to_numpy().copy());rng.shuffle(g);keep.extend(g[:max(1,int(round(len(g)*fraction)))])
    m=sub.group.isin(set(keep)).to_numpy();return tr[m]
def recurrent(name,variant,fold,fraction=1.):
    d=load_strict();meta=check_ids(name,d);tag=f"{name}_{variant}"+("" if fraction==1 else f"_frac{int(fraction*100)}")
    out=R8/"recurrent"/tag/f"fold{fold}"
    if (out/"metrics.json").exists():return read(out/"metrics.json")
    T=torch.from_numpy(np.load(FEAT/name/"tokens.npy",mmap_mode="r")[:]);D=T.shape[-1]
    tr=np.flatnonzero(d.fold.ne(fold));va=np.flatnonzero(d.fold.eq(fold));assert set(d.group.iloc[tr]).isdisjoint(d.group.iloc[va]);tr=subsample(d,tr,fraction,fold)
    Ttr=T[tr].to(DEVICE);Tva=T[va].to(DEVICE);y=torch.from_numpy(d.label.to_numpy()[tr]).long().to(DEVICE);v=VARIANTS[variant];c=REC;probs=[];rows=[];cond_probs=[]
    for seed in c["seeds"]:
        seed_all(seed);net=RecurrentHead(D,v).to(DEVICE);params=[p for p in net.parameters()]
        decay=[p for n,p in net.named_parameters() if p.ndim>1 and "pos" not in n];nodecay=[p for n,p in net.named_parameters() if not (p.ndim>1 and "pos" not in n)]
        opt=torch.optim.AdamW([{"params":decay,"weight_decay":c["wd"]},{"params":nodecay,"weight_decay":0.}],lr=c["lr"])
        per=math.ceil(len(tr)/c["batch"]);total=c["epochs"]*per;warm=c["warmup"]*per
        sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:(s+1)/warm if s<warm else .5*(1+math.cos(math.pi*(s-warm)/max(1,total-warm))))
        reset();sync();t=time.perf_counter();rng=np.random.default_rng(seed+1000*fold)
        for ep in range(c["epochs"]):
            net.train();order=rng.permutation(len(tr));views=rng.integers(0,4,len(tr))
            for j in range(0,len(tr),c["batch"]):
                ii=order[j:j+c["batch"]];x=Ttr[ii,views[ii]].float();loss=F.cross_entropy(net(x),y[ii])
                opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),c["clip"]);opt.step();sch.step()
        sync();secs=time.perf_counter()-t;net.eval()
        with torch.inference_mode():
            p=torch.stack([torch.cat([net(Tva[j:j+256,k].float()).softmax(-1) for j in range(0,len(va),256)]) for k in range(4)]).mean(0).cpu().numpy()
        cp={}
        for cond in CONDS:   # (renamed: previously shadowed the REC config `c`, crashing seed 2)
            f=FEAT/f"{name}__{cond}"
            if (f/"metadata.json").exists() and read(f/"metadata.json").get("tokens_sha256"):
                Z=torch.from_numpy(np.asarray(np.load(f/"tokens.npy",mmap_mode="r")[va])).to(DEVICE)
                with torch.inference_mode():cp[cond]=torch.stack([torch.cat([net(Z[j:j+256,k].float()).softmax(-1) for j in range(0,len(va),256)]) for k in range(4)]).mean(0).cpu().numpy()
                del Z
        cond_probs.append(cp)
        probs.append(p);rows.append(dict(seed=seed,weighted_f1=score(d.iloc[va],p)["weighted_f1"],train_seconds=secs,final_loss=float(loss),hardware=hardware(),mix=net.mix.softmax(0).tolist() if net.mix is not None else None))
    pm=np.mean(probs,0);out.mkdir(parents=True,exist_ok=True);np.save(out/"per_seed_probabilities.npy",np.stack(probs))
    for k in (cond_probs[0] if cond_probs else {}):
        q=d.iloc[va][COLS].reset_index(drop=True).copy();q[PC]=np.mean([cp[k] for cp in cond_probs],0);q.to_csv(out/f"cond_{k}.csv",index=False)
    nparam=sum(p.numel() for p in RecurrentHead(D,v).parameters());blocks_exec=v["loops"]
    return save(out,d.iloc[va],pm,dict(backbone=name,variant=variant,fold=fold,fraction=fraction,train_count=len(tr),train_groups=int(d.group.iloc[tr].nunique()),distinct_trainable_parameters=nparam,
        block_applications_per_forward=blocks_exec,per_seed=rows,seed_ensemble="mean of seeds "+str(c["seeds"]),config=c,feature_sha256=meta["tokens_sha256"],train_seconds_total=sum(r["train_seconds"] for r in rows)))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=["probe","recurrent"]);ap.add_argument("name");ap.add_argument("what");ap.add_argument("--clf",default="logreg");ap.add_argument("--folds",default="4");ap.add_argument("--fraction",type=float,default=1.)
    a=ap.parse_args();torch.set_num_threads(4)
    for f in [int(x) for x in a.folds.split(",")]:
        r=probe(a.name,a.what,a.clf,f) if a.stage=="probe" else recurrent(a.name,a.what,f,a.fraction)
        print("DONE",a.stage,a.name,a.what,a.clf,f,round(r["weighted_f1"],4),round(r["macro_f1"],4),flush=True)
