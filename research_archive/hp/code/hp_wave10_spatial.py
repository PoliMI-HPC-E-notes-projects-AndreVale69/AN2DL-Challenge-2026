"""Wave10 serial controller. Fold-specific HP6 spatial representations, frozen
screening, prototype and conditional adaptation. No final/test/locked-fold data.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import sys,time,json,hashlib,shutil,fcntl,traceback,math,subprocess,gc,argparse
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
from PIL import Image,ImageDraw
from hp_foundation import ROOT,OUT,sha,git,load_image
from hp_wave5_audit import W5,STRICT,load_strict,cache_info
from hp_wave5_train import new,SPECS,QVLoRA,enrich
from hp_wave2 import DEVICE,backbone,prefix,seed_all,reset,sync,hardware,atomic_json
from hp_wave2_train import tensor_batch,torch_atomic,EpochMonitor,frozen_digest
from hp_wave3 import PC,COLS,score,aggregate
from hp_wave6_analysis import draws,boot,ci,rescue
from hp_wave6_audit import checked
from hp_wave9_spatial import external,raw as read_raw,render as render9,transform as transform9,R as W9
from hp_wave6_train import render as render6
from hp_wave10_heads import Head,ARMS,SPATIAL,objective,features,correctness
R=OUT/"wave10_dinov2_spatial_morphology_20261128";S=ROOT/"src/hp_wave10_spatial.py";HS=ROOT/"src/hp_wave10_heads.py"
BASE=OUT/"wave8_new_foundation_recurrence_20261127/features/dinov2_vitb14"
W8=BASE.parent.parent
REG=R/"experiment_registry.json";PROT=R/"protocol.json";STATUS=R/"status.json"
FOLDS=(1,2,3,4);PARTNERS=("shared","resgc4_N0","resgc4_N2")
CONDS=["identity","mixture_A","blur_0.7","blur_1.5","perm_RBG","perm_GRB","perm_GBR","perm_BRG","perm_BGR","noise_8","gain_0.6","gain_1.5","rotation45"]
COMMON=set(["identity","mixture_A","blur_0.7","blur_1.5","perm_RBG"])
GATES=dict(gain=.003,macro_drop=.01,focus_f1_drop=.05,recall_drop=.10,secondary_drop=.005,mixed_drop=.01,corruption_mean_drop=.015,class0_gain=.05,standalone_drop=.005)
SEED=42;EPOCHS=20;BATCH=32;MICRO=16;MIN_FREE=6*2**30
def j(p):return json.loads(Path(p).read_text())
def dump(p,v):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);atomic_json(p,v)
def status(stage,**kw):dump(STATUS,dict(stage=stage,at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),**kw))
def reg(name,state,**kw):
    d=j(REG) if REG.exists() else {};d[name]=dict(state=state,at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),**kw);dump(REG,d)
def guard(extra=0,thermal=True):
    if time.time()>=j(PROT)["deadline_epoch"]:raise RuntimeError("BUDGET_STOP: time")
    if shutil.disk_usage(R).free<MIN_FREE+extra:raise RuntimeError("BUDGET_STOP: disk reserve")
    h=hardware()
    if thermal and h.get("temperature_c",0)>=90:raise RuntimeError("BUDGET_STOP: thermal >=90C")
    return h
def cool():
    for _ in range(24):
        h=guard()
        if h.get("temperature_c",0)<=84:return
        time.sleep(10)
    raise RuntimeError("BUDGET_STOP: cannot cool")
def prior_prob(d,c):
    fs=sorted(d.fold.unique());parts=[]
    for f in fs:
        v=d[d.fold.eq(f)].reset_index(drop=True)
        if c=="identity":p=W5/"train/six_block"/f"fold{f}"/"probabilities.csv"
        elif c in COMMON:p=W9/"inference/224"/f"fold{f}"/f"{c}.csv"
        else:p=R/"reference_bench"/f"fold{f}"/f"{c}.csv"
        q=v[COLS].copy();q[PC]=checked(p,v);parts.append(q)
    return pd.concat(parts).set_index("id").loc[d.id,PC].to_numpy(np.float32)
def prob_write(p,d,a):
    assert a.shape==(len(d),10) and np.isfinite(a).all() and (a>=0).all() and np.allclose(a.sum(1),1,atol=1e-5)
    q=d[COLS].copy();q[PC]=a;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(".tmp.csv");q.to_csv(tmp,index=False);tmp.replace(p)
def audit():
    d=load_strict();assert sha(STRICT)=="2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8" and sorted(d.label.unique())==list(range(10))
    refs={}
    for f in FOLDS:
        p=W5/"train/six_block"/f"fold{f}";tr=d[d.fold.ne(f)].reset_index(drop=True);va=d[d.fold.eq(f)].reset_index(drop=True)
        assert pd.read_csv(p/"training_membership.csv").equals(tr) and pd.read_csv(p/"evaluation_membership.csv").equals(va)
        c=j(p/"config.json");m=j(p/"metrics.json");assert c["strict_manifest_sha256"]==sha(STRICT) and c["seed"]==42 and c["epochs"]==20 and c["spec"]==SPECS["six_block"]
        assert sha(p/"final.pt")==m["checkpoint_sha256"];refs[str(f)]={n:sha(p/n) for n in ["final.pt","config.json","probabilities.csv","training_membership.csv","evaluation_membership.csv"]}
        for cond in COMMON-{"identity"}:
            q=W9/"inference/224"/f"fold{f}";a=j(q/f"{cond}.json");assert sha(q/f"{cond}.csv")==a["sha256"] and a["checkpoint_sha256"]==m["checkpoint_sha256"]
    m=j(BASE/"metadata.json");assert m["strict_sha256"]==sha(STRICT) and m["precision"]=="fp32" and m["views"]==[0,90,180,270] and m["layers_1based"]==[6,9,12]
    for n,k in [("globals.npy","globals_sha256"),("tokens.npy","tokens_sha256"),("ids.csv","ids_sha256")]:assert sha(BASE/n)==m[k],n
    assert pd.read_csv(BASE/"ids.csv").equals(d[COLS])
    assert np.load(BASE/"globals.npy",mmap_mode="r").shape==(len(d),4,6,768) and np.load(BASE/"tokens.npy",mmap_mode="r").shape==(len(d),4,65,768)
    for n,h in j(W9/"external/receipt.json").items():assert sha(W9/"external"/n)==h
    for n,h in j(R/"handoffs/SHA.json").items():assert sha(R/"handoffs"/n)==h
    a=prior_prob(d,"identity");b={p:float(score(d,.5*(a+external(d,"identity",p)))["weighted_f1"]) for p in PARTNERS}
    assert abs(score(d,a)["weighted_f1"]-.816130865353136)<1e-10 and abs(b["shared"]-.8243569102481861)<1e-10 and abs(b["resgc4_N2"]-.8283972822785166)<1e-10
    reports=[W5/"research_report.md",OUT/"wave6_robust_foundation_20261127/REPORT.md",OUT/"wave7_seed_diversity_20261127/REPORT.md",W8/"REPORT.md",W9/"REPORT.md",ROOT/"src/HP6_TRAINING_DIAGNOSTICS.md"]
    path,meta,ids,arr=cache_info(6);assert sha(path/"prefix.npy")==meta["prefix_sha256"]
    dump(R/"audit.json",dict(strict_sha256=sha(STRICT),images=len(d),groups=int(d.group.nunique()),classes=list(range(10)),folds=d.groupby("fold").size().to_dict(),reference=refs,reference_weighted_f1=score(d,a)["weighted_f1"],fixed_blends=b,prior_reports={str(p):sha(p) for p in reports},wave8_cache_sha256=sha(BASE/"metadata.json"),prefix_sha256=meta["prefix_sha256"],handoff_sha256=sha(R/"handoffs/SHA.json"),free_bytes=shutil.disk_usage(R).free,source_revision=git("rev-parse","HEAD"),scope="approved strict development training complements only; no final/test/locked-fold scoring"))
def protocol(hours):
    if PROT.exists():
        p=j(PROT);assert p["sources"]=={S.name:sha(S),HS.name:sha(HS)} and p["strict_sha256"]==sha(STRICT);return p
    assert 0<hours<=12
    p=dict(id="HP-W10-v1",strict_sha256=sha(STRICT),sources={S.name:sha(S),HS.name:sha(HS)},seed=SEED,epochs=EPOCHS,batch=BATCH,micro=MICRO,head_lr=.001,weight_decay=.01,warmup_epochs=2,optimizer="AdamW",views="matched Wave5 deterministic random C4 train / probability mean eval",feature_layout="CLS6,9,12 and exact patch means; final 8x8 grid of 2x2 mean pooled patch tokens, no CLS in grid; FP32 globals, FP16 stored local features cast to FP32 for head; no FP16 backbone computation",arms=ARMS,prototype_aggregation="class logmeanexp over K logits, then 10-class softmax; matched2/4 width controls",auxiliary="gated plus 0.2 same-label auxiliary CE from multiscale neighbor differences and asymmetry; no additional labels",gates=GATES,primary_routes=["0.5 candidate + 0.5 ResGC4 N2","0.4 HP6 + 0.4 ResGC4 N2 + 0.2 candidate"],secondary="same fixed routes with Shared C4 and ResGC4 N0; no learned weights",screen="fold4; prefer route with largest primary gain; freeze route before confirmation; pass if gain >=.003 or focus class0 F1 >=+.05 and primary delta >=0 and standalone drop <=.005; macro/focus/minority/secondary guards. Robustness gate mixed and mean corruption standalone selected-route comparisons. Max two passing head candidates, one best spatial and one other, fixed rank delta; complete pooled confirmation requires positive gain on >=2 of folds1-3, >=.003 pooled or class criterion, plus robustness. Practical gates not equivalence tests.",adaptation_entry="if spatial head passes clean screen OR beats frozen adapted CLS refit by >=.005 with HP6 clean deficit <=.03 and best fixed primary delta >=-.003, screen one spatial head, last2, rank8 QV last2, residual width32 last2, last2 LLRD .7. Each starts original fold-specific HP6 weights + identical random head; 20 matched epochs; frozen head is matched continuation control. No depth expansion, no repeat SupCon.",adapter_lr=.0003,backbone_lr=.00003,llrd=.7,conditions=CONDS,bootstrap={"groups":"strict safety groups stratified by fold","reps":2000,"seed":20261127},hours=hours,deadline_epoch=time.time()+hours*3600,min_free_bytes=MIN_FREE,thermal_stop=90,cooldown=84,max_new_cache_bytes_per_fold=1000000000,retain="all historical files and all new completed scientific artifacts; no destructive cleanup; only compact state of trainable tensors, epoch resume checkpoint, no duplicated frozen backbone; reserve capacity for atomic writes",scope="development only. no fold0/test/final fit/leaderboard selection/upload/commit/push. 0.8371 team-reported context only.")
    dump(PROT,p);(R/"PROTOCOL.md").write_text("# Frozen Wave 10 protocol\n\n"+json.dumps(p,indent=2)+"\n")
    (R/"ARCHITECTURES.md").write_text("""# Spatial and morphology heads\n\nReuses validated Wave 8 generic DINOv2 cache; new frozen HP6 fold-specific representations from original block-6 prefix cache. Block 6,9,12 normalized CLS and exact patch mean. Final 8x8 grid of local 2x2 means; learned query attention over these **regions**, not raw 256 patches. No claim of full-resolution patch attention.\n\nCLS, mean, CLS+mean, six-vector concatenation, regularized MLP, shared 64d projection with learned softmax layer weights, query pooling, CLS/query fusion, gated CLS/local fusion. Two/four prototype logmeanexp with near-matched MLP parameter counts. Gated+aux uses adjacent-region differences, multiscale residual and 180° asymmetry; auxiliary supervised CE with same labels, no physical pitch-angle targets.\n\nConditional adaptation: final two blocks, rank-8 Q/V LoRA, width-32 zero-output residual adapters, LLRD last two blocks. Original HP6 weights immutable; same fold-safe starting checkpoint, head initialization, optimizer schedule and exposures. Conditional robust bench uses native corruptions, C4 probability averaging and an explicitly defined additional 45° rotation.\n""")
    return p
def arch(f=None):
    if f is None:
        m,meta=backbone("base");return m.to(DEVICE).eval(),None,meta["checkpoint_sha256"]
    q=W5/"train/six_block"/f"fold{f}";n,meta=new(SPECS["six_block"]);ck=torch.load(q/"final.pt",map_location="cpu",weights_only=True);assert ck["epoch"]==20;n.restore(ck["state"]);n.eval().requires_grad_(False);return n.model,n.head,j(q/"metrics.json")["checkpoint_sha256"]
def from_prefix(m,z,adapters=None):
    zs=[z]
    for i in range(6,12):
        z=m.blocks[i](z)
        if adapters is not None and str(i) in adapters:z=z+adapters[str(i)](z)
        if i in (8,11):zs.append(z)
    return features(zs,m.norm)
def generic_forward(m,x):
    z=m.prepare_tokens_with_masks(x);zs=[]
    for i,b in enumerate(m.blocks):
        z=b(z)
        if i in (5,8,11):zs.append(z)
    return features(zs,m.norm)
def qualify():
    out=R/"qualification";out.mkdir(exist_ok=True)
    d=load_strict();r=correctness();seed_all(42);m,_,_=arch();x=torch.stack([load_image(i,224) for i in d.id.iloc[:8]]).to(DEVICE)
    reset();sync();t=time.perf_counter()
    with torch.inference_mode():
        g,u=generic_forward(m,x);full=m.forward_features(x)["x_norm_clstoken"];assert torch.allclose(g[:,2],full,atol=2e-5,rtol=2e-5)
        gg=np.load(BASE/"globals.npy",mmap_mode="r")[:8,0];tt=np.load(BASE/"tokens.npy",mmap_mode="r")[:8,0,1:].astype(np.float32)
        eg=float(abs(g.cpu().numpy()-gg).max());et=float(abs(u.cpu().numpy()-tt).max());assert np.allclose(g.cpu().numpy(),gg,atol=3e-5,rtol=3e-5) and np.allclose(u.cpu().numpy(),tt,atol=.008,rtol=.002)
        err=float((u-u.half().float()).abs().max());hh=Head("gated").to(DEVICE).eval();p=hh(g,u)[0].softmax(1);pq=hh(g,u.half().float())[0].softmax(1);qerr=float((p-pq).abs().max());assert qerr<.002
    sync();h=hardware();dump(out/"correctness.json",dict(parameters=r,base_global_replay_max_abs=eg,base_region_replay_max_abs=et,final_cls_error=float((g[:,2]-full).abs().max()),fp16_storage_max_abs=err,head_probability_quantization_error=qerr,seconds=time.perf_counter()-t,hardware=h,prototype_and_gradient_tests=True))
    print("QUALIFIED",r,"global replay",eg,"regional replay",et,"head quant",qerr,flush=True)
def cache_path(domain,f):
    return BASE if domain=="generic" else R/"features"/f"hp6_fold{f}"
def extract(f):
    d=load_strict();out=cache_path("hp6",f);out.mkdir(parents=True,exist_ok=True)
    if (out/"metadata.json").exists():
        m=j(out/"metadata.json");assert all(sha(out/n)==h for n,h in m["files"].items());return
    guard(extra=1000000000);m,head,ck=arch(f);path,meta,ids,p=cache_info(6);assert meta["prefix_sha256"]==j(R/"audit.json")["prefix_sha256"];ix=pd.Index(ids.id).get_indexer(d.id);assert (ix>=0).all()
    shapeG=(len(d),4,6,768);shapeT=(len(d),4,64,768);cfg=dict(fold=f,checkpoint_sha256=ck,prefix_sha256=meta["prefix_sha256"],strict_sha256=sha(STRICT),shapeG=list(shapeG),shapeT=list(shapeT),dtypeG="float32",dtypeT="float16",layers=[6,9,12],source_sha256=sha(S))
    progress=out/"progress.json"
    if progress.exists():
        a=j(progress);assert a["config"]==cfg;start=a["completed"];elapsed=a["seconds"]
        G=np.lib.format.open_memmap(out/"globals.npy",mode="r+");T=np.lib.format.open_memmap(out/"tokens.npy",mode="r+")
    else:
        start=0;elapsed=0.;G=np.lib.format.open_memmap(out/"globals.npy",mode="w+",dtype=np.float32,shape=shapeG);T=np.lib.format.open_memmap(out/"tokens.npy",mode="w+",dtype=np.float16,shape=shapeT)
        d[COLS].to_csv(out/"ids.csv",index=False);dump(progress,dict(config=cfg,completed=0,seconds=0.))
    reset();sync();t=time.perf_counter();temps=[];delta=0.
    with torch.inference_mode():
        for k in range(start,len(d),16):
            if k%160==0:cool();temps.append(guard()["temperature_c"])
            ii=np.arange(k,min(k+16,len(d)));vv=[]
            for v in range(4):
                z=tensor_batch(p,ix[ii],np.full(len(ii),v),DEVICE);g,tok=from_prefix(m,z);G[ii,v]=g.cpu().numpy();T[ii,v]=tok.half().cpu().numpy();delta=max(delta,float((tok-tok.half().float()).abs().max()))
            if k%160==0 or ii[-1]==len(d)-1:
                G.flush();T.flush();dump(progress,dict(config=cfg,completed=int(ii[-1]+1),seconds=elapsed+time.perf_counter()-t))
    sync();secs=elapsed+time.perf_counter()-t;G.flush();T.flush()
    va=np.flatnonzero(d.fold.eq(f));lg=[]
    with torch.inference_mode():
        for k in range(0,len(va),64):
            q=va[k:k+64];x=torch.from_numpy(np.array(G[q,:,2,:])).to(DEVICE);lg.append(head(x).cpu().numpy())
    pred=aggregate(np.concatenate(lg),"prob");old=prior_prob(d.iloc[va].reset_index(drop=True),"identity");err=float(np.abs(pred-old).max());assert np.allclose(pred,old,atol=2e-5,rtol=2e-5) and np.array_equal(pred.argmax(1),old.argmax(1)),err
    del G,T
    dump(out/"metadata.json",dict(config=cfg,files={n:sha(out/n) for n in ("globals.npy","tokens.npy","ids.csv")},seconds=secs,hardware=hardware(),observed_peak_temp=max(temps,default=0),quantization_max_abs=delta,reference_replay_max_abs=err,scope="one fold-specific HP6 checkpoint, its training complement and own held-out fold only; no cross-fold training reuse"))
    print("EXTRACT HP6",f,secs,"replay",err,flush=True)
def cached(domain,f):
    p=cache_path(domain,f);m=j(p/"metadata.json");assert pd.read_csv(p/"ids.csv").equals(load_strict()[COLS]);assert (p/"globals.npy").exists() and (p/"tokens.npy").exists()
    return np.load(p/"globals.npy",mmap_mode="r"),np.load(p/"tokens.npy",mmap_mode="r"),sha(p/"metadata.json")
def batch_features(g,t,ii,v,kind,domain):
    x=torch.from_numpy(np.ascontiguousarray(g[ii,v])).to(DEVICE)
    if kind not in SPATIAL:y=torch.empty((len(ii),1,768),device=DEVICE)
    else:
        y=t[ii,v,1:] if domain=="generic" else t[ii,v]
        y=torch.from_numpy(np.ascontiguousarray(y.astype(np.float32))).to(DEVICE)
    return x,y
def runpath(domain,kind,f,mode="frozen"):
    return R/"runs"/domain/kind/mode/f"fold{f}"
def schedule(opt,n):
    steps=math.ceil(n/BATCH);warm=2*steps;total=EPOCHS*steps
    return torch.optim.lr_scheduler.LambdaLR(opt,lambda i:(i+1)/warm if i<warm else .5*(1+math.cos(math.pi*min(1,(i-warm)/max(1,total-warm))))),steps
class Adapt(nn.Module):
    def __init__(self,kind,f,mode):
        super().__init__();self.m,old,ck=arch(f);self.ck=ck;self.mode=mode;self.head=Head(kind).to(DEVICE);self.adapters=nn.ModuleDict()
        if mode in ("last2","llrd"):
            for b in self.m.blocks[-2:]:b.requires_grad_(True)
        elif mode=="lora":
            for i in (10,11):self.m.blocks[i].attn.qkv=QVLoRA(self.m.blocks[i].attn.qkv).to(DEVICE)
        elif mode=="residual":
            for i in (10,11):
                a=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,32),nn.GELU(),nn.Linear(32,768)).to(DEVICE);nn.init.zeros_(a[-1].weight);nn.init.zeros_(a[-1].bias);self.adapters[str(i)]=a
        else:raise ValueError(mode)
    def train(self,mode=True):
        super().train(mode);self.m.eval();self.head.train(mode)
        if self.mode in ("last2","llrd"):
            for b in self.m.blocks[-2:]:b.train(mode)
        return self
    def forward(self,z):
        g,t=from_prefix(self.m,z,self.adapters);return self.head(g,t.half().float())
    def train_state(self):return {n:p.detach().cpu().clone() for n,p in self.named_parameters() if p.requires_grad}
    def restore(self,state):
        p={n:x for n,x in self.named_parameters() if x.requires_grad};assert set(p)==set(state)
        with torch.no_grad():
            for k,v in p.items():v.copy_(state[k].to(v.device))
def setup(domain,kind,f,mode,d):
    # Initialize head identically to frozen control, regardless of backbone construction RNG.
    seed_all(SEED)
    if mode=="frozen":
        m=Head(kind).to(DEVICE);g,t,digest=cached(domain,f)
        get=lambda ii,v:batch_features(g,t,ii,v,kind,domain)
        state=lambda:{n:p.detach().cpu().clone() for n,p in m.named_parameters()}
        restore=lambda s:m.load_state_dict(s,strict=True)
        forward=lambda ii,v:m(*get(ii,v))
        groups=[{"params":list(m.parameters()),"lr":.001}]
        ck=digest
    else:
        assert domain=="hp6";m=Adapt(kind,f,mode);seed_all(SEED);m.head=Head(kind).to(DEVICE);p,meta,ids,arr=cache_info(6);ix=pd.Index(ids.id).get_indexer(d.id)
        assert (ix>=0).all();forward=lambda ii,v:m(tensor_batch(arr,ix[ii],v,DEVICE))
        state=m.train_state;restore=m.restore;ck=m.ck
        groups=[{"params":list(m.head.parameters()),"lr":.001}]
        if mode=="llrd":
            groups.extend([{"params":list(m.m.blocks[10].parameters()),"lr":3e-5*.7},{"params":list(m.m.blocks[11].parameters()),"lr":3e-5}])
        else:groups.append({"params":[p for n,p in m.named_parameters() if p.requires_grad and not n.startswith("head.")],"lr":3e-5 if mode=="last2" else 3e-4})
    assert {id(p) for g in groups for p in g["params"]}=={id(p) for p in m.parameters() if p.requires_grad}
    return m,state,restore,forward,groups,ck
def fit(domain,kind,f,mode="frozen",qual=False):
    d=load_strict();tr=np.flatnonzero(d.fold.ne(f));va=np.flatnonzero(d.fold.eq(f));assert set(d.group.iloc[tr]).isdisjoint(d.group.iloc[va])
    out=(R/"qualification"/kind/mode/f"fold{f}") if qual else runpath(domain,kind,f,mode);out.mkdir(parents=True,exist_ok=True)
    if (out/"metrics.json").exists():
        a=j(out/"metrics.json")
        if not qual:assert sha(out/"final.pt")==a["checkpoint_sha256"] and sha(out/"probabilities.csv")==a["probabilities_sha256"]
        return a
    m,state,restore,forward,groups,ck=setup(domain,kind,f,mode,d);opt=torch.optim.AdamW(groups,weight_decay=.01);sch,steps=schedule(opt,len(tr));frozen=frozen_digest(m)
    n=sum(p.numel() for p in m.parameters() if p.requires_grad);guard(extra=n*16+64*2**20)
    cfg=dict(domain=domain,kind=kind,fold=f,mode=mode,seed=SEED,epochs=EPOCHS,steps=steps,effective_batch=BATCH,micro=32 if mode=="frozen" else MICRO,checkpoint_or_cache_sha256=ck,protocol_sha256=sha(PROT),strict_sha256=sha(STRICT),source_sha256=sha(S),head_source_sha256=sha(HS),parameters=n,initial_frozen_sha256=frozen,optimizer="AdamW",lr_groups=[g["lr"] for g in opt.param_groups],scope="strict fold complement; fixed 20 epochs; no validation selection")
    if (out/"config.json").exists():assert j(out/"config.json")==cfg
    else:
        dump(out/"config.json",cfg);d.iloc[tr].to_csv(out/"training_membership.csv",index=False);d.iloc[va].to_csv(out/"evaluation_membership.csv",index=False)
    hist=[];first=0;last=out/"last.pt"
    if last.exists() and not qual:
        ckpt=torch.load(last,map_location="cpu",weights_only=True);assert ckpt["config"]==cfg;restore(ckpt["state"]);opt.load_state_dict(ckpt["optimizer"]);sch.load_state_dict(ckpt["scheduler"]);hist=ckpt["history"];first=ckpt["epoch"];del ckpt
    for ep in range(first,1 if qual else EPOCHS):
        cool();guard(extra=n*12+32*2**20);seed_all(SEED+ep+1000);rng=np.random.default_rng(SEED+ep+1000);ii=rng.permutation(tr);vv=rng.integers(0,4,len(ii))
        if qual:ii=ii[:256];vv=vv[:256]
        m.train();reset();sync();mon=EpochMonitor(True);mon.start();t=time.perf_counter();ls=ce=aux=0.;seen=updates=0;micro=cfg["micro"]
        try:
            for k in range(0,len(ii),BATCH):
                if k%320==0:guard()
                b=ii[k:k+BATCH];opt.zero_grad(set_to_none=True)
                for l in range(0,len(b),micro):
                    q=b[l:l+micro];y=torch.from_numpy(d.label.to_numpy()[q]).long().to(DEVICE);p,a,_=forward(q,vv[k+l:k+l+len(q)]);cl=F.cross_entropy(p,y,reduction="sum");al=F.cross_entropy(a,y,reduction="sum") if a is not None else cl*0;loss=(cl+.2*al)/len(b);assert torch.isfinite(loss);loss.backward();ls+=float((cl+.2*al).detach());ce+=float(cl.detach());aux+=float(al.detach());seen+=len(q)
                assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
                nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.,error_if_nonfinite=True);opt.step();sch.step();updates+=1
            sync()
        finally:
            h=hardware();h.update(mon.finish())
        secs=time.perf_counter()-t;hist.append(dict(epoch=ep+1,loss=ls/seen,ce=ce/seen,aux=aux/seen,exposures=seen,updates=updates,seconds=secs,hardware=h))
        assert seen==len(ii)
        if qual:
            assert updates==8 and frozen_digest(m)==frozen
            r=dict(qualified=h["peak_reserved_mib"]<torch.cuda.get_device_properties(0).total_memory/2**20-256 and h.get("temperature_max_c",0)<90,parameters=n,projected_fold_seconds=secs/8*steps*EPOCHS,history=hist,config=cfg)
            dump(out/"metrics.json",r);return r
        torch_atomic(dict(state=state(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),epoch=ep+1,history=hist,config=cfg),last);dump(out/"history.json",hist)
        print("EPOCH",domain,kind,mode,f,ep+1,round(ls/seen,5),round(secs,2),h.get("temperature_max_c"),flush=True)
        assert h.get("temperature_max_c",0)<90,"BUDGET_STOP: thermal epoch"
    assert frozen_digest(m)==frozen
    torch_atomic(dict(state=state(),epoch=EPOCHS,config=cfg),out/"final.pt");ckpt=torch.load(out/"final.pt",map_location="cpu",weights_only=True);restore(ckpt["state"]);assert all(torch.equal(v,ckpt["state"][k]) for k,v in state().items());del ckpt
    m.eval();lg=[]
    with torch.inference_mode():
        for k in range(0,len(va),16 if mode!="frozen" else 64):
            q=va[k:k+(16 if mode!="frozen" else 64)];lg.append(np.stack([forward(q,np.full(len(q),v))[0].cpu().numpy() for v in range(4)],1))
    logits=np.concatenate(lg);p=aggregate(logits,"prob");v=d.iloc[va].reset_index(drop=True);prob_write(out/"probabilities.csv",v,p);np.savez_compressed(out/"view_logits.npz",ids=v.id.to_numpy(dtype=str),logits=logits)
    r=dict(metrics=enrich(score(v,p)),config=cfg,checkpoint_sha256=sha(out/"final.pt"),probabilities_sha256=sha(out/"probabilities.csv"),seconds=sum(x["seconds"] for x in hist),exposures=sum(x["exposures"] for x in hist),updates=sum(x["updates"] for x in hist),peak_reserved_mib=max(x["hardware"]["peak_reserved_mib"] for x in hist),peak_temperature=max(x["hardware"].get("temperature_max_c",0) for x in hist),frozen_unchanged=True,restore_exact=True)
    assert r["exposures"]==EPOCHS*len(tr) and r["updates"]==EPOCHS*steps;dump(out/"metrics.json",r);print("FIT",domain,kind,mode,f,r["metrics"]["weighted_f1"],flush=True);return r
def candidate_prob(domain,kind,mode,d,c):
    parts=[]
    for f in sorted(d.fold.unique()):
        v=d[d.fold.eq(f)].reset_index(drop=True);p=runpath(domain,kind,f,mode)/("probabilities.csv" if c=="identity" else f"bench/{c}.csv");q=v[COLS].copy();q[PC]=checked(p,v);parts.append(q)
    return pd.concat(parts).set_index("id").loc[d.id,PC].to_numpy(np.float32)
def compare(domain,kind,mode,folds,route=None,robust=False):
    d=load_strict();d=d[d.fold.isin(folds)].reset_index(drop=True);a=prior_prob(d,"identity");b=candidate_prob(domain,kind,mode,d,"identity");w=draws(d);ma=enrich(score(d,a));mb=enrich(score(d,b));ba,_=boot(d,a,w);bb,_=boot(d,b,w)
    e={}
    for partner in PARTNERS:
        x=external(d,"identity",partner);ref=.5*(a+x);e[partner]={}
        for key,p in [("replace",.5*(b+x)),("add",.4*(a+x)+.2*b)]:
            mr=enrich(score(d,ref));mc=enrich(score(d,p));wr,_=boot(d,ref,w);wc,_=boot(d,p,w)
            e[partner][key]=dict(base=mr,candidate=mc,delta=mc["weighted_f1"]-mr["weighted_f1"],ci95=ci(wc-wr),fold_deltas={str(f):score(d[d.fold.eq(f)],p[d.fold.eq(f)])["weighted_f1"]-score(d[d.fold.eq(f)],ref[d.fold.eq(f)])["weighted_f1"] for f in folds},**rescue(d,ref,p))
    route=route or max(["replace","add"],key=lambda k:e["resgc4_N2"][k]["delta"]);z=e["resgc4_N2"][route];r=z["base"];c=z["candidate"];g=GATES
    crit=dict(gain=z["delta"]>=g["gain"] or (c["per_class"]["0"]["f1-score"]-r["per_class"]["0"]["f1-score"]>=g["class0_gain"] and z["delta"]>=0 and mb["weighted_f1"]-ma["weighted_f1"]>=-g["standalone_drop"]),macro=c["macro_f1"]-r["macro_f1"]>=-g["macro_drop"],focus=all(c["per_class"][str(k)]["f1-score"]-r["per_class"][str(k)]["f1-score"]>=-g["focus_f1_drop"] for k in (0,6,7)),minority=all(c["per_class"][str(k)]["recall"]-r["per_class"][str(k)]["recall"]>=-g["recall_drop"] for k in range(10) if r["per_class"][str(k)]["support"]>=15),secondary=all(e[p][route]["delta"]>=-g["secondary_drop"] for p in PARTNERS[:2]))
    if len(folds)==4:crit["confirmation_folds"]=sum(z["fold_deltas"][str(f)]>0 for f in (1,2,3))>=2
    conditions={}
    if robust:
        for cond in CONDS[1:]:
            x=prior_prob(d,cond);y=candidate_prob(domain,kind,mode,d,cond);m1=enrich(score(d,x));m2=enrich(score(d,y));rec=dict(base=m1,candidate=m2,delta=m2["weighted_f1"]-m1["weighted_f1"],**rescue(d,x,y))
            if cond in COMMON:
                p=external(d,cond,"resgc4_N2");u=.5*(x+p);v=.5*(y+p) if route=="replace" else .4*(x+p)+.2*y
                rec["primary_delta"]=score(d,v)["weighted_f1"]-score(d,u)["weighted_f1"]
            conditions[cond]=rec
        crit["mixed"]=conditions["mixture_A"]["primary_delta"]>=-g["mixed_drop"]
        crit["corruption_mean"]=float(np.mean([v["delta"] for v in conditions.values()]))>=-g["corruption_mean_drop"]
    a=dict(domain=domain,kind=kind,mode=mode,folds=folds,complete_oof=len(folds)==4,robust_complete=robust,route=route,baseline=ma,candidate=mb,standalone_delta=mb["weighted_f1"]-ma["weighted_f1"],standalone_ci95=ci(bb-ba),**rescue(d,a,b),ensembles=e,conditions=conditions,criteria={k:bool(v) for k,v in crit.items()},passed=bool(all(crit.values())))
    path=R/"analysis"/f"{domain}__{kind}__{mode}__{'oof' if len(folds)==4 else 'screen'}{'_robust' if robust else ''}";dump(path/"analysis.json",a);prob_write(path/"probabilities.csv",d,b)
    print("COMPARE",domain,kind,mode,folds,route,round(z["delta"],6),a["passed"],flush=True);return a
def image_condition(i,c):
    a=read_raw(i)
    if c=="rotation45":
        border=np.concatenate([a[:16].reshape(-1,3),a[-16:].reshape(-1,3),a[:,:16].reshape(-1,3),a[:,-16:].reshape(-1,3)]);fill=tuple(map(int,np.median(border,axis=0)));a=np.asarray(Image.fromarray(a).rotate(45,resample=Image.Resampling.BICUBIC,fillcolor=fill));return render9(a,224)
    if c in COMMON:return render9(transform9(a,i,c),224)
    return render6(a,i,c)
def bench(domain,kind,mode,f):
    d=load_strict();v=d[d.fold.eq(f)].reset_index(drop=True);out=runpath(domain,kind,f,mode);c=j(out/"metrics.json");ck=torch.load(out/"final.pt",map_location="cpu",weights_only=True)
    if mode=="frozen":
        h=Head(kind).to(DEVICE);h.load_state_dict(ck["state"]);h.eval();m,refhead,_=arch(f if domain=="hp6" else None);adapt=None
    else:
        adapt=Adapt(kind,f,mode);adapt.restore(ck["state"]);adapt.eval();h=adapt.head;m=adapt.m;refhead=None
    del ck
    for cond in CONDS[1:]:
        dest=out/"bench"/f"{cond}.csv";rp=R/"reference_bench"/f"fold{f}"/f"{cond}.csv";needref=cond not in COMMON and not rp.exists()
        if dest.exists() and not needref:continue
        cool();guard();status("robustness",domain=domain,kind=kind,mode=mode,fold=f,condition=cond);reset();sync();t=time.perf_counter();lg=[];rl=[]
        if needref and (domain!="hp6" or mode!="frozen"):rm,rh,_=arch(f)
        elif needref:rm,rh=m,refhead
        with torch.inference_mode():
            for k in range(0,len(v),16):
                if k%160==0:guard()
                x=torch.stack([image_condition(i,cond) for i in v.id.iloc[k:k+16]]).to(DEVICE);views=[];refs=[]
                for rot in range(4):
                    xx=torch.rot90(x,rot,(-2,-1))
                    if domain=="generic":g,tt=generic_forward(m,xx);p=h(g,tt.half().float())[0]
                    else:
                        z=prefix(m,xx,6);g,tt=from_prefix(m,z,adapt.adapters if adapt else None);p=h(g,tt.half().float())[0]
                    views.append(p.cpu().numpy())
                    if needref:
                        if rm is m and adapt is None:rg=g
                        else:rg,_=from_prefix(rm,prefix(rm,xx,6))
                        refs.append(rh(rg[:,2]).cpu().numpy())
                lg.append(np.stack(views,1))
                if needref:rl.append(np.stack(refs,1))
        sync();p=aggregate(np.concatenate(lg),"prob");prob_write(dest,v,p);dump(dest.with_suffix(".json"),dict(condition=cond,checkpoint_sha256=c["checkpoint_sha256"],probabilities_sha256=sha(dest),metrics=enrich(score(v,p)),seconds=time.perf_counter()-t,hardware=hardware()))
        if needref:prob_write(rp,v,aggregate(np.concatenate(rl),"prob"));dump(rp.with_suffix(".json"),dict(probabilities_sha256=sha(rp),condition=cond,checkpoint_sha256=j(R/"audit.json")["reference"][str(f)]["final.pt"]))
        if needref and rm is not m:del rm,rh
        print("BENCH",domain,kind,mode,f,cond,score(v,p)["weighted_f1"],flush=True)
def visualize(domain,kind,f=4):
    d=load_strict();v=d[d.fold.eq(f)].reset_index(drop=True);a=prior_prob(v,"identity");g,t,_=cached(domain,f);out=runpath(domain,kind,f);q=torch.load(out/"final.pt",map_location="cpu",weights_only=True);h=Head(kind).to(DEVICE).eval();h.load_state_dict(q["state"])
    pred=a.argmax(1);y=v.label.to_numpy();conf=a.max(1);sel=[]
    for k in (0,6,7):
        for correct in (False,True):
            ix=np.flatnonzero((y==k)&((pred==y)==correct));sel.extend(sorted(ix,key=lambda i:(-conf[i],v.id.iloc[i]))[:2])
    if not sel:return
    rows=[];maps=[];canvas=Image.new("RGB",(4*360,math.ceil(len(sel)/4)*210),(18,22,30));draw=ImageDraw.Draw(canvas)
    for n,i in enumerate(sel):
        rid=v.id.iloc[i];idx=int(d.index[d.id.eq(rid)][0]);x,yf=batch_features(g,t,np.array([idx]),np.array([0]),kind,domain)
        with torch.inference_mode():p,_,diag=h(x,yf,True)
        if "attention" not in diag:continue
        att=diag["attention"][0].cpu().numpy().reshape(8,8);maps.append(att);im=Image.fromarray(read_raw(rid)).resize((160,160));heat=(att-att.min())/max(float(att.max()-att.min()),1e-9);heat=np.asarray(Image.fromarray((heat*255).astype(np.uint8)).resize((160,160),Image.Resampling.BILINEAR))/255;arr=np.asarray(im).astype(float);col=np.stack([255*heat,65*(1-heat),255*(1-heat)],-1);overlay=Image.fromarray(np.clip(.6*arr+.4*col,0,255).astype(np.uint8))
        xx=n%4*360;yy=n//4*210;canvas.paste(im,(xx+5,yy+5));canvas.paste(overlay,(xx+170,yy+5));draw.text((xx+5,yy+168),f"{rid} truth {v.label.iloc[i]} / HP6 {pred[i]} {conf[i]:.3f}",fill="white");draw.text((xx+5,yy+185),f"{kind} identity-view class {int(p.argmax(1))}; 8x8 regional weights",fill="white")
        rows.append(dict(id=rid,label=int(v.label.iloc[i]),hp6_prediction=int(pred[i]),hp6_confidence=float(conf[i]),head_identity_prediction=int(p.argmax(1)),selection="highest confidence correct or wrong HP6 within class 0/6/7; diagnostic only"))
    if rows:
        q=R/"visualizations"/f"{domain}_{kind}";q.mkdir(parents=True,exist_ok=True);canvas.save(q/"attention_diagnostics.png");pd.DataFrame(rows).to_csv(q/"selection.csv",index=False);np.savez_compressed(q/"attention_maps.npz",ids=np.array([r["id"] for r in rows]),weights=np.stack(maps))
def publish(tag,paths):
    p=R/"milestones"/f"{tag}.json"
    if p.exists():return
    names=set()
    for x in paths:
        x=Path(x)
        if x.is_dir():names.update(str(q.relative_to(R)) for q in x.rglob("*") if q.is_file() and q.name not in ("last.pt","globals.npy","tokens.npy","progress.json"))
        elif x.exists():
            if x.name in ("REPORT.md","summary.csv","results.json","experiment_registry.json","hardware_benchmarks.csv"):
                q=R/"snapshots"/tag/x.name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(x,q);names.add(str(q.relative_to(R)))
            else:names.add(str(x.relative_to(R)))
    dump(p,dict(tag=tag,strict_sha256=sha(STRICT),files={n:sha(R/n) for n in sorted(names)}));print("MILESTONE",tag,len(names),flush=True)
def child(tag,*args):
    logs=R/"logs";logs.mkdir(exist_ok=True);p=logs/f"{tag}_{time.time_ns()}.log";reg(tag,"running",args=list(args),log=str(p.relative_to(R)));status("running",task=tag,args=list(args))
    with p.open("x") as f:
        a=subprocess.run([sys.executable,"-u",str(S),"--stage",*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if a.returncode:
        t=p.read_text()[-3000:];reg(tag,"failed",exit_code=a.returncode,log=str(p.relative_to(R)),tail=t);print("FAILED",tag,t[-1200:],flush=True)
        if "BUDGET_STOP" in t:raise RuntimeError("BUDGET_STOP: "+tag)
        return False
    reg(tag,"complete",log=str(p.relative_to(R)));return True
def report(final=False,error=None):
    rows=[];hw=[]
    for p in sorted((R/"analysis").glob("*/analysis.json")):
        a=j(p);e=a["ensembles"]["resgc4_N2"][a["route"]];rows.append(dict(domain=a["domain"],kind=a["kind"],mode=a["mode"],folds=a["folds"],complete_oof=a["complete_oof"],robust_complete=a["robust_complete"],clean=a["candidate"]["weighted_f1"],macro=a["candidate"]["macro_f1"],nll=a["candidate"]["nll"],class0=a["candidate"]["per_class"]["0"]["f1-score"],class6=a["candidate"]["per_class"]["6"]["f1-score"],class7=a["candidate"]["per_class"]["7"]["f1-score"],route=a["route"],ensemble=e["candidate"]["weighted_f1"],ensemble_delta=e["delta"],ci95=e["ci95"],passed=a["passed"],failed=[k for k,v in a["criteria"].items() if not v]))
    for p in sorted(R.glob("runs/*/*/*/*/metrics.json")):
        a=j(p);hw.append(dict(run=str(p.parent.relative_to(R)),parameters=a["config"]["parameters"],seconds=a["seconds"],exposures=a["exposures"],updates=a["updates"],peak_reserved=a["peak_reserved_mib"],peak_temperature=a["peak_temperature"]))
    pd.DataFrame(rows).to_csv(R/"summary.csv",index=False);pd.DataFrame(hw).to_csv(R/"hardware_benchmarks.csv",index=False)
    promote=[x for x in rows if x["complete_oof"] and x["robust_complete"] and x["passed"]];dump(R/"results.json",dict(final=final,error=error,rows=rows,promoted=promote,reference=j(R/"audit.json")["fixed_blends"],scope="strict development; no final/test"))
    text=["# HP Wave 10 — DINOv2 spatial and morphology research",f"State: {'bounded programme complete' if final else 'in progress'}; blocker: {error or 'none'}","## Prior evidence and protocol","Waves5–9 verified. HP6 .816131 strict; Shared equal .824357, ResGC4 N2 equal .828397. S3 .8371 is team-reported context only. Wave8 cached DINOv2 features reused, no DINOv3 repeat. Wave9 resolution and contrastive objectives rejected. Generic frozen heads are diagnostics; fold-specific HP6 heads use their own original checkpoint only. No astronomy pretraining, fold0, test, final training or leaderboard selection.","## Measured results",pd.DataFrame(rows).to_string(index=False) if rows else "No measured candidate yet.","## Resource use",pd.DataFrame(hw).to_string(index=False) if hw else "No completed fits yet.","## Decisions",json.dumps(j(REG) if REG.exists() else {},indent=2),"## Conclusions",f"Confirmed promoted candidates: {[(x['domain'],x['kind'],x['mode']) for x in promote]}. Preserve HP6 until a candidate passes complete strict OOF and robustness. Attention images describe learned regional weights, not causal explanations. Prototype counts fixed globally, class-specific counts not searched. Intermediate global representations and regional token pooling are distinct from Dell polar and WaveMix work. No new full 256-patch cache, no external data. Bootstrap conditional on fitted models, not seed/model-selection uncertainty.","## Reproduction","uv run --locked --no-sync python -u src/hp_wave10_spatial.py --hours 12 (resume existing root; new root required for independent reproduction). Exact configs and sources are archived. Stage commands in logs and registry. All cache metadata, fold probabilities, checkpoints, per-class confusion and paired rescue counts retained. Only small verified artifacts delivered to Dell."]
    (R/"REPORT.md").write_text("\n\n".join(text)+"\n")
def controller(hours):
    R.mkdir(exist_ok=True)
    with (R/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);protocol(hours);error=None
        try:
            status("audit");audit();shutil.copyfile(S,R/S.name);shutil.copyfile(HS,R/HS.name);shutil.copyfile(STRICT,R/"strict_development.csv")
            (R/"reproduce.md").write_text("uv run --locked --no-sync python -u src/hp_wave10_spatial.py --hours 12\nUse original verified Wave5/8/9 artifacts. Controller resumes from atomic epoch files, records explicit failures. No final/test.\n")
            publish("00_protocol",[PROT,R/"PROTOCOL.md",R/"ARCHITECTURES.md",R/"audit.json",R/"strict_development.csv",R/S.name,R/HS.name,R/"reproduce.md",R/"handoffs"])
            if not (R/"qualification/correctness.json").exists():
                if not child("qualify","qualify"):raise RuntimeError("initial qualification failed")
            publish("01_qualification",[R/"qualification/correctness.json"])
            screens=[]
            # Generic controls already have Wave8 logreg results; these are new matched
            # AdamW 20-epoch controls for the new head comparison, not rerunning old fits.
            for domain in ("generic","hp6"):
                if domain=="hp6":
                    if not child("extract_hp6_fold4","extract","4"):continue
                    publish("02_hp6_feature_qualification",[cache_path("hp6",4)/"metadata.json",cache_path("hp6",4)/"ids.csv"])
                for kind in ARMS:
                    guard();tag=f"fit_{domain}_{kind}_fold4"
                    if not child(tag,"fit",domain,kind,"4","frozen"):continue
                    try:a=compare(domain,kind,"frozen",[4]);screens.append(a)
                    except Exception as e:reg(tag+"_analysis","failed",error=repr(e))
                report();publish(f"03_{domain}_screen",[R/"runs"/domain,R/"analysis",R/"summary.csv",R/"REPORT.md"])
            # Diagnostic visualization even if no spatial candidate qualifies.
            sp=[a for a in screens if a["domain"]=="hp6" and a["kind"] in SPATIAL]
            key=lambda a:a["ensembles"]["resgc4_N2"][a["route"]]["delta"]
            if sp:
                best=max(sp,key=key);child("attention_diagnostics","visualize","hp6",best["kind"]);publish("04_diagnostics",[R/"visualizations"])
            # Prioritize up to 2 clean passing frozen heads (different hypothesis families).
            passing=sorted([a for a in screens if a["passed"]],key=key,reverse=True);chosen=[]
            for a in passing:
                if len(chosen)>=2:break
                if any((x["kind"] in SPATIAL)==(a["kind"] in SPATIAL) for x in chosen):continue
                chosen.append(a)
            # Adaptation screening is independently conditional and uses the same
            # initialized new head, original fold checkpoint, exposures, and frozen comparator.
            cls=next((a for a in screens if a["domain"]=="hp6" and a["kind"]=="cls"),None)
            eligible=[a for a in sp if a["passed"] or (cls is not None and a["candidate"]["weighted_f1"]-cls["candidate"]["weighted_f1"]>=.005 and a["standalone_delta"]>=-.03 and key(a)>=-.003)]
            if eligible:
                top=max(eligible,key=key);kind=top["kind"]
                for mode in ["last2","lora","residual","llrd"]:
                    if not child(f"qual_{kind}_{mode}","adaptqual","hp6",kind,"4",mode):continue
                    q=j(R/"qualification"/kind/mode/"fold4/metrics.json")
                    if not q["qualified"] or time.time()+q["projected_fold_seconds"]+900>=j(PROT)["deadline_epoch"]:reg(f"adapt_{mode}","skipped_budget_or_qualification");continue
                    if child(f"adapt_{mode}","fit","hp6",kind,"4",mode):
                        a=compare("hp6",kind,mode,[4]);screens.append(a)
                        if a["passed"]:chosen.append(a)
                report();publish("05_adaptation_screen",[R/"qualification",R/"runs/hp6"/kind,R/"analysis",R/"summary.csv",R/"REPORT.md"])
            else:reg("adaptation","not_executed",reason="no spatial head met frozen clean/near-pass adaptation entry gate; no expensive repeated depth or adapter search")
            # At most two confirmation queues including adaptation candidates.
            chosen=sorted(chosen,key=key,reverse=True)[:2]
            for a in chosen:
                domain,kind,mode,route=[a[k] for k in ("domain","kind","mode","route")];tag=f"{domain}_{kind}_{mode}"
                # Full robustness qualification first; estimate screen cost 2500s; preserve time.
                if time.time()+2500>=j(PROT)["deadline_epoch"]:reg("confirm_"+tag,"skipped_budget");continue
                if not child("robust_"+tag+"_4","bench",domain,kind,"4",mode):continue
                q=compare(domain,kind,mode,[4],route,True);publish("06_"+tag+"_robust_screen",[runpath(domain,kind,4,mode),R/"analysis"])
                if not q["passed"]:reg("confirm_"+tag,"robustness_gate_failed");continue
                for f in (1,2,3):
                    # Reserve cache + fit + benchmark conservatively.
                    estimate=j(runpath(domain,kind,4,mode)/"metrics.json")["seconds"]+2600+(500 if domain=="hp6" and mode=="frozen" else 0)
                    if time.time()+estimate>=j(PROT)["deadline_epoch"]:reg("confirm_"+tag,"incomplete_budget",next_fold=f);break
                    if domain=="hp6" and mode=="frozen":
                        if not child(f"extract_hp6_fold{f}","extract",str(f)):break
                    if not child(f"confirm_{tag}_{f}","fit",domain,kind,str(f),mode) or not child(f"robust_{tag}_{f}","bench",domain,kind,str(f),mode):break
                    publish(f"07_{tag}_fold{f}",[runpath(domain,kind,f,mode)])
                if all((runpath(domain,kind,f,mode)/"bench/rotation45.json").exists() and (runpath(domain,kind,f,mode)/"metrics.json").exists() for f in FOLDS):
                    q=compare(domain,kind,mode,list(FOLDS),route,True);reg("confirm_"+tag,"confirmed" if q["passed"] else "confirmation_rejected")
                    publish("08_"+tag+"_oof",[R/"analysis",R/"results.json"])
        except Exception as e:
            error=repr(e);traceback.print_exc();dump(R/"failure.json",dict(error=error,traceback=traceback.format_exc()))
        report(True,error)
        paths=[p for p in R.rglob("*") if p.is_file() and p.name not in ("SHA256SUMS","status.json","controller.lock","last.pt","globals.npy","tokens.npy") and "logs" not in p.relative_to(R).parts]
        (R/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(R)}\n" for p in sorted(paths)))
        publish("99_final",[R/"REPORT.md",R/"summary.csv",R/"results.json",R/"hardware_benchmarks.csv",REG,R/"SHA256SUMS",R/"analysis",R/"visualizations",R/"failure.json"])
        status("complete" if error is None else "bounded_stop",error=error);print("WAVE10 FINISHED",error,flush=True)
def main():
    a=argparse.ArgumentParser();a.add_argument("--hours",type=float,default=12);a.add_argument("--stage",nargs="+");q=a.parse_args();torch.set_num_threads(4);assert DEVICE.type=="cuda"
    if not q.stage:controller(q.hours);return
    s=q.stage
    if s[0]=="qualify":qualify()
    elif s[0]=="extract":extract(int(s[1]))
    elif s[0] in ("fit","adaptqual"):fit(s[1],s[2],int(s[3]),s[4],s[0]=="adaptqual")
    elif s[0]=="bench":bench(s[1],s[2],s[4],int(s[3]))
    elif s[0]=="visualize":visualize(s[1],s[2])
    else:raise ValueError(s)
if __name__=="__main__":main()
