"""Development-only Wave6: exact supervised permutation with streamed frozen prefixes.
The C4 sample/optimizer schedule is inherited from Wave5. No fold0/test loader.
All six channel permutations operate on raw uint8 RGB before ImageNet normalization.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import json,hashlib,time,math,shutil,sys,gc,argparse
from pathlib import Path
import numpy as np,pandas as pd,torch
from PIL import Image
from hp_wave6_audit import R,D,X,read,checked
from hp_wave5_audit import W5,STRICT,load_strict,cache_info
from hp_foundation import ROOT,sha,MEAN,STD,load_image,git
from hp_wave2 import DEVICE,prefix,tail,seed_all,reset,sync,hardware,atomic_json
from hp_wave2_train import frozen_digest,EpochMonitor,torch_atomic,tensor_batch
from hp_wave5_train import new,optimizer,updates,enrich,SPECS
from hp_wave3 import PC,COLS,aggregate,save,score
sys.path.insert(0,str(D/"src"));import ps_transforms as T
PERMS=["RGB","RBG","GRB","GBR","BRG","BGR"]
CONDS=["identity"]+["perm_"+p for p in PERMS[1:]]+["mixture_A","blur_0.7","blur_1.5","gain_0.6","noise_8"]
ARMS={"hp6_perm":dict(spec=SPECS["six_block"],perm=True),"hp4_perm":dict(spec=SPECS["hp4_control"],perm=True),"hp6_radial":dict(spec=dict(blocks=6,pooling="cls_radial",micro=16,mode="conventional",checkpointing=False),perm=False),"hp8":dict(spec=dict(blocks=8,pooling="cls",micro=8,mode="conventional",checkpointing=False),perm=False)}
def rng_for(*args):return np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(map(str,args)).encode()).digest()[:8],"little"))
def choice(id,ep,seed=42):
    # Exact Dell wave9 rule; epoch is 1-based as in Dell's training loop.
    r=rng_for("wave9-perm",seed,ep,id);return int(r.integers(1,6)) if r.random()<.5 else 0
def spec(id,cond):
    if cond.startswith("perm_"):return [("permute",cond[5:])]
    if cond.startswith("blur_"):return [("blur",float(cond[5:]))]
    if cond.startswith("gain_"):return [("brightness",float(cond[5:]))]
    if cond=="identity":return []
    assert cond=="mixture_A"
    r=rng_for("psB","mixA",id);s=[]
    if r.random()<.5:s.append(("gamma",float(np.exp(r.uniform(np.log(.5),np.log(2))))))
    if r.random()<.3:s.append(("blur",float(r.uniform(.5,1.5))))
    if r.random()<.3:s.append(("saturation",float(np.exp(r.uniform(np.log(.5),np.log(2))))))
    if r.random()<.5:s.append(("permute",PERMS[1:][r.integers(5)]))
    return s
def raw(id,allowed):
    assert id in allowed,"non-strict image access"
    with Image.open(ROOT/"data/train"/f"{id}.png") as im:
        assert im.size==(256,256) and im.mode=="RGB";a=np.asarray(im).copy()
    assert a.dtype==np.uint8 and a.shape==(256,256,3);return a
def resized(a):return np.asarray(Image.fromarray(a).resize((224,224),Image.Resampling.BICUBIC),np.uint8).copy()
def normalize(a):
    x=a.astype(np.float32)/255;return torch.from_numpy(((x-MEAN)/STD).transpose(2,0,1).copy())
def render(a,id,cond):
    if cond=="noise_8":a=np.clip(np.rint(a.astype(np.float32)+rng_for("psB","noise8",id).normal(0,8,a.shape)),0,255).astype(np.uint8)
    else:a=T.apply(a,spec(id,cond))
    return normalize(resized(a))
def resources():
    assert shutil.disk_usage(R).free>6*2**30,"disk reserve"
    h=hardware();assert h.get("temperature_c",0)<92,"thermal stop"
    return h
def cool():
    # Do not alter device limits. Cool between epochs/conditions if necessary.
    for _ in range(30):
        h=hardware()
        if h.get("temperature_c",0)<=84:return
        time.sleep(10)
    raise RuntimeError("GPU failed to cool to 84C")
class Input:
    def __init__(self,d,s,perm,fold):
        self.d=d;self.s=s;self.perm=perm;self.fold=fold;self.ep=1;self.choices=np.zeros(len(d),int);self.allowed=set(d.id)
        self.cache=None;self.metadata=None
        if s["blocks"] in (4,6):
            path,self.metadata,ids,self.cache=cache_info(s["blocks"]);assert self.metadata["prefix_sha256"]==read(R/"audit.json")["caches"][str(s["blocks"])]["prefix_sha256"]
            self.ix=pd.Index(ids.id).get_indexer(d.id);assert (self.ix>=0).all()
        # A compact uint8 resized image bank is sufficient for exact permutations.
        # Bicubic interpolation is channel-wise; qualification verifies bit equality
        # against permuting native 256px images before resizing.
        self.bank={}
        if perm or self.cache is None:
            for i in np.flatnonzero(d.fold.ne(fold)):self.bank[int(i)]=resized(raw(d.id.iloc[i],self.allowed))
    def epoch(self,ep):
        self.ep=ep;self.choices=np.zeros(len(self.d),int)
        if self.perm:
            for i in np.flatnonzero(self.d.fold.ne(self.fold)):self.choices[i]=choice(self.d.id.iloc[i],ep)
        return np.bincount(self.choices[self.d.fold.ne(self.fold).to_numpy()],minlength=6).tolist()
    def __call__(self,net,ii,views):
        cs=self.choices[ii];assert not self.perm or all(self.d.fold.iloc[ii].ne(self.fold))
        k=(cs==0) if self.cache is not None else np.zeros(len(ii),bool)
        if k.all():return tensor_batch(self.cache,self.ix[ii],views,DEVICE)
        # Preserve exact microbatch order; transformed entries are never read from identity cache.
        z=torch.empty((len(ii),257,768),device=DEVICE,dtype=torch.float32)
        if k.any():z[k]=tensor_batch(self.cache,self.ix[ii[k]],views[k],DEVICE)
        a=[]
        for i,v,c in zip(ii[~k],views[~k],cs[~k]):
            image=self.bank[int(i)];p=T.permute(image,PERMS[c]);a.append(torch.rot90(normalize(p),int(v),(-2,-1)))
        with torch.no_grad():z[~k]=prefix(net.model,torch.stack(a).to(DEVICE),self.s["blocks"])
        assert not z.requires_grad;return z
def cfg(name,fold,d,inp):
    a=ARMS[name];s=a["spec"];tr=d[d.fold.ne(fold)];va=d[d.fold.eq(fold)]
    return dict(experiment=name,fold=fold,seed=42,epochs=20,spec=s,precision="float32",effective_batch=32,accum=32//s["micro"],optimizer="AdamW",backbone_lr=3e-5,head_lr=.001,weight_decay=.01,dropout=.1,warmup_epochs=2,schedule="Wave5 exact warmup+cosine",clip_grad_norm=1.,training_views="Wave5 random C4; one exposure/source/epoch",inference="C4 mean softmax",permutation_probability=.5 if a["perm"] else 0.,permutation_policy="Dell wave9 SHA256('wave9-perm|42|epoch|id') first 8 bytes little-endian; Bernoulli .5, uniform five nonidentity, epoch 1-based" if a["perm"] else "identity",strict_manifest_sha256=sha(STRICT),training_ids_sha256=hashlib.sha256("\n".join(tr.id).encode()).hexdigest(),evaluation_ids_sha256=hashlib.sha256("\n".join(va.id).encode()).hexdigest(),train_count=len(tr),eval_count=len(va),cache_sha256=inp.metadata["prefix_sha256"] if inp.metadata else None,cache_boundary=12-s["blocks"],cache_policy="existing identity FP32 prefix memmap; dynamic exact nonidentity prefix; uint8 resized training bank only" if a["perm"] else ("existing identity FP32 memmap" if inp.cache is not None else "on-demand FP32 prefix, no identity cache"),preprocessing="native uint8 RGB, channel permutation before ImageNet normalization; channel-wise bicubic224; random C4 after normalization",source_sha256=sha(Path(__file__)),wave5_source_sha256=sha(ROOT/"src/hp_wave5_train.py"),protocol_sha256=sha(R/"protocol.json"),git_revision=git("rev-parse","HEAD"))
def replay(name,fold,net,info,d):
    root=W5/"train"/name/f"fold{fold}";ref=read(root/"metrics.json");assert sha(root/"final.pt")==ref["checkpoint_sha256"]
    ck=torch.load(root/"final.pt",map_location="cpu",weights_only=True);assert ck["epoch"]==20
    net.restore(ck["state"]);net.eval();_,m,ids,p=info;va=d[d.fold.eq(fold)].iloc[:16];ix=pd.Index(ids.id).get_indexer(va.id)
    with torch.inference_mode():l=np.stack([net(tensor_batch(p,ix,np.full(len(ix),v),DEVICE)).cpu().numpy() for v in range(4)],1)
    old=checked(root/"probabilities.csv",d[d.fold.eq(fold)].reset_index(drop=True))[:16];z=aggregate(l,"prob");err=float(np.abs(z-old).max());assert np.allclose(z,old,atol=2e-5,rtol=2e-5)
    return err
def qualify(name,fold=4):
    d=load_strict();s=ARMS[name]["spec"];out=R/"qualification"/name;out.mkdir(parents=True,exist_ok=True)
    assert not (out/"result.json").exists();seed_all(42);net,meta=new(s);net.eval();allowed=set(d.id);tr=np.flatnonzero(d.fold.ne(fold));rng=np.random.default_rng(1942)
    inp=Input(d,s,ARMS[name]["perm"],fold);rows=tr[:8];errs=[];iderr=[]
    if name=="hp6_perm":
        # All six native permutations, each C4 view and correct channel statistics.
        for i in rows:
            a=raw(d.id.iloc[i],allowed);b=resized(a);assert torch.equal(normalize(b),load_image(d.id.iloc[i],224))
            for c in PERMS:
                aa=T.permute(a,c);assert aa.dtype==np.uint8 and aa.shape==(256,256,3);assert np.array_equal(np.sort(aa,axis=-1),np.sort(a,axis=-1))
                assert np.array_equal(resized(aa),T.permute(b,c));assert torch.equal(normalize(resized(aa)),normalize(T.permute(b,c)))
                for v in range(4):
                    assert torch.equal(torch.rot90(normalize(resized(aa)),v,(-2,-1)),torch.rot90(normalize(T.permute(b,c)),v,(-2,-1)))
        # Verify exact source/epoch random assignments with extracted Dell source policy.
        import ast
        mod=ast.parse((D/"src/engine.py").read_text());f=[n for n in ast.walk(mod) if isinstance(n,ast.FunctionDef) and n.name=="choice"][0]
        ns=dict(rng_for=rng_for,seed=42,d=d,np=np);exec(compile(ast.Module(body=[f],type_ignores=[]),"dell_choice","exec"),ns)
        assert all(choice(d.id.iloc[i],e)==ns["choice"](e,i) for i in range(len(d)) for e in range(1,21))
        a=np.array([[choice(i,e) for i in d.id] for e in range(1,21)],np.uint8);counts=np.bincount(a.ravel(),minlength=6);assert abs(counts[0]/a.size-.5)<.015 and np.max(np.abs(counts[1:]/a.size-.1))<.01
        assert np.array_equal(a[9:],np.array([[choice(i,e) for i in d.id] for e in range(10,21)],np.uint8))
        # Direct feature parity: identity cache and all five dynamic orders, mixed positions.
        with torch.no_grad():
            ii=tr[:12];v=np.arange(12)%4
            inp.choices[ii]=np.arange(12)%6
            z=inp(net,ii,v)
            direct=prefix(net.model,torch.stack([torch.rot90(render(raw(d.id.iloc[i],allowed),d.id.iloc[i],"identity" if c==0 else "perm_"+PERMS[c]),int(r),(-2,-1)) for i,r,c in zip(ii,v,inp.choices[ii])]).to(DEVICE),6)
            delta=float((z-direct).abs().max());assert torch.allclose(z,direct,atol=2e-5,rtol=2e-5)
        errs.append(delta);del z,direct
        # Explicitly verify all four fold-specific HP6 saved predictions.
        info=cache_info(6)
        for f in (1,2,3,4):iderr.append(replay("six_block",f,net,info,d))
        seed_all(42);del net;gc.collect();torch.cuda.empty_cache();net,meta=new(s)
        atomic_json(out/"sampling.json",dict(total=int(a.size),counts=dict(zip(PERMS,map(int,counts))),probabilities=(counts/a.size).tolist(),dell_exact_assignments=True,resume_epoch10_exact=True,all_uint8_channel_resize_equal=True,identity_loader_exact=True,cache_direct_max_abs=max(errs),fold_replay_max_abs=iderr))
    elif s["blocks"] in (4,6) and s["pooling"]=="cls":
        iderr=[replay("hp4_control" if s["blocks"]==4 else "six_block",fold,net,cache_info(s["blocks"]),d)]
        seed_all(42);del net;gc.collect();torch.cuda.empty_cache();net,meta=new(s)
    # Equivalent gradient partitions on the same actual effective batch, no dropout.
    net.eval();inp.epoch(1);ii=rng.choice(tr,32,replace=False);vv=rng.integers(0,4,32);gg=[]
    for micro in (s["micro"],max(1,s["micro"]//2)):
        net.zero_grad(set_to_none=True)
        for j in range(0,32,micro):
            ix=ii[j:j+micro];z=inp(net,ix,vv[j:j+micro]);y=torch.from_numpy(d.label.to_numpy()[ix]).long().to(DEVICE);(torch.nn.functional.cross_entropy(net(z),y,reduction="sum")/32).backward()
        gg.append({n:p.grad.detach().cpu().clone() for n,p in net.named_parameters() if p.requires_grad})
    delta=math.sqrt(sum(float((gg[0][k]-gg[1][k]).double().square().sum()) for k in gg[0])/max(1e-30,sum(float(v.double().square().sum()) for v in gg[0].values())));assert delta<2e-4
    del gg;net.zero_grad(set_to_none=True);net.train();initial=net.train_state();frozen=frozen_digest(net);opt,sch,steps=optimizer(net,len(tr),s);reset();sync();mon=EpochMonitor(True);mon.start();t=time.perf_counter();loss=[];counts=[]
    # Eight full optimizer updates, including resident AdamW states; actual input pipeline.
    for k in range(8):
        inp.epoch(k+1);ii=rng.choice(tr,32,replace=False);v=rng.integers(0,4,32);counts.append(int((inp.choices[ii]!=0).sum()));ls,ex=updates(net,inp,d,ii,v,opt,sch,s["micro"]);assert ex==32;loss.append(ls/32)
    sync();elapsed=time.perf_counter()-t;h=hardware();h.update(mon.finish());assert frozen_digest(net)==frozen and all((v!=initial[k]).any() for k,v in net.train_state().items())
    safe=h["peak_reserved_mib"]<torch.cuda.get_device_properties(0).total_memory/2**20-256 and h.get("temperature_max_c",0)<92
    state=net.train_state();cp=out/"qualification.pt";torch_atomic(dict(state=state,optimizer=opt.state_dict(),scheduler=sch.state_dict()),cp);r=torch.load(cp,map_location="cpu",weights_only=True);net.restore(initial);net.restore(r["state"]);opt.load_state_dict(r["optimizer"]);sch.load_state_dict(r["scheduler"]);assert all(torch.equal(v,state[k]) for k,v in net.train_state().items())
    result=dict(experiment=name,spec=s,qualified=bool(safe),optimizer_updates=8,losses=loss,transformed_examples=counts,gradient_relative_l2=delta,gradient_scope="dropout off, same inputs/effective batch; microbatch partition numerical tolerance",estimated_fold_training_seconds=elapsed/8*steps*20,seconds=elapsed,images_per_second=256/elapsed,hardware=h,trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),frozen_unchanged=True,restoration_exact=True,checkpoint_sha256=sha(cp),strict_manifest_sha256=sha(STRICT),pretrained=meta,cache_direct_max_abs=max(errs) if errs else None,fold_replay_max_abs=iderr)
    atomic_json(out/"result.json",result);print("QUALIFIED",name,result,flush=True)
def fit(name,fold):
    d=load_strict();s=ARMS[name]["spec"];out=R/"train"/name/f"fold{fold}";out.mkdir(parents=True,exist_ok=True);assert not (out/"metrics.json").exists()
    q=read(R/"qualification"/name/"result.json");assert q["qualified"]
    tr=np.flatnonzero(d.fold.ne(fold));va=np.flatnonzero(d.fold.eq(fold));assert set(d.group.iloc[tr]).isdisjoint(d.group.iloc[va])
    seed_all(42);net,meta=new(s);inp=Input(d,s,ARMS[name]["perm"],fold);opt,sch,steps=optimizer(net,len(tr),s);initial=net.train_state();frozen=frozen_digest(net)
    c=cfg(name,fold,d,inp);c.update(pretrained=meta,trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),frozen_sha256=frozen,qualification_sha256=sha(R/"qualification"/name/"result.json"))
    for n,frame in [("training_membership.csv",d.iloc[tr]),("evaluation_membership.csv",d.iloc[va])]:
        path=out/n
        if path.exists():assert pd.read_csv(path).equals(frame.reset_index(drop=True))
        else:frame.to_csv(path,index=False)
    if (out/"config.json").exists():assert read(out/"config.json")==c
    else:atomic_json(out/"config.json",c)
    # Record exact 20x training row permutation choices; geometry follows original RNG.
    plan=[]
    for ep in range(20):
        rng=np.random.default_rng(42+ep+1000);ii=rng.permutation(tr);v=rng.integers(0,4,len(ii))
        plan.extend((ep+1,d.id.iloc[i],int(d.group.iloc[i]),PERMS[choice(d.id.iloc[i],ep+1) if ARMS[name]["perm"] else 0],int(rot)*90) for i,rot in zip(ii,v))
    plan=pd.DataFrame(plan,columns=["epoch","id","group","rgb_order","rotation_degrees"]);pp=out/"augmentation_assignments.csv"
    if pp.exists():assert pd.read_csv(pp).equals(plan)
    else:plan.to_csv(pp,index=False)
    atomic_json(out/"cache_manifest.json",dict(training_assignments_sha256=sha(pp),identity_source_prefix_sha256=c["cache_sha256"],boundary=c["cache_boundary"],shape=[257,768],feature_dtype="float32",nonidentity="streamed, not persisted; deterministic ID/epoch and C4 assignments; original pretrained prefix frozen",preprocessing=c["preprocessing"],pretrained_sha256=meta["checkpoint_sha256"],strict_sha256=sha(STRICT)))
    hist=[];first=0;last=out/"last.pt"
    if last.exists():
        ck=torch.load(last,map_location="cpu",weights_only=True);assert ck["config"]==c;net.restore(ck["state"]);opt.load_state_dict(ck["optimizer"]);sch.load_state_dict(ck["scheduler"]);hist=ck["history"];first=ck["epoch"];assert first==len(hist);del ck
    for ep in range(first,20):
        cool();resources();seed_all(42+ep+1000);rng=np.random.default_rng(42+ep+1000);ii=rng.permutation(tr);views=rng.integers(0,4,len(ii));counts=inp.epoch(ep+1)
        net.train();reset();sync();mon=EpochMonitor(True);mon.start();t=time.perf_counter();ls,ex=updates(net,inp,d,ii,views,opt,sch,s["micro"]);sync();secs=time.perf_counter()-t;h=hardware();h.update(mon.finish());assert ex==len(tr)
        rec=dict(epoch=ep+1,train_loss=ls/ex,seconds=secs,exposures=ex,optimizer_updates=steps,images_per_second=ex/secs,hardware=h,lrs=[g["lr"] for g in opt.param_groups],permutation_counts=counts);hist.append(rec)
        torch_atomic(dict(state=net.train_state(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),epoch=ep+1,history=hist,config=c),last);atomic_json(out/"history.json",hist);print("TRAIN",name,fold,rec,flush=True)
        assert h.get("temperature_max_c",0)<92,"thermal safety stop; last epoch saved"
    assert frozen_digest(net)==frozen and all((v!=initial[k]).any() for k,v in net.train_state().items());torch_atomic(dict(state=net.train_state(),epoch=20,config=c),out/"final.pt")
    ck=torch.load(out/"final.pt",map_location="cpu",weights_only=True);net.restore(ck["state"]);assert all(torch.equal(v,ck["state"][k]) for k,v in net.train_state().items())
    # Clean evaluation only, never use train-permutation input.
    net.eval();reset();sync();t=time.perf_counter();ll=[];allowed=set(d.id)
    with torch.inference_mode():
        for j in range(0,len(va),16):
            ii=va[j:j+16];x=None
            if inp.cache is None:x=torch.stack([load_image(i,224) for i in d.id.iloc[ii]]).to(DEVICE)
            ll.append(np.stack([net(tensor_batch(inp.cache,inp.ix[ii],np.full(len(ii),v),DEVICE) if inp.cache is not None else prefix(net.model,torch.rot90(x,v,(-2,-1)),s["blocks"])).cpu().numpy() for v in range(4)],1))
    sync();elapsed=time.perf_counter()-t;l=np.concatenate(ll);p=aggregate(l,"prob");np.savez_compressed(out/"view_logits.npz",ids=d.id.iloc[va].to_numpy(dtype=str),logits=l,rotation_degrees=np.array([0,90,180,270]),class_order=np.arange(10))
    m=enrich(save(out,d.iloc[va],p,dict(experiment=name,fold=fold,seed=42,trainable_parameters=c["trainable_parameters"],seconds=sum(h["seconds"] for h in hist),peak_allocated_mib=max(h["hardware"]["peak_allocated_mib"] for h in hist),peak_reserved_mib=max(h["hardware"]["peak_reserved_mib"] for h in hist),temperature_max_c=max(h["hardware"]["temperature_max_c"] for h in hist),training_exposures=sum(h["exposures"] for h in hist),optimizer_updates=sum(h["optimizer_updates"] for h in hist),final_loss=hist[-1]["train_loss"],inference_seconds=elapsed,inference_hardware=hardware(),checkpoint_sha256=sha(out/"final.pt"),strict_manifest_sha256=sha(STRICT),frozen_unchanged=True,restore_exact=True,single_view_weighted_f1=score(d.iloc[va],aggregate(l,"single"))["weighted_f1"],view_argmax_agreement=float((l.argmax(-1)==p.argmax(1)[:,None]).mean()))))
    atomic_json(out/"metrics.json",m);atomic_json(out/"artifact_manifest.json",{p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!="artifact_manifest.json"});print("FIT COMPLETE",name,fold,m["weighted_f1"],flush=True)
def model_for(name,fold):
    prior=name in SPECS;root=(W5 if prior else R)/"train"/name/f"fold{fold}";m=read(root/"metrics.json");c=read(root/"config.json");assert c["strict_manifest_sha256"]==sha(STRICT) and sha(root/"final.pt")==m["checkpoint_sha256"]
    net,meta=new(c["spec"]);ck=torch.load(root/"final.pt",map_location="cpu",weights_only=True);assert ck["epoch"]==20;net.restore(ck["state"]);net.eval();return net,c,m,root
def bench(fold,names):
    d=load_strict();va=d[d.fold.eq(fold)].reset_index(drop=True);allowed=set(d.id);models={};meta={};out=R/"bench"
    for n in names:
        o=out/n/f"fold{fold}";o.mkdir(parents=True,exist_ok=True)
        if (o/"benchmark.json").exists():continue
        net,c,m,root=model_for(n,fold);models[n]=net;meta[n]=(c,m,root,o)
    if not models:return
    raws=[raw(i,allowed) for i in va.id]
    # Identical transformed raw inputs for all models. Share prefix only if boundary equal.
    for cond in CONDS:
        todo=[n for n in models if not (meta[n][3]/f"{cond}.json").exists()]
        if not todo:continue
        cool();resources();reset();sync();t=time.perf_counter();prepared=torch.stack([render(a,i,cond) for a,i in zip(raws,va.id)]);prep=time.perf_counter()-t;ls={n:[] for n in todo};t=time.perf_counter()
        with torch.inference_mode():
            for j in range(0,len(va),16):
                x=prepared[j:j+16].to(DEVICE);views={n:[] for n in todo}
                for v in range(4):
                    z={}
                    for n in todo:
                        b=meta[n][0]["spec"]["blocks"]
                        if b not in z:z[b]=prefix(models[n].model,torch.rot90(x,v,(-2,-1)),b)
                        views[n].append(models[n](z[b]).cpu().numpy())
                for n in todo:ls[n].append(np.stack(views[n],1))
        sync();secs=time.perf_counter()-t
        for n in todo:
            c,m,root,o=meta[n];l=np.concatenate(ls[n]);p=aggregate(l,"prob");assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5,rtol=0)
            if cond=="identity":
                old=checked(root/"probabilities.csv",va);err=float(np.abs(p-old).max());assert np.allclose(p,old,atol=2e-5,rtol=2e-5),(n,err)
            else:err=None
            q=va[COLS].copy();q[PC]=p;path=o/f"{cond}.csv";q.to_csv(path,index=False);s=enrich(score(va,p));y=va.label.to_numpy();target=p[np.arange(len(y)),y];other=p.copy();other[np.arange(len(y)),y]=-1;rank=1+(p>target[:,None]).sum(1)
            s["class_diagnostics"]={str(k):dict(support=int((y==k).sum()),mean_true_probability=float(target[y==k].mean()),mean_margin=float((target-other.max(1))[y==k].mean()),mean_true_rank=float(rank[y==k].mean()),mean_confidence=float(p[y==k].max(1).mean()),mean_prediction_entropy=float((-p[y==k]*np.log(np.clip(p[y==k],1e-12,1))).sum(1).mean())) for k in range(10)}
            s.update(condition=cond,checkpoint_sha256=m["checkpoint_sha256"],probabilities_sha256=sha(path),strict_manifest_sha256=sha(STRICT),preprocessing="native 256 uint8 transforms; bicubic224; ImageNet norm; C4 softmax mean",transform_sha256=sha(D/"src/ps_transforms.py"),benchmark_source_sha256=sha(Path(__file__)),shared_wall_seconds=secs,preparation_seconds=prep,shared_with=todo,identity_replay_max_abs=err,view_argmax_agreement=float((l.argmax(-1)==p.argmax(1)[:,None]).mean()),hardware=hardware());atomic_json(o/f"{cond}.json",s)
            print("BENCH",n,fold,cond,s["weighted_f1"],flush=True)
        del prepared;resources()
    for n,(c,m,root,o) in meta.items():
        a={k:read(o/f"{k}.json") for k in CONDS};assert all(sha(o/f"{k}.csv")==a[k]["probabilities_sha256"] for k in CONDS)
        atomic_json(o/"benchmark.json",dict(experiment=n,fold=fold,checkpoint_sha256=m["checkpoint_sha256"],conditions=a,strict_sha256=sha(STRICT),benchmark_scope="same native raw condition; C4 probability mean; shared inference wall time, not standalone speed"))
def main():
    a=argparse.ArgumentParser();a.add_argument("stage",choices=["qualify","fit","bench"]);a.add_argument("names",nargs="+");a.add_argument("--fold",type=int,choices=[1,2,3,4],default=4);q=a.parse_args();torch.set_num_threads(4);assert DEVICE.type=="cuda"
    if q.stage=="qualify":qualify(q.names[0],q.fold)
    elif q.stage=="fit":fit(q.names[0],q.fold)
    else:bench(q.fold,q.names)
if __name__=="__main__":main()
