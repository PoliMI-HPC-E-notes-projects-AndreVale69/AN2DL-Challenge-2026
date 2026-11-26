"""Independent HP submission V2, explicitly authorized 2026-11-26.
No outer scoring, no competition upload. Recipe pinned to HP-W4-001.
Only new output files are written. Separate training and test approvals.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import argparse,hashlib,json,math,time,platform,subprocess,shutil,importlib.metadata
from pathlib import Path
import numpy as np,pandas as pd,torch
import torch.nn.functional as F
from hp_foundation import ROOT,OUT,MANIFEST,SPLIT,MEAN,STD,rows,sha,git,load_image
from hp_wave2 import W2,DEVICE,backbone,prefix,tail,seed_all,reset,sync,hardware,atomic_json,WEIGHT_HASH
from hp_wave2_train import frozen_digest,torch_atomic,tensor_batch,EpochMonitor
from hp_wave3_train import AdaptedClassifier
from hp_wave3 import W3,PC,COLS,aggregate
W4=OUT/"wave4"
from dell_wave4_contract import clean,approval,selection,template,checked_probs
from dell_gate_hp_native_v2 import image as native_image
from hp_independent_v1_validation import validate
R=OUT/"independent_submission_v2"
REF=W4/"train/HP-W4-001_b4_cls_fold4_seed42"
M=R/"final_train.csv"
TRAIN=R/"final_training_authorization.json"
TEST=R/"test_inference_authorization.json"
SEED=42;B=32;EPOCHS=20;BLOCKS=4
WEIGHT=WEIGHT_HASH["base"]
def status(stage,**kw):
    atomic_json(R/"pipeline_status.json",dict(stage=stage,updated_at=time.strftime("%Y-%m-%d %H:%M:%S %z"),**kw))
def digest_ids(d):return hashlib.sha256("\n".join(d.id).encode()).hexdigest()
def sources():
    return {n:sha(ROOT/"src"/n) for n in ("hp_independent_v2.py","hp_independent_v1.py","hp_independent_v1_validation.py","hp_wave4_train.py","hp_wave4_pipeline.py","hp_wave3.py","dell_gate_hp_native_v2.py","dell_wave4_contract.py","hp_foundation.py","hp_wave2.py","hp_wave2_train.py","hp_wave3_train.py")}
def recipe():
    c=json.loads((REF/"config.json").read_text())
    keys=dict(blocks=4,pooling="cls",seed=42,epochs=20,batch=32,accum=1,effective_batch=32,backbone_lr=3e-5,head_lr=.001,weight_decay=.01,dropout=.1,warmup_epochs=2,precision="float32",training_views="random C4",inference="C4 probability",trainable_parameters=28365322)
    for k,v in keys.items():assert c[k]==v,(k,c[k],v)
    assert c["model"]["checkpoint_sha256"]==WEIGHT and c["manifest_sha256"]==sha(MANIFEST) and c["split_sha256"]==sha(SPLIT)
    assert c["script_sha256"]==sha(ROOT/"src/hp_wave4_train.py")
    assert c["layerwise_lr_decay"] is None and c["optimizer_group_base_lrs"]==[3e-5,.001] and c["microbatch_note"]=="unchanged batch32"
    assert c["model"]["revision"]=="7764ea0f912e53c92e82eb78a2a1631e92725fc8"
    assert sha(ROOT/"src/dell_gate_hp_native_v2.py")=="dbbdb9a7972bddf7bdf78448de356c23b04486c23280b250381b5304e20dd95f"
    assert sha(ROOT/"src/hp_independent_v1_validation.py")=="310f79bc4ee96bf4c80e52ceba4345e0cbc9e06528e4bfa11f6b0941b449dd2f"
    return c
def verify_prior():
    """Read-only byte verification of the V1 provenance chain and W4 reference."""
    v1=OUT/"independent_submission_v1"
    a=json.loads((v1/"final_training_authorization.json").read_text())
    for n,h in a["source_sha256"].items():assert sha(ROOT/"src"/n)==h,n
    r=json.loads((v1/"completion_report.json").read_text())
    for n,h in r["files_sha256"].items():assert sha(v1/n)==h,n
    m=json.loads((REF/"metrics.json").read_text());assert sha(REF/"final.pt")==m["checkpoint_sha256"]
    assert abs(m["weighted_f1"]-.8161505321320475)<1e-12
    return dict(v1_source_sha256=a["source_sha256"],v1_artifacts_sha256=r["files_sha256"],reference_checkpoint_sha256=m["checkpoint_sha256"],reference_config_sha256=sha(REF/"config.json"))
def verify_cache(d):
    old=W4/"prefix_base_blocks4_224_c4";cm=json.loads((old/"metadata.json").read_text())
    assert cm["blocks"]==BLOCKS and cm["prefix_blocks"]==8 and cm["checkpoint_sha256"]==WEIGHT
    assert cm["model"]["revision"]==recipe()["model"]["revision"] and cm["preprocessing"]==recipe()["preprocessing"]
    assert cm["precision"]=="float32" and cm["views"]==[0,90,180,270]
    assert cm["manifest_sha256"]==sha(MANIFEST) and cm["split_sha256"]==sha(SPLIT)
    assert sha(old/"prefix.npy")==cm["prefix_sha256"]==recipe()["prefix_sha256"] and sha(old/"ids.csv")==cm["ids_csv_sha256"]
    ids=pd.read_csv(old/"ids.csv");assert ids.equals(d[d.fold.ne(0)].reset_index(drop=True)) and digest_ids(ids)==cm["ids_sha256"]
    cache=np.load(old/"prefix.npy",mmap_mode="r");assert cache.shape==(2382,4,257,768) and list(cache.shape)==cm["shape"] and cache.dtype==np.float32
    return old,cm,ids,cache
def init():
    R.mkdir(parents=True,exist_ok=True)
    c=recipe(); prior=verify_prior(); d=rows()[COLS].reset_index(drop=True)
    atomic_json(R/"prior_integrity.json",prior)
    pd.testing.assert_frame_equal(d,clean())
    assert len(d)==2985 and d.id.is_unique and set(d.label)==set(range(10)) and d.fold.eq(0).sum()==603
    if not M.exists():d.to_csv(M,index=False)
    assert pd.read_csv(M).equals(d) and sha(M)==sha(OUT/"independent_submission_v1/final_train.csv")
    assert sha(M)=="48439e7074be921727c30c9c71a156a9934572ab82d51dc30a0fa6bcb8aa09f9","Dell independent final clean manifest mismatch"
    doc=dict(status="TEAM_APPROVED",authorized_scopes=["final"],authorization="Explicit user instruction 2026-11-26 HP Independent Competition Submission V2; HP-W4-001, all 2985 original clean, fixed epoch20; fold0 training only, no outer evaluation or upload",split_sha256=sha(SPLIT),manifest_sha256=sha(MANIFEST),primary_metric="weighted_f1",weights={"hp":1.0},models={"hp":dict(model="dinov2_vitb14",checkpoint_sha256=WEIGHT,seeds=[42],epochs=20,blocks=4,pooling="cls",views=4,aggregation="prob",recipe=c)},training_manifest_sha256={"final":sha(M)},training_ids_sha256=digest_ids(d),class_order=list(range(10)),source_sha256=sources(),wave4_reference_sha256=sha(REF/"config.json"),no_kaggle_upload=True)
    if TRAIN.exists():assert json.loads(TRAIN.read_text())==doc
    else:atomic_json(TRAIN,doc)
    approval(TRAIN,sha(TRAIN),"final");selection(M,sha(M),"final")
    atomic_json(R/"environment.json",dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,device=str(DEVICE),gpu=torch.cuda.get_device_name(0),git_commit=git("rev-parse","HEAD"),branch=git("branch","--show-current"),sources=sources(),uv_lock_sha256=sha(ROOT/"uv.lock"),dependencies=sorted([{"name":x.metadata["Name"],"version":x.version} for x in importlib.metadata.distributions()],key=lambda x:x["name"].lower()),ai_assistance="ChatGPT GPT-6.2 via MCP remote shell; team-reported Astra 6.2 review, exact review build not supplied",nvidia_smi=subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv"],text=True).strip()))
    print("MANIFEST",len(d),sha(M),digest_ids(d),flush=True)
    return d,c
def new():
    m,meta=backbone("base");return AdaptedClassifier(m,"cls",BLOCKS).to(DEVICE),meta
def optimizer(net,n):
    groups=[{"params":[q for b in net.model.blocks[-BLOCKS:] for q in b.parameters()],"lr":3e-5},{"params":list(net.head.parameters()),"lr":.001}]
    assert {id(q) for g in groups for q in g["params"]}=={id(q) for q in net.parameters() if q.requires_grad}
    opt=torch.optim.AdamW(groups,weight_decay=.01);updates=math.ceil(n/B);warm=2*updates;total=EPOCHS*updates
    def scale(step):return (step+1)/warm if step<warm else .5*(1+math.cos(math.pi*min(1,(step-warm)/max(1,total-warm))))
    return opt,torch.optim.lr_scheduler.LambdaLR(opt,scale)
def qualify(d):
    status("qualification")
    seed_all(SEED);net,meta=new();net.eval(); subset=d[d.fold.ne(0)].iloc[:32]
    # Compare the actual Dell rendering with the Wave 1 native rendering, all four C4 orientations.
    a=torch.stack([native_image(i,"development",MEAN,STD) for i in subset.id]);b=torch.stack([load_image(i,224) for i in subset.id]);assert torch.equal(a,b)
    x=a.to(DEVICE);old,cm,ids,cache=verify_cache(d)
    ix=pd.Index(ids.id).get_indexer(subset.id);assert (ix>=0).all()
    assert [any(q.requires_grad for q in b.parameters()) for b in net.model.blocks]==[False]*8+[True]*4
    assert all(not q.requires_grad for q in net.model.norm.parameters()) and all(q.dtype==torch.float32 for q in net.parameters())
    diffs=[];cls_errors=[];patch_errors=[]
    with torch.no_grad():
        for v in range(4):
            xx=torch.rot90(x,v,(-2,-1));z=prefix(net.model,xx,BLOCKS);f=net.model.forward_features(xx);t=tail(net.model,z,BLOCKS)
            ce=float((t[:,0]-f["x_norm_clstoken"]).abs().max());pe=float((t[:,1:]-f["x_norm_patchtokens"]).abs().max())
            assert ce==0 and pe==0
            c=torch.from_numpy(np.array(cache[ix,v],copy=True)).to(DEVICE);delta=float((c-z).abs().max());assert torch.allclose(c,z,atol=2e-5,rtol=2e-5),delta
            diffs.append(delta);cls_errors.append(ce);patch_errors.append(pe)
    assert sum(q.numel() for q in net.parameters() if q.requires_grad)==28365322
    ck=torch.load(REF/"final.pt",map_location="cpu",weights_only=True);assert ck["epoch"]==20 and ck["config"]==recipe()
    net.restore(ck["state"]);net.eval()
    # Reproduce actual Wave 4 held-out probabilities on a small development-only replay.
    replay=pd.read_csv(REF/"probabilities.csv").iloc[:8];ri=pd.Index(ids.id).get_indexer(replay.id);assert (ri>=0).all()
    with torch.inference_mode():
        p=np.stack([net(tensor_batch(cache,ri,np.full(len(ri),v),DEVICE)).softmax(1).cpu().numpy() for v in range(4)],1).mean(1)
    err=float(np.abs(p-replay[PC].to_numpy()).max());assert np.allclose(p,replay[PC].to_numpy(),atol=2e-5,rtol=2e-5),err
    # Four full-size optimizer updates exercise both backward and resident AdamW state.
    # Development rows only; qualification weights are discarded before final fitting.
    net.train();initial=net.train_state();frozen=frozen_digest(net);opt,sched=optimizer(net,len(d));reset();losses=[]
    assert [g["initial_lr"] for g in opt.param_groups]==[3e-5,.001]
    for step in range(4):
        ix2=np.arange(step*B,(step+1)*B);xx=tensor_batch(cache,ix2,np.arange(B)%4,DEVICE);yy=torch.tensor(ids.label.iloc[ix2].to_numpy(),device=DEVICE)
        opt.zero_grad(set_to_none=True);loss=F.cross_entropy(net(xx),yy,reduction="sum")/B;loss.backward()
        assert torch.isfinite(loss) and all(q.grad is None for q in net.parameters() if not q.requires_grad)
        assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in net.parameters() if q.requires_grad)
        torch.nn.utils.clip_grad_norm_([q for q in net.parameters() if q.requires_grad],1.,error_if_nonfinite=True);opt.step();sched.step();losses.append(float(loss.detach()))
    sync();h=hardware();assert frozen_digest(net)==frozen and all((v!=initial[k]).any() for k,v in net.train_state().items())
    qpath=R/"qualification_checkpoint.pt";state=net.train_state();torch_atomic(dict(state=state,optimizer=opt.state_dict(),scheduler=sched.state_dict(),scope="development qualification only"),qpath)
    restored=torch.load(qpath,map_location="cpu",weights_only=True);net.restore(initial);net.restore(restored["state"]);opt.load_state_dict(restored["optimizer"]);sched.load_state_dict(restored["scheduler"]);assert all(torch.equal(v,state[k]) for k,v in net.train_state().items()) and frozen_digest(net)==frozen
    result=dict(adapter_sha256=sha(ROOT/"src/dell_gate_hp_native_v2.py"),reference_config_sha256=sha(REF/"config.json"),preprocessing_exact=True,prefix_boundary=8,cls_max_abs=max(cls_errors),patch_max_abs=max(patch_errors),cache_max_abs=max(diffs),wave4_replay_rows=len(replay),wave4_replay_probability_max_abs=err,trainable_parameters=28365322,frozen_unchanged=True,all_trainable_changed=True,restore_exact=True,batch=32,accum=1,optimizer_updates=4,qualification_losses=losses,qualification_checkpoint_sha256=sha(qpath),hardware=h,scope="development only; fold0 never evaluated",decision="Four-block runner uses validated Wave 4 classifier and exact uniform LR, explicit block-8 cache, batch32 and fixed epoch20.")
    atomic_json(R/"qualification.json",result);print("QUALIFICATION PASS",result,flush=True)
def prepare(d):
    status("final_prefix_cache");c=R/"training_prefix";c.mkdir(exist_ok=True)
    path=c/"prefix.npy";meta=c/"metadata.json"
    if meta.exists():
        a=json.loads(meta.read_text());assert a["manifest_sha256"]==sha(M) and a["sha256"]==sha(path);return
    old,cm,ids,src=verify_cache(d);idx=pd.Index(ids.id).get_indexer(d.id)
    free_before=shutil.disk_usage(c).free;assert free_before>len(d)*4*257*768*4+8*2**30,"insufficient free storage"
    assert (idx>=0).sum()==2382 and (idx<0).sum()==603 and np.array_equal(idx<0,d.fold.eq(0))
    p=np.lib.format.open_memmap(path,mode="w+",dtype=np.float32,shape=(len(d),4,257,768));m,base=backbone("base");m=m.to(DEVICE).eval()
    t=time.perf_counter();reset();sync()
    for j in range(0,len(d),16):
        ii=np.arange(j,min(j+16,len(d)));keep=idx[ii]>=0;known=ii[keep];missing=ii[~keep]
        if len(known):p[known]=src[idx[known]]
        if len(missing):
            x=torch.stack([load_image(i,224) for i in d.id.iloc[missing]]).to(DEVICE)
            with torch.inference_mode():
                for v in range(4):
                    z=prefix(m,torch.rot90(x,v,(-2,-1)),BLOCKS);assert torch.isfinite(z).all();p[missing,v]=z.cpu().numpy()
        if j%160==0 or j+16>=len(d):
            p.flush();atomic_json(c/"progress.json",dict(completed=min(j+16,len(d)),total=len(d),seconds=time.perf_counter()-t,hardware=hardware()));print("PREFIX",min(j+16,len(d)),len(d),flush=True)
    p.flush();sync();dt=time.perf_counter()-t
    d.to_csv(c/"ids.csv",index=False)
    atomic_json(meta,dict(sha256=sha(path),ids_csv_sha256=sha(c/"ids.csv"),manifest_sha256=sha(M),original_manifest_sha256=sha(MANIFEST),split_sha256=sha(SPLIT),training_ids_sha256=digest_ids(d),pretrained_sha256=WEIGHT,prefix_boundary=8,views=[0,90,180,270],precision="float32",shape=list(p.shape),bytes=path.stat().st_size,reused_development_rows=2382,extracted_training_only_fold0_rows=603,source_prefix_sha256=cm["prefix_sha256"],source_revision=cm["model"]["revision"],preprocessing=cm["preprocessing"],free_before_bytes=free_before,free_after_bytes=shutil.disk_usage(c).free,seconds=dt,hardware=hardware()))
    print("PREFIX COMPLETE",dt,path.stat().st_size,flush=True)
def train(d,ref):
    status("training",epoch=0,total_epochs=20);out=R/"training";out.mkdir(exist_ok=True)
    c=R/"training_prefix";meta=json.loads((c/"metadata.json").read_text());assert sha(c/"prefix.npy")==meta["sha256"] and sha(c/"ids.csv")==meta["ids_csv_sha256"] and pd.read_csv(c/"ids.csv").equals(d)
    p=np.load(c/"prefix.npy",mmap_mode="r");seed_all(SEED);net,base=new();opt,sched=optimizer(net,len(d));initial=net.train_state();frozen=frozen_digest(net)
    cfg=dict(**{k:ref[k] for k in ("model","blocks","pooling","seed","epochs","batch","accum","effective_batch","backbone_lr","head_lr","weight_decay","dropout","warmup_epochs","precision","training_views","inference","trainable_parameters","preprocessing","split_sha256","manifest_sha256","layerwise_lr_decay","optimizer_group_base_lrs","microbatch_note")},experiment="HP-independent-submission-v2",scope="final",fold=None,train_count=len(d),training_manifest_sha256=sha(M),training_ids_sha256=digest_ids(d),approval_sha256=sha(TRAIN),prefix_sha256=meta["sha256"],pretrained_sha256=WEIGHT,checkpoint_policy="fixed epoch20; no held-out or test evaluation",source_sha256=sources(),frozen_sha256=frozen)
    if (out/"config.json").exists():assert json.loads((out/"config.json").read_text())==cfg
    else:atomic_json(out/"config.json",cfg)
    hist=[];first=0
    if (out/"last.pt").exists():
        ck=torch.load(out/"last.pt",map_location="cpu",weights_only=True);assert ck["config"]==cfg;net.restore(ck["state"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"]);hist=ck["history"];first=ck["epoch"]
    labels=d.label.to_numpy()
    for ep in range(first,20):
        seed_all(SEED+ep+1000);rng=np.random.default_rng(SEED+ep+1000);ix=rng.permutation(len(d));views=rng.integers(0,4,len(ix));net.train();reset();sync();mon=EpochMonitor(True);mon.start();t=time.perf_counter();loss_sum=0.;opt.zero_grad(set_to_none=True)
        for j in range(0,len(ix),B):
            ii=ix[j:j+B];xx=tensor_batch(p,ii,views[j:j+B],DEVICE);yy=torch.from_numpy(labels[ii]).long().to(DEVICE)
            loss=F.cross_entropy(net(xx),yy,reduction="sum");assert torch.isfinite(loss).item();(loss/len(ii)).backward()
            if j==0:assert all(q.grad is None for q in net.parameters() if not q.requires_grad) and all(q.grad is not None and torch.isfinite(q.grad).all() for q in net.parameters() if q.requires_grad)
            torch.nn.utils.clip_grad_norm_([q for q in net.parameters() if q.requires_grad],1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);sched.step();loss_sum+=float(loss.detach())
        sync();dt=time.perf_counter()-t;h=hardware();h.update(mon.finish());rec=dict(epoch=ep+1,train_loss=loss_sum/len(d),seconds=dt,images_per_second=len(d)/dt,lrs=[g["lr"] for g in opt.param_groups],hardware=h);hist.append(rec)
        torch_atomic(dict(state=net.train_state(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),history=hist,epoch=ep+1,config=cfg),out/"last.pt");atomic_json(out/"history.json",hist);status("training",epoch=ep+1,total_epochs=20,latest=rec);print("TRAIN",rec,flush=True)
    assert frozen_digest(net)==frozen and all((v!=initial[k]).any() for k,v in net.train_state().items())
    torch_atomic(dict(state=net.train_state(),epoch=20,config=cfg),out/"final.pt")
    ck=torch.load(out/"final.pt",map_location="cpu",weights_only=True);net.restore(ck["state"]);assert all(torch.equal(v,ck["state"][k]) for k,v in net.train_state().items())
    result=dict(training_seconds=sum(h["seconds"] for h in hist),final_training_loss=hist[-1]["train_loss"],peak_allocated_mib=max(h["hardware"]["peak_allocated_mib"] for h in hist),peak_reserved_mib=max(h["hardware"]["peak_reserved_mib"] for h in hist),peak_host_rss_mib=max(h["hardware"]["cpu_max_rss_mib"] for h in hist),final_checkpoint_sha256=sha(out/"final.pt"),last_checkpoint_sha256=sha(out/"last.pt"),frozen_unchanged=True,restoration_exact=True,epochs=20,training_count=len(d),trainable_parameters=28365322)
    atomic_json(out/"metrics.json",result);print("TRAIN COMPLETE",result,flush=True)
def infer():
    out=R/"inference";out.mkdir(exist_ok=True); cp=R/"training/final.pt";tr=json.loads((R/"training/metrics.json").read_text());assert tr["epochs"]==20 and tr["final_checkpoint_sha256"]==sha(cp)
    # Separate explicitly authorized scope, bound to completed checkpoint and training approval.
    doc=json.loads(TRAIN.read_text());doc.update(authorized_scopes=["test"],authorization="Explicit user instruction 2026-11-26 authorizes independent HP C4 competition inference only after final training; no upload",training_approval_sha256={"final":sha(TRAIN)},final_checkpoint_sha256=sha(cp),test_template_sha256="417de953194f8497793abf5952baac3ed0ac832570979b41af6a3a026a65a73d")
    if TEST.exists():assert json.loads(TEST.read_text())==doc
    else:atomic_json(TEST,doc)
    approval(TEST,sha(TEST),"test");assert sha(ROOT/"data/sample_submission.csv")==doc["test_template_sha256"]
    d=template();ids=d.id.tolist();assert len(ids)==14736 and len(set(ids))==14736
    ck=torch.load(cp,map_location="cpu",weights_only=True);assert ck["epoch"]==20 and ck["config"]["approval_sha256"]==sha(TRAIN) and ck["config"]["training_manifest_sha256"]==sha(M)
    net,_=new();net.restore(ck["state"]);net.eval();assert frozen_digest(net)==ck["config"]["frozen_sha256"]
    path=out/"view_logits.npy";prog=out/"progress.json";identity=dict(checkpoint_sha256=sha(cp),test_template_sha256=doc["test_template_sha256"],authorization_sha256=sha(TEST),views=[0,90,180,270],class_order=list(range(10)),batch=16)
    first=0;prior=0
    if prog.exists():
        a=json.loads(prog.read_text());assert a["identity"]==identity;first=a["completed"];prior=a["seconds"];logits=np.lib.format.open_memmap(path,mode="r+")
    else:logits=np.lib.format.open_memmap(path,mode="w+",dtype=np.float32,shape=(len(ids),4,10))
    reset();sync();t=time.perf_counter();status("test_inference",completed=first,total=len(ids))
    with torch.inference_mode():
        for j in range(first,len(ids),16):
            batch=ids[j:j+16];x=torch.stack([native_image(i,"test",MEAN,STD) for i in batch]).to(DEVICE)
            for v in range(4):
                z=net.images(torch.rot90(x,v,(-2,-1)));assert torch.isfinite(z).all();logits[j:j+len(batch),v]=z.cpu().numpy()
            if j%160==0 or j+len(batch)==len(ids):
                sync();logits.flush();a=dict(identity=identity,completed=j+len(batch),total=len(ids),seconds=prior+time.perf_counter()-t,hardware=hardware());atomic_json(prog,a);status("test_inference",**{k:a[k] for k in ("completed","total","seconds","hardware")});print("INFERENCE",a["completed"],len(ids),a["seconds"],flush=True)
    sync();dt=prior+time.perf_counter()-t
    # Same probability averaging, float32 softmax, no distribution-based adjustment.
    pp=aggregate(np.asarray(logits),"prob");assert pp.shape==(14736,10) and np.isfinite(pp).all() and np.allclose(pp.sum(1),1,atol=1e-5,rtol=0)
    prob=pd.DataFrame(pp,columns=PC);prob.insert(0,"id",ids);prob.to_csv(out/"probabilities.csv",index=False)
    np.savez_compressed(out/"view_logits.npz",ids=np.asarray(ids,dtype=str),logits=np.asarray(logits),class_order=np.arange(10),rotation_degrees=np.array([0,90,180,270]))
    provenance=dict(member="hp",scope="test",approval_sha256=sha(TEST),training_approval_sha256=sha(TRAIN),training_manifest_sha256=sha(M),training_ids_sha256=ck["config"]["training_ids_sha256"],checkpoint_sha256s=[sha(cp)],pretrained_sha256=WEIGHT,probabilities_sha256=sha(out/"probabilities.csv"),view_logits_sha256=sha(out/"view_logits.npz"),test_template_sha256=doc["test_template_sha256"],class_order=list(range(10)),images=len(ids),views=[0,90,180,270],aggregation="equal mean of four softmax probability vectors",blocks=BLOCKS,prefix_boundary=8,preprocessing=ck["config"]["preprocessing"],precision="float32",source_sha256=sources(),seconds=dt,images_per_second=len(ids)/dt,hardware=hardware(),uploaded=False)
    atomic_json(out/"provenance.json",provenance);print("INFERENCE COMPLETE",provenance,flush=True)
def finish():
    status("validation");out=R/"validated_candidate";out.mkdir(exist_ok=True);source=R/"inference/probabilities.csv"
    d=template();p=pd.read_csv(source);assert p.id.equals(d.id) and list(p.columns)==["id"]+PC
    a=checked_probs(source,d.id);sub=pd.DataFrame(dict(id=d.id,label=a.argmax(1).astype(int)));sub.to_csv(out/"submission.csv",index=False)
    report=validate(out/"submission.csv",source);assert report["valid"] and report["rows"]==14736
    z=np.load(R/"inference/view_logits.npz");assert np.array_equal(z["ids"],d.id.to_numpy(dtype=str)) and z["logits"].shape==(14736,4,10) and np.array_equal(z["class_order"],np.arange(10)) and np.array_equal(z["rotation_degrees"],[0,90,180,270])
    assert np.allclose(aggregate(z["logits"],"prob"),a,atol=1e-7,rtol=1e-7)
    report.update(checkpoint_sha256=sha(R/"training/final.pt"),training_manifest_sha256=sha(M),training_authorization_sha256=sha(TRAIN),test_authorization_sha256=sha(TEST),view_logits_verified=True,normalized_probabilities=True,exact_class_order=True)
    atomic_json(R/"submission_validation.json",report)
    tr=json.loads((R/"training/metrics.json").read_text());inf=json.loads((R/"inference/provenance.json").read_text());cache=json.loads((R/"training_prefix/metadata.json").read_text())
    assert inf["checkpoint_sha256s"]==[tr["final_checkpoint_sha256"]] and inf["training_manifest_sha256"]==sha(M) and inf["probabilities_sha256"]==report["probabilities_sha256"]
    prior=verify_prior();assert prior==json.loads((R/"prior_integrity.json").read_text())
    assert inf["approval_sha256"]==sha(TEST) and inf["training_approval_sha256"]==sha(TRAIN) and json.loads(TEST.read_text())["final_checkpoint_sha256"]==sha(R/"training/final.pt")
    files=["prior_integrity.json","final_train.csv","final_training_authorization.json","test_inference_authorization.json","environment.json","qualification.json","training_prefix/metadata.json","training/config.json","training/history.json","training/metrics.json","training/final.pt","training/last.pt","inference/probabilities.csv","inference/view_logits.npz","inference/provenance.json","validated_candidate/submission.csv","submission_validation.json"]
    rep=dict(architecture="DINOv2 ViT-B/14; last four blocks; CLS; RGB224; FP32; seed42; fixed20; C4 probability",training=tr,cache=cache,inference=inf,validation=report,submission=str(out/"submission.csv"),probabilities=str(source),manifest_sha256=sha(M),files_sha256={n:sha(R/n) for n in files},competition_f1=None,uploaded=False,limitations=["Development OOF is not competition F1; fold0 included in fitting, never scored; original clean policy excludes uncertain/corrupted examples; single fixed seed; no test-dependent tuning."])
    reproduction=R/"reproduction";reproduction.mkdir(exist_ok=True)
    for n,h in sources().items():
        target=reproduction/n;shutil.copyfile(ROOT/"src"/n,target);assert sha(target)==h;files.append(str(target.relative_to(R)))
    rep["files_sha256"]={n:sha(R/n) for n in files}
    rep["development_reference"]=dict(weighted_f1=.8037214810291377,macro_f1=.7905142947441927,paired_ci95=[.00590333428025589,.029796496472807108])
    atomic_json(R/"completion_report.json",rep)
    log=ROOT/"src/RESEARCH_LOG_HP.md";marker="## Independent HP submission V2 — measured completion"
    if marker not in log.read_text():
        with log.open("a") as f:f.write("\n\n"+marker+"\n\n"+json.dumps(rep,indent=2)+"\n\nUse of AI and External Tools: ChatGPT GPT-6.2 assisted code and execution via remote shell MCP; independent Astra 6.2 review reported by the team. Exact dependency versions in environment.json. General-purpose DINOv2 weights only; no external astronomy data or automatic Kaggle upload.\n")
    # Explicit, stable list for authenticated Dell pull. Include sources and report, no large prefix or optimizer transfer.
    names=[n for n in files if n!="training/last.pt"]+["completion_report.json"]
    atomic_json(R/"transfer_files.json",names)
    status("complete",submission_sha256=report["sha256"],probabilities_sha256=report["probabilities_sha256"]);print("VALIDATED",report,flush=True)
def main():
    torch.set_num_threads(4);assert DEVICE.type=="cuda";assert git("branch","--show-current")=="exp/hp-foundation-models"
    R.mkdir(exist_ok=True,parents=True)
    assert not (R/"completion_report.json").exists(),"completed V2 is immutable"
    try:
        d,c=init()
        if not (R/"qualification.json").exists():qualify(d)
        prepare(d)
        if not (R/"training/metrics.json").exists():train(d,c)
        if not (R/"inference/provenance.json").exists():infer()
        finish()
    except BaseException as e:status("failed",error=repr(e));raise
if __name__=="__main__":main()
