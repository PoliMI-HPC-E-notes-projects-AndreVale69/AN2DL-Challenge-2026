"""Conditional HP6 final fitting. Exact Wave5 six-block optimizer and update path.
Wait for the existing Wave5 process to exit and verify its full strict OOF gate.
No model selection on fold0/test. No automatic upload. Resume from atomic
epoch checkpoints, fold0-only prefix shard and test-view memmap.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import argparse,hashlib,json,math,time,platform,subprocess,shutil,importlib.metadata,gc
from pathlib import Path
import numpy as np,pandas as pd,torch
from hp_foundation import ROOT,OUT,MANIFEST,SPLIT,MEAN,STD,sha,git,load_image
from hp_wave2 import DEVICE,prefix,tail,backbone,seed_all,reset,sync,hardware,atomic_json,WEIGHT_HASH
from hp_wave2_train import frozen_digest,torch_atomic,EpochMonitor,tensor_batch
from hp_wave3 import PC,COLS,aggregate,score
from hp_wave5_audit import W5,ASTRA,STRICT,load_strict,cache_info
from hp_wave5_train import SPECS,new as w5new,optimizer as w5optimizer,updates as w5updates
from hp_wave2_summary import paired
from dell_wave4_contract import clean,template,checked_probs
from dell_gate_hp_native_v2 import image as native_image
from hp_independent_v1_validation import validate
R=OUT/"independent_submission_v3_hp6";REF=W5/"train/six_block/fold4";M=R/"final_train.csv";TRAIN=R/"final_training_authorization.json";TEST=R/"test_inference_authorization.json"
BLOCKS=6;MICRO=16;B=32;SEED=42;EPOCHS=20;PARAMS=42544138;WEIGHT=WEIGHT_HASH["base"];SPEC=SPECS["six_block"]
TEMPLATE="417de953194f8497793abf5952baac3ed0ac832570979b41af6a3a026a65a73d"
OLD_MANIFEST="48439e7074be921727c30c9c71a156a9934572ab82d51dc30a0fa6bcb8aa09f9"
DELL="/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/hp/received_independent_submission_v3_hp6_20261127"
def read(p):return json.loads(p.read_text())
def status(stage,**kw):
    atomic_json(R/"pipeline_status.json",dict(stage=stage,updated_at=time.strftime("%Y-%m-%d %H:%M:%S %z"),**kw))
def stable(p,value):
    if p.exists():assert read(p)==value,p
    else:atomic_json(p,value)
def digest_ids(d):return hashlib.sha256("\n".join(d.id).encode()).hexdigest()
def sources():
    names=["hp_independent_v3_hp6.py","hp_independent_v1.py","hp_independent_v2.py","hp_independent_v1_validation.py","hp_wave5_train.py","hp_wave5_audit.py","hp_wave5_pipeline.py","hp_wave4_train.py","hp_wave3_train.py","hp_wave3.py","hp_foundation.py","hp_wave2.py","hp_wave2_train.py","hp_wave2_summary.py","hp_wave1_summary.py","dell_wave4_contract.py","dell_gate_hp_native_v2.py","dell_gate_smoke_contract.py"]
    return {n:sha(ROOT/"src"/n) for n in names}
def recipe():
    c=read(REF/"config.json")
    expected=dict(spec=dict(blocks=6,pooling="cls",micro=16,mode="conventional",checkpointing=False),seed=42,epochs=20,precision="float32",effective_batch=32,accum=2,optimizer="AdamW",backbone_lr=3e-5,head_lr=.001,adapter_lr=None,lora_rank=None,lora_alpha=None,adapter_indices=[],weight_decay=.01,dropout=.1,warmup_epochs=2,schedule="Wave4 warmup+cosine",clip_grad_norm=1.,training_views="random C4",inference="C4 probability mean",prefix_boundary=6,trainable_parameters=PARAMS,no_validation_selection=True)
    for k,v in expected.items():assert c[k]==v,(k,c[k],v)
    assert SPEC==c["spec"] and c["source_sha256"]==sha(ROOT/"src/hp_wave5_train.py")
    assert c["pretrained"]["checkpoint_sha256"]==WEIGHT and c["pretrained"]["revision"]=="7764ea0f912e53c92e82eb78a2a1631e92725fc8"
    assert c["strict_manifest_sha256"]==sha(STRICT)
    p,m,_,_=cache_info(6);assert m["prefix_sha256"]==c["prefix_sha256"]
    assert sha(REF/"final.pt")==read(REF/"metrics.json")["checkpoint_sha256"]
    assert sha(W5/"qualification/six_block/qualification.json")==c["qualification_sha256"]
    return c
def prior_integrity():
    a={}
    for name in ("independent_submission_v1","independent_submission_v2"):
        root=OUT/name;r=read(root/"completion_report.json")
        for n,h in r["files_sha256"].items():assert sha(root/n)==h,(name,n)
        a[name]=r["files_sha256"]
    root=OUT/"heterogeneous_submission_v3";m=read(root/"transfer_manifest.json")
    for n,h in m.items():assert sha(root/n)==h,n
    a[root.name]=m
    return a
def astra_hashes():
    expected={n:h for h,n in (line.split("  ",1) for line in (ASTRA/"SHA256SUMS").read_text().splitlines() if line.strip())}
    names=["research_report.md","results.json","manifests/inventory.csv","manifests/duplicate_veto_dev.csv","artifacts/group_source.csv","config/duplicate_firewall.json","tables/guard_reasons.json"]
    for n in names:assert sha(ASTRA/n)==expected[n],n
    return {n:expected[n] for n in names}
def preflight():
    R.mkdir(exist_ok=True);c=recipe();p=read(W5/"protocol.json")
    for n,h in p["source_sha256"].items():assert sha(ROOT/"src"/n)==h,n
    assert p["strict_manifest_sha256"]==sha(STRICT)
    # CPU-only preparation; do not inspect locked labels or use final data until gate.
    ast=astra_hashes();d=load_strict();a=pd.read_csv(ASTRA/"manifests/inventory.csv",usecols=["id","fold","clean","conflicting_source","acquisition_family","guard"])
    dev=a[a.fold.ne(0)&a.clean].copy();bad=dev[dev.conflicting_source];assert len(dev)==2382 and len(bad)==6 and len(d)==2104 and len(set(dev.id)-set(d.id)-set(bad.id))==272
    stable(R/"preflight.json",dict(recipe_sha256=sha(REF/"config.json"),protocol_sha256=sha(W5/"protocol.json"),sources=sources(),astra_sha256=ast,strict_manifest_sha256=sha(STRICT),final_membership_policy="Use only original V1 conservative-clean rows. Remove every clean observation in any inferred acquisition family with unresolved discordant clean supplied labels (including any already flagged by Astra); reinstate otherwise approved clean observations excluded solely for development/locked-relative isolation. Do not select a representative or relabel. Do not adopt dataset v2. All folds in authorized final fitting only, never evaluated. Family count is inferred, not catalogue truth.",known_dev_conflicting_ids=sorted(bad.id.tolist()),known_dev_family_isolation_exclusions=272,expected_final_count_if_no_additional_conflicts=2979,authorization="User 2026-11-26 explicitly authorizes HP6 final fitting and test inference ONLY after existing Wave5 confirmation gate passes and GPU workload ends. No upload.",ensemble_policy="Deliver HP6 probabilities and provenance only. Fixed 50/50 or 50/25/25 diagnostics may be evaluated on matching strict X58 OOF when available; no test weight tuning."))
    print("PREFLIGHT PASS; awaiting Wave5 confirmation",flush=True)
def confirmation():
    p=read(W5/"protocol.json");g=p["gates"];dec=read(W5/"decisions.json");assert dec["six_block"]["comparison"]["screen_pass"] and "six_block" in dec["promotion_policy"]["promoted"]
    d=load_strict();results={};frames={}
    for name in ("hp4_control","six_block"):
        aa=[];mm=[]
        for f in (1,2,3,4):
            root=W5/"train"/name/f"fold{f}";c=read(root/"config.json");m=read(root/"metrics.json")
            assert c["strict_manifest_sha256"]==sha(STRICT) and c["seed"]==42 and c["epochs"]==20 and c["no_validation_selection"]
            assert c["source_sha256"]==sha(ROOT/"src/hp_wave5_train.py") and c["spec"]==SPECS[name]
            assert sha(root/"final.pt")==m["checkpoint_sha256"] and len(read(root/"history.json"))==20
            tr=pd.read_csv(root/"training_membership.csv");va=pd.read_csv(root/"evaluation_membership.csv")
            assert tr.equals(d[d.fold.ne(f)].reset_index(drop=True)) and va.equals(d[d.fold.eq(f)].reset_index(drop=True))
            assert m["frozen_unchanged"] and m["restore_exact"] and m["training_exposures"]==20*len(tr) and m["optimizer_updates"]==20*math.ceil(len(tr)/32)
            a=pd.read_csv(root/"probabilities.csv");assert a[COLS].equals(va[COLS]);z=a[PC].to_numpy();assert np.isfinite(z).all() and (z>=0).all() and np.allclose(z.sum(1),1,atol=1e-5,rtol=0)
            s=score(va,z);assert abs(s["weighted_f1"]-m["weighted_f1"])<1e-12
            a["prediction"]=z.argmax(1);aa.append(a);mm.append(dict(fold=f,weighted_f1=s["weighted_f1"],macro_f1=s["macro_f1"],config_sha256=sha(root/"config.json"),probabilities_sha256=sha(root/"probabilities.csv"),checkpoint_sha256=m["checkpoint_sha256"]))
        a=pd.concat(aa).set_index("id").loc[d.id].reset_index();assert a[COLS].equals(d[COLS]);frames[name]=a;s=score(d,a[PC].to_numpy());results[name]=dict(weighted_f1=s["weighted_f1"],macro_f1=s["macro_f1"],nll=s["nll"],ece15=s["ece15"],folds=mm,mean123=float(np.mean([x["weighted_f1"] for x in mm[:3]])))
    a,b=results["six_block"],results["hp4_control"];delta=a["weighted_f1"]-b["weighted_f1"];better=sum(x["weighted_f1"]>y["weighted_f1"] for x,y in zip(a["folds"][:3],b["folds"][:3]))
    ci=paired(frames["six_block"],frames["hp4_control"],d.set_index("id"))
    screen=dec["six_block"]["comparison"]
    passed=bool(delta>=g["confirmation_min_pooled_delta"] and a["macro_f1"]>=b["macro_f1"]-g["macro_max_drop"] and better>=g["confirmation_min_better_folds_123"] and a["mean123"]>b["mean123"] and screen["screen_pass"])
    summary={x["experiment"]:x for x in read(W5/"oof_summary.json")};assert summary["six_block"]["confirmed_standalone_gain"]==passed and abs(summary["six_block"]["weighted_f1"]-a["weighted_f1"])<1e-12
    record=dict(passed=passed,strict_manifest_sha256=sha(STRICT),protocol_sha256=sha(W5/"protocol.json"),wave5_oof_summary_sha256=sha(W5/"oof_summary.json"),wave5_decisions_sha256=sha(W5/"decisions.json"),results=results,pooled_delta=delta,confirmation_better_folds123=better,paired=ci,screen=screen,criteria=g,limitations="Single fixed seed; strict OOF excludes locked relatives; final fitting population differs; no leaderboard optimization; strict X58 complementarity not a prerequisite in user's explicit HP6 authorization.")
    stable(R/"confirmation.json",record);return record
def wait_wave5(pid,startticks):
    """Only the original controller can release the GPU; also check CUDA process list.
    A controller crash or failed final report blocks automatic promotion.
    """
    status("waiting_wave5",wave5_job="00246d8b",pid=pid)
    deadline=time.monotonic()+14*3600
    while time.monotonic()<deadline:
        pp=Path(f"/proc/{pid}/stat");alive=False
        if pp.exists():
            try:
                s=pp.read_text().rsplit(")",1)[1].split();alive=s[0]!="Z" and s[19]==startticks
            except FileNotFoundError:pass
        state=read(W5/"pipeline_status.json")
        if state["stage"]=="failed":raise RuntimeError("Wave5 failed: "+str(state))
        if not alive:
            assert state["stage"]=="primary_complete",("Wave5 stopped without successful completion",state)
            break
        print("WAIT WAVE5",state,flush=True);time.sleep(60)
    else:raise TimeoutError("Wave5 completion")
    c=confirmation()
    if not c["passed"]:status("not_promoted",confirmation=c);return False
    # Desktop CUDA context is small; block any substantive compute process.
    while time.monotonic()<deadline:
        q=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory","--format=csv,noheader,nounits"],text=True)
        heavy=[]
        for line in q.strip().splitlines():
            fields=line.split(",");assert len(fields)==2
            if not fields[1].strip().isdigit() or int(fields[1])>128:heavy.append(line)
        if not heavy:return True
        status("waiting_gpu_idle",other_compute=heavy);time.sleep(60)
    raise TimeoutError("GPU idle gate")
def manifest():
    # First use of fold0 labels in this runner, AFTER architecture freeze and promotion.
    assert read(R/"confirmation.json")["passed"]
    old=OUT/"independent_submission_v2/final_train.csv";assert sha(old)==OLD_MANIFEST
    d=clean();assert pd.read_csv(old).equals(d)
    a=pd.read_csv(ASTRA/"manifests/inventory.csv");assert a.id.is_unique and len(a)==4328
    q=a.set_index("id").loc[d.id].reset_index();assert q.clean.all() and np.array_equal(q.fold,d.fold) and np.array_equal(q.group,d.group)
    assert np.array_equal(q[q.fold.ne(0)].label.astype(int),d[d.fold.ne(0)].label)
    z=d.copy();z["acquisition_family"]=q.acquisition_family;z["safety_guard"]=q.guard;assert z.acquisition_family.notna().all()
    fam=set(z.groupby("acquisition_family").label.nunique().loc[lambda v:v>1].index)|set(z.loc[q.conflicting_source,"acquisition_family"])
    conflict=z.acquisition_family.isin(fam);assert set(read(R/"preflight.json")["known_dev_conflicting_ids"])<=set(z.loc[conflict,"id"])
    approved=z[~conflict].reset_index(drop=True);assert approved.groupby("acquisition_family").label.nunique().max()==1
    strict=load_strict();assert set(strict.id)<=set(approved.id)
    # All 4328 original labelled records accounted for. No added labels or data.
    ledger=a[["id","fold","disposition","clean","acquisition_family","guard"]].copy()
    ledger["included"]=ledger.id.isin(approved.id)
    ledger["reason"]=np.where(ledger.included,"approved original clean",np.where(ledger.id.isin(z.loc[conflict,"id"]),"unresolved conflicting clean source labels; all family members excluded","historical nonclean: "+ledger.disposition.astype(str)))
    for path,frame in [(M,approved[COLS]),(R/"final_membership_with_families.csv",approved),(R/"membership_ledger.csv",ledger)]:
        if path.exists():assert pd.read_csv(path).equals(frame.reset_index(drop=True)),path
        else:frame.to_csv(path,index=False)
    rec=dict(previous_count=len(d),training_count=len(approved),independent_inferred_families=int(approved.acquisition_family.nunique()),safety_groups=int(approved.safety_guard.nunique()),development_count=int(approved.fold.ne(0).sum()),fold0_training_only_count=int(approved.fold.eq(0).sum()),reinstated_dev_isolation_only_count=len(set(approved.loc[approved.fold.ne(0),"id"])-set(strict.id)),excluded_conflicting_ids=sorted(z.loc[conflict,"id"].tolist()),conflicting_families=sorted(map(int,fam)),class_distribution={str(k):int(v) for k,v in approved.label.value_counts().sort_index().items()},manifest_sha256=sha(M),family_manifest_sha256=sha(R/"final_membership_with_families.csv"),ledger_sha256=sha(R/"membership_ledger.csv"),previous_manifest_sha256=OLD_MANIFEST,original_manifest_sha256=sha(MANIFEST),original_split_sha256=sha(SPLIT),policy=read(R/"preflight.json")["final_membership_policy"],astra_sha256=astra_hashes())
    stable(R/"membership_report.json",rec);print("FINAL MEMBERSHIP",rec,flush=True);return approved[COLS].reset_index(drop=True)
def authorize(d,c):
    doc=dict(status="TEAM_APPROVED",authorized_scopes=["final"],authorization="User conditional instruction 2026-11-26, verified Wave5 promotion; no fold0 scoring, test tuning or upload",confirmation_sha256=sha(R/"confirmation.json"),preflight_sha256=sha(R/"preflight.json"),membership_report_sha256=sha(R/"membership_report.json"),training_manifest_sha256=sha(M),training_ids_sha256=digest_ids(d),train_count=len(d),split_sha256=sha(SPLIT),manifest_sha256=sha(MANIFEST),primary_metric="weighted_f1",weights={"hp":1.},recipe=c,source_sha256=sources())
    assert doc["source_sha256"]==read(R/"preflight.json")["sources"];stable(TRAIN,doc)
def new():
    net,meta=w5new(SPEC);assert sum(p.numel() for p in net.parameters() if p.requires_grad)==PARAMS
    assert [any(p.requires_grad for p in b.parameters()) for b in net.model.blocks]==[False]*6+[True]*6 and all(not p.requires_grad for p in net.model.norm.parameters())
    return net,meta
def dev_cache():
    p,m,ids,z=cache_info(6);assert sha(p/"prefix.npy")==m["prefix_sha256"];return p,m,ids,z
class ShardedInput:
    """Preserve original row order for mixed dev/outer microbatches. No duplicate cache."""
    def __init__(self,d,devinfo,outer=None,outer_ids=None):
        _,_,ids,self.dev=devinfo;self.di=pd.Index(ids.id).get_indexer(d.id);self.outer=outer
        self.oi=pd.Index(outer_ids.id).get_indexer(d.id) if outer_ids is not None else np.full(len(d),-1)
        assert ((self.di>=0)^(self.oi>=0)).all()
    def __call__(self,net,ii,views):
        z=np.empty((len(ii),257,768),np.float32);k=self.di[ii]>=0
        if k.any():z[k]=self.dev[self.di[ii[k]],views[k]]
        if (~k).any():z[~k]=self.outer[self.oi[ii[~k]],views[~k]]
        return torch.from_numpy(z).to(DEVICE)
def qualify(d,info):
    status("qualification");seed_all(42);net,_=new();net.eval();strict=load_strict();sub=strict[strict.fold.ne(4)].iloc[:16];_,m,ids,cache=info;ix=pd.Index(ids.id).get_indexer(sub.id)
    a=torch.stack([load_image(i,224) for i in sub.id]);b=torch.stack([native_image(i,"development",MEAN,STD) for i in sub.id]);assert torch.equal(a,b)
    x=a.to(DEVICE);errors=[];full_errors=[]
    with torch.no_grad():
        for v in range(4):
            y=torch.rot90(x,v,(-2,-1));z=prefix(net.model,y,6);f=net.model.forward_features(y);t=tail(net.model,z,6)
            cached=torch.from_numpy(np.array(cache[ix,v],copy=True)).to(DEVICE);assert torch.allclose(cached,z,atol=2e-5,rtol=2e-5)
            errors.append(float((cached-z).abs().max()));full_errors.append(float((t[:,0]-f["x_norm_clstoken"]).abs().max()));assert torch.equal(t[:,0],f["x_norm_clstoken"]) and torch.equal(t[:,1:],f["x_norm_patchtokens"])
    ck=torch.load(REF/"final.pt",map_location="cpu",weights_only=True);assert ck["epoch"]==20 and ck["config"]==recipe();net.restore(ck["state"]);net.eval()
    replay=pd.read_csv(REF/"probabilities.csv").iloc[:16];ri=pd.Index(ids.id).get_indexer(replay.id)
    with torch.inference_mode():logits=np.stack([net(tensor_batch(cache,ri,np.full(len(ri),v),DEVICE)).cpu().numpy() for v in range(4)],1)
    p=aggregate(logits,"prob");err=float(np.abs(p-replay[PC].to_numpy()).max());assert np.allclose(p,replay[PC].to_numpy(),atol=2e-5,rtol=2e-5)
    # Realistic updates, exact training code, actual final schedule and final remainder batch.
    del x,a,b,z,f,t,cached,ck;gc.collect();torch.cuda.empty_cache()
    net.train();initial=net.train_state();frozen=frozen_digest(net);opt,sch,steps=w5optimizer(net,len(d),SPEC);assert [g["initial_lr"] for g in opt.param_groups]==[3e-5,.001]
    strict_train=strict[strict.fold.ne(4)].reset_index(drop=True);inp=ShardedInput(strict_train,info);rng=np.random.default_rng(1942);reset();sync();start=time.perf_counter();losses=[]
    for n in [32,32,32,32,len(d)%32 or 32]:
        ii=rng.choice(len(strict_train),n,replace=False);v=rng.integers(0,4,n);ls,ex=w5updates(net,inp,strict_train,ii,v,opt,sch,MICRO);assert ex==n;losses.append(ls/n)
    sync();h=hardware();assert h["peak_reserved_mib"]<torch.cuda.get_device_properties(0).total_memory/2**20-256 and h["device_used_mib"]<3900
    assert frozen_digest(net)==frozen and all((p!=initial[k]).any() for k,p in net.train_state().items())
    state=net.train_state();cp=R/"qualification_checkpoint.pt";torch_atomic(dict(state=state,optimizer=opt.state_dict(),scheduler=sch.state_dict()),cp);r=torch.load(cp,map_location="cpu",weights_only=True);net.restore(initial);net.restore(r["state"]);opt.load_state_dict(r["optimizer"]);sch.load_state_dict(r["scheduler"]);assert all(torch.equal(p,state[k]) for k,p in net.train_state().items())
    atomic_json(R/"qualification.json",dict(passed=True,scope="strict development training rows; held-out fold4 replay only; no fold0 evaluation",trainable_parameters=PARAMS,microbatch=16,accumulation=2,effective_batch=32,optimizer_updates=5,losses=losses,seconds=time.perf_counter()-start,hardware=h,frozen_unchanged=True,restoration_exact=True,prefix_max_abs=max(errors),direct_cls_max_abs=max(full_errors),wave5_probability_replay_max_abs=err,reference_config_sha256=sha(REF/"config.json"),qualification_checkpoint_sha256=sha(cp)))
def prepare(d,info):
    status("final_prefix_cache");out=R/"training_prefix";out.mkdir(exist_ok=True);path=out/"fold0_prefix.npy";outer=d[d.fold.eq(0)].reset_index(drop=True);assert len(outer)>0
    _,cm,ids,_=info;assert set(d[d.fold.ne(0)].id)<=set(ids.id)
    if (out/"metadata.json").exists():
        m=read(out/"metadata.json");assert m["sha256"]==sha(path) and m["ids_sha256"]==sha(out/"fold0_ids.csv") and pd.read_csv(out/"fold0_ids.csv").equals(outer) and m["training_manifest_sha256"]==sha(M) and m["source_prefix_sha256"]==cm["prefix_sha256"];return m
    shape=(len(outer),4,257,768);need=math.prod(shape)*4;free=shutil.disk_usage(out).free;assert free>need+6*2**30,"insufficient storage"
    identity=dict(training_manifest_sha256=sha(M),ids_digest=digest_ids(outer),pretrained_sha256=WEIGHT,boundary=6,shape=list(shape),precision="float32",views=[0,90,180,270],source_prefix_sha256=cm["prefix_sha256"])
    prog=out/"progress.json";first=0;elapsed=0.
    if prog.exists():
        old=read(prog);assert old["identity"]==identity;first=old["completed"];elapsed=old["seconds"];p=np.lib.format.open_memmap(path,mode="r+");assert p.shape==shape and p.dtype==np.float32
    else:p=np.lib.format.open_memmap(path,mode="w+",dtype=np.float32,shape=shape)
    model,_=backbone("base");model=model.to(DEVICE).eval();reset();sync();t=time.perf_counter()
    with torch.inference_mode():
        for j in range(first,len(outer),16):
            x=torch.stack([load_image(i,224) for i in outer.id.iloc[j:j+16]]).to(DEVICE)
            for v in range(4):
                z=prefix(model,torch.rot90(x,v,(-2,-1)),6);assert torch.isfinite(z).all();p[j:j+len(x),v]=z.cpu().numpy()
            p.flush();sync();atomic_json(prog,dict(identity=identity,completed=j+len(x),seconds=elapsed+time.perf_counter()-t,hardware=hardware()));print("PREFIX",j+len(x),len(outer),flush=True)
    outer.to_csv(out/"fold0_ids.csv",index=False);m=dict(**identity,sha256=sha(path),ids_sha256=sha(out/"fold0_ids.csv"),reused_development_rows=int(d.fold.ne(0).sum()),new_fold0_training_rows=len(outer),new_cache_bytes=path.stat().st_size,reused_cache_bytes=cm["bytes"],seconds=elapsed+time.perf_counter()-t,free_before_bytes=free,free_after_bytes=shutil.disk_usage(out).free,hardware=hardware(),preprocessing=cm["preprocessing"],source_revision=cm["model"]["revision"])
    atomic_json(out/"metadata.json",m);return m
def train(d,c,info,cache):
    out=R/"training";out.mkdir(exist_ok=True);outer=pd.read_csv(R/"training_prefix/fold0_ids.csv");p=np.load(R/"training_prefix/fold0_prefix.npy",mmap_mode="r");inp=ShardedInput(d,info,p,outer)
    seed_all(42);net,meta=new();opt,sch,steps=w5optimizer(net,len(d),SPEC);initial=net.train_state();frozen=frozen_digest(net)
    cfg=dict(**{k:v for k,v in c.items() if k not in ("experiment","fold","train_count","evaluation_count","train_ids_sha256","eval_ids_sha256","qualification_sha256","source_sha256","prefix_sha256")},experiment="HP-independent-v3-hp6",fold=None,scope="final",train_count=len(d),training_manifest_sha256=sha(M),training_ids_sha256=digest_ids(d),approval_sha256=sha(TRAIN),source_sha256=sources(),qualification_sha256=sha(R/"qualification.json"),prefix_sha256=cache["source_prefix_sha256"],outer_prefix_sha256=cache["sha256"],frozen_sha256=frozen,preprocessing=cache["preprocessing"],checkpoint_policy="fixed epoch20; no validation or test selection")
    stable(out/"config.json",cfg);hist=[];first=0;last=out/"last.pt"
    if last.exists():
        ck=torch.load(last,map_location="cpu",weights_only=True);assert ck["config"]==cfg;net.restore(ck["state"]);opt.load_state_dict(ck["optimizer"]);sch.load_state_dict(ck["scheduler"]);hist=ck["history"];first=ck["epoch"];assert first==len(hist) and 0<=first<=20;del ck
    for ep in range(first,20):
        # Identical seed, order, random C4 and gradient accumulation to Wave5 fit().
        seed_all(42+ep+1000);rng=np.random.default_rng(42+ep+1000);ii=rng.permutation(len(d));views=rng.integers(0,4,len(ii));net.train();reset();sync();mon=EpochMonitor(True);mon.start();t=time.perf_counter()
        ls,ex=w5updates(net,inp,d,ii,views,opt,sch,16);sync();secs=time.perf_counter()-t;h=hardware();h.update(mon.finish());assert ex==len(d)
        rec=dict(epoch=ep+1,train_loss=ls/ex,seconds=secs,exposures=ex,optimizer_updates=steps,images_per_second=ex/secs,hardware=h,lrs=[g["lr"] for g in opt.param_groups]);hist.append(rec)
        torch_atomic(dict(state=net.train_state(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),epoch=ep+1,history=hist,config=cfg),last);atomic_json(out/"history.json",hist);status("training",epoch=ep+1,total_epochs=20,latest=rec);print("TRAIN",rec,flush=True)
        # Stop safely at an epoch boundary if cooling/storage margin is lost; resume same state.
        assert h.get("temperature_max_c",0)<92,"GPU thermal safety stop; resume after cooling"
        assert shutil.disk_usage(out).free>3*2**30,"disk safety stop"
    assert frozen_digest(net)==frozen and all((v!=initial[k]).any() for k,v in net.train_state().items());torch_atomic(dict(state=net.train_state(),epoch=20,config=cfg),out/"final.pt")
    ck=torch.load(out/"final.pt",map_location="cpu",weights_only=True);net.restore(ck["state"]);assert all(torch.equal(v,ck["state"][k]) for k,v in net.train_state().items())
    atomic_json(out/"metrics.json",dict(training_seconds=sum(x["seconds"] for x in hist),final_training_loss=hist[-1]["train_loss"],peak_allocated_mib=max(x["hardware"]["peak_allocated_mib"] for x in hist),peak_reserved_mib=max(x["hardware"]["peak_reserved_mib"] for x in hist),temperature_max_c=max(x["hardware"].get("temperature_max_c",0) for x in hist),peak_host_rss_mib=max(x["hardware"]["cpu_max_rss_mib"] for x in hist),training_exposures=sum(x["exposures"] for x in hist),optimizer_updates=sum(x["optimizer_updates"] for x in hist),final_checkpoint_sha256=sha(out/"final.pt"),last_checkpoint_sha256=sha(last),frozen_unchanged=True,restoration_exact=True,epochs=20,training_count=len(d),trainable_parameters=PARAMS))
def infer():
    out=R/"inference";out.mkdir(exist_ok=True);cp=R/"training/final.pt";tr=read(R/"training/metrics.json");assert tr["epochs"]==20 and sha(cp)==tr["final_checkpoint_sha256"]
    stable(TEST,dict(status="TEAM_APPROVED",authorized_scopes=["test"],authorization="User conditional instruction 2026-11-26: HP6 final test inference after successful final training; no upload",training_approval_sha256=sha(TRAIN),confirmation_sha256=sha(R/"confirmation.json"),final_checkpoint_sha256=sha(cp),training_manifest_sha256=sha(M),test_template_sha256=TEMPLATE,source_sha256=sources()))
    assert sha(ROOT/"data/sample_submission.csv")==TEMPLATE;d=template();ids=d.id.tolist();assert len(ids)==len(set(ids))==14736
    ck=torch.load(cp,map_location="cpu",weights_only=True);assert ck["epoch"]==20 and ck["config"]["approval_sha256"]==sha(TRAIN) and ck["config"]["training_manifest_sha256"]==sha(M)
    net,_=new();net.restore(ck["state"]);net.eval();assert frozen_digest(net)==ck["config"]["frozen_sha256"]
    path=out/"view_logits.npy";prog=out/"progress.json";identity=dict(checkpoint_sha256=sha(cp),test_template_sha256=TEMPLATE,authorization_sha256=sha(TEST),views=[0,90,180,270],class_order=list(range(10)),batch=16)
    first=0;prior=0.;prior_hw={}
    if prog.exists():
        a=read(prog);assert a["identity"]==identity;first=a["completed"];prior=a["seconds"];prior_hw=a["hardware"];logits=np.lib.format.open_memmap(path,mode="r+");assert logits.shape==(14736,4,10) and logits.dtype==np.float32
    else:logits=np.lib.format.open_memmap(path,mode="w+",dtype=np.float32,shape=(14736,4,10))
    def predict(batch):
        x=torch.stack([native_image(i,"test",MEAN,STD) for i in batch]).to(DEVICE)
        return np.stack([net.images(torch.rot90(x,v,(-2,-1))).cpu().numpy() for v in range(4)],1)
    reset();sync();t=time.perf_counter();status("test_inference",completed=first,total=len(ids));mon=EpochMonitor(True);mon.start()
    with torch.inference_mode():
        for j in range(first,len(ids),16):
            batch=ids[j:j+16];z=predict(batch);assert np.isfinite(z).all();logits[j:j+len(batch)]=z
            if j%160==0 or j+len(batch)==len(ids):
                sync();logits.flush();h=hardware()
                for k in ("peak_allocated_mib","peak_reserved_mib","cpu_max_rss_mib","temperature_c"):h[k]=max(h.get(k,0),prior_hw.get(k,0))
                a=dict(identity=identity,completed=j+len(batch),total=len(ids),seconds=prior+time.perf_counter()-t,hardware=h);atomic_json(prog,a);status("test_inference",completed=a["completed"],total=len(ids),seconds=a["seconds"],hardware=h);print("INFERENCE",a["completed"],len(ids),flush=True);assert h.get("temperature_c",0)<92,"GPU thermal safety stop"
        sync();dt=prior+time.perf_counter()-t;h=hardware();h.update(mon.finish())
        # Recompute a predeclared spread of 16 official rows from raw images; no labels/statistics.
        indices=np.linspace(0,len(ids)-1,16,dtype=int);z=predict([ids[i] for i in indices]);err=float(np.abs(z-logits[indices]).max());assert np.allclose(z,logits[indices],atol=2e-5,rtol=2e-5)
    for k in ("peak_allocated_mib","peak_reserved_mib","cpu_max_rss_mib"):h[k]=max(h.get(k,0),prior_hw.get(k,0))
    h["temperature_max_c"]=max(h.get("temperature_max_c",0),prior_hw.get("temperature_c",0))
    pp=aggregate(np.asarray(logits),"prob");assert pp.shape==(14736,10) and np.isfinite(pp).all() and (pp>=0).all() and np.allclose(pp.sum(1),1,atol=1e-5,rtol=0)
    prob=pd.DataFrame(pp,columns=PC);prob.insert(0,"id",ids);prob.to_csv(out/"probabilities.csv",index=False)
    np.savez_compressed(out/"view_logits.npz",ids=np.asarray(ids,dtype=str),logits=np.asarray(logits),class_order=np.arange(10),rotation_degrees=np.array([0,90,180,270]))
    atomic_json(out/"provenance.json",dict(member="hp6",scope="test",approval_sha256=sha(TEST),training_approval_sha256=sha(TRAIN),training_manifest_sha256=sha(M),training_ids_sha256=ck["config"]["training_ids_sha256"],checkpoint_sha256s=[sha(cp)],pretrained_sha256=WEIGHT,probabilities_sha256=sha(out/"probabilities.csv"),view_logits_sha256=sha(out/"view_logits.npz"),test_template_sha256=TEMPLATE,class_order=list(range(10)),images=len(ids),views=[0,90,180,270],aggregation="equal mean of four softmax probability vectors",blocks=6,prefix_boundary=6,preprocessing=ck["config"]["preprocessing"],precision="float32",source_sha256=sources(),seconds=dt,images_per_second=len(ids)/dt,hardware=h,replay=dict(rows=16,indices=indices.tolist(),max_abs_logit_error=err,passed=True),uploaded=False))
def finish():
    status("validation");out=R/"validated_candidate";out.mkdir(exist_ok=True);src=R/"inference/probabilities.csv";d=template();a=checked_probs(src,d.id);p=pd.read_csv(src);assert p.id.equals(d.id) and list(p)==["id"]+PC
    pd.DataFrame(dict(id=d.id,label=a.argmax(1).astype(int))).to_csv(out/"submission.csv",index=False)
    v=validate(out/"submission.csv",src);assert v["valid"] and v["rows"]==14736
    z=np.load(R/"inference/view_logits.npz");assert np.array_equal(z["ids"],d.id.to_numpy(dtype=str)) and z["logits"].shape==(14736,4,10) and np.array_equal(z["class_order"],np.arange(10)) and np.array_equal(z["rotation_degrees"],[0,90,180,270]) and np.allclose(aggregate(z["logits"],"prob"),a,atol=1e-7,rtol=1e-7)
    tr=read(R/"training/metrics.json");inf=read(R/"inference/provenance.json");assert inf["replay"]["passed"] and inf["checkpoint_sha256s"]==[tr["final_checkpoint_sha256"]] and inf["approval_sha256"]==sha(TEST) and inf["training_approval_sha256"]==sha(TRAIN) and inf["training_manifest_sha256"]==sha(M) and inf["probabilities_sha256"]==v["probabilities_sha256"] and sha(R/"training/final.pt")==tr["final_checkpoint_sha256"]
    assert prior_integrity()==read(R/"prior_integrity.json")
    v.update(checkpoint_sha256=tr["final_checkpoint_sha256"],training_manifest_sha256=sha(M),training_authorization_sha256=sha(TRAIN),test_authorization_sha256=sha(TEST),view_logits_verified=True,replay=inf["replay"],max_row_sum_error=float(np.abs(a.sum(1)-1).max()),exact_class_order=True);atomic_json(R/"submission_validation.json",v)
    files=["preflight.json","confirmation.json","prior_integrity.json","final_train.csv","final_membership_with_families.csv","membership_ledger.csv","membership_report.json","final_training_authorization.json","test_inference_authorization.json","environment.json","qualification.json","training_prefix/metadata.json","training_prefix/fold0_ids.csv","training/config.json","training/history.json","training/metrics.json","training/final.pt","training/last.pt","inference/probabilities.csv","inference/view_logits.npz","inference/provenance.json","validated_candidate/submission.csv","submission_validation.json"]
    rep=R/"reproduction";rep.mkdir(exist_ok=True)
    for n,h in sources().items():
        shutil.copyfile(ROOT/"src"/n,rep/n);assert sha(rep/n)==h;files.append("reproduction/"+n)
    (R/"reproduce.md").write_text("Run from the HP worktree using uv run --locked --no-sync python -u src/hp_independent_v3_hp6.py --resume. Requires the verified original Wave5 completion, prior pinned source files, original data, strict manifest, block6 development cache and authorized final manifest. Resume uses exact epoch checkpoints, prefix shard and inference memmap. New independent repetition must use a fresh output directory. No Kaggle upload.\n");files.append("reproduce.md")
    report=dict(architecture="DINOv2 ViT-B/14, last six blocks, CLS, seed42, FP32, micro16 accum2, fixed20, C4 probability average",development_reference=read(R/"confirmation.json"),membership=read(R/"membership_report.json"),training=tr,cache=read(R/"training_prefix/metadata.json"),inference=inf,validation=v,submission=str(out/"submission.csv"),probabilities=str(src),dell_submission=DELL+"/validated_candidate/submission.csv",dell_probabilities=DELL+"/inference/probabilities.csv",manifest_sha256=sha(M),files_sha256={n:sha(R/n) for n in files},competition_f1=None,uploaded=False,limitations=["Strict OOF is not public test F1; final training population reinstates clean cross-fold relatives only after promotion. Single seed; no strict X58 blend claim without compatible OOF. No RGB permutations or test adaptation. Source-family count inferred."])
    atomic_json(R/"completion_report.json",report)
    log=ROOT/"src/RESEARCH_LOG_HP.md";marker="## Independent HP6 submission V3 — measured completion"
    if marker not in log.read_text():
        with log.open("a") as f:f.write("\n\n"+marker+"\n\n"+json.dumps(report,indent=2)+"\n\nAI assistance: ChatGPT GPT-6.2 via MCP shell; previous Astra data audit and Wave5 sources pinned. No external data, new pretrained weights or automatic submission.\n")
    names=[n for n in files if n!="training/last.pt"]+["completion_report.json"];atomic_json(R/"artifact_manifest.json",{n:sha(R/n) for n in names});names.append("artifact_manifest.json");atomic_json(R/"transfer_files.json",names)
    status("complete",submission_sha256=v["sha256"],probabilities_sha256=v["probabilities_sha256"]);print("COMPLETE",v,flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--preflight",action="store_true");ap.add_argument("--wait-pid",type=int);ap.add_argument("--startticks");ap.add_argument("--resume",action="store_true");a=ap.parse_args();torch.set_num_threads(4)
    assert git("branch","--show-current")=="exp/hp-foundation-models";R.mkdir(exist_ok=True)
    if a.preflight:preflight();return
    assert DEVICE.type=="cuda";assert not (R/"completion_report.json").exists(),"completed candidate immutable"
    # Prevent two final runners even during waiting/resume.
    import fcntl
    with (R/"execution.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            preflight()
            if a.wait_pid:
                if not wait_wave5(a.wait_pid,a.startticks):return
            else:
                assert a.resume and read(W5/"pipeline_status.json")["stage"]=="primary_complete"
                assert confirmation()["passed"]
                q=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory","--format=csv,noheader,nounits"],text=True)
                assert all(line.split(",")[1].strip().isdigit() and int(line.split(",")[1])<=128 for line in q.strip().splitlines()),"GPU busy"
            c=recipe();stable(R/"prior_integrity.json",prior_integrity());d=manifest();authorize(d,c)
            if not (R/"environment.json").exists():atomic_json(R/"environment.json",dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),capability=list(torch.cuda.get_device_capability()),git_revision=git("rev-parse","HEAD"),uv_lock_sha256=sha(ROOT/"uv.lock"),packages=sorted([{"name":x.metadata["Name"],"version":x.version} for x in importlib.metadata.distributions()],key=lambda x:x["name"].lower()),ai_assistance="ChatGPT GPT-6.2 via remote shell MCP"))
            info=dev_cache()
            if not (R/"qualification.json").exists():qualify(d,info);gc.collect();torch.cuda.empty_cache()
            cache=prepare(d,info);gc.collect();torch.cuda.empty_cache()
            if not (R/"training/metrics.json").exists():train(d,c,info,cache);gc.collect();torch.cuda.empty_cache()
            if not (R/"inference/provenance.json").exists():infer();gc.collect();torch.cuda.empty_cache()
            finish()
        except BaseException as e:status("failed",error=repr(e));raise
if __name__=="__main__":main()
