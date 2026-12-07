"""Sequential grouped learning curves. Strict folds only. No scientific time cutoff.
Historical Wave11 immutable; wait for its lock. Archive newly generated checkpoint
bytes directly to Dell, preserving all historical evidence and local disk reserve.
"""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="4"
import sys,time,json,hashlib,shutil,fcntl,math,subprocess,traceback,argparse,io,gc
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
from hp_foundation import ROOT,OUT,sha
from hp_wave5_audit import W5,STRICT,ASTRA,load_strict,cache_info
from hp_wave5_train import new,SPECS,check_gradients,enrich
from hp_wave2 import DEVICE,seed_all,reset,sync,hardware,backbone,prefix,tail
from hp_wave2_train import tensor_batch,torch_atomic,EpochMonitor,frozen_digest
from hp_wave3 import COLS,PC,score,aggregate
from hp_wave6_audit import checked
from hp_wave6_analysis import draws,boot,ci,rescue
from hp_wave10_spatial import prior_prob,prob_write,image_condition
from hp_wave11_data import R as W11,all_d2,model_oof,sheet as old_sheet
from hp_wave9_spatial import external
from hp_wave11_controller import evaluation
from PIL import Image,ImageDraw
from hp_runtime_safety import ThermalGovernor,HARD_LIMIT_C,PRE_EPOCH_C,epoch_thermal_ok,strict_hash,Transfer,TransferError,file_sha
R=Path(os.environ.get("HP_SCARCITY_ROOT",str(OUT/"wave11_scarcity_extension_20261128")));R.mkdir(exist_ok=True)
S=Path(__file__).resolve();P=R/"protocol.json";REG=R/"registry.json";STATUS=R/"status.json"
BASE=OUT/"wave8_new_foundation_recurrence_20261127/features/dinov2_vitb14"
REMOTE="/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/hp/received_wave11_scarcity_extension_20261128"
REMOTE=os.environ.get("HP_SCARCITY_REMOTE",REMOTE)
SSH=["ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=10","-o","ServerAliveInterval=30",os.environ.get("HP_DELL_SSH","andre@192.168.1.8")]
if os.environ.get("HP_SCARCITY_SSH_LOCAL"):SSH=["sh","-c"]  # tests: local "remote" archive
W7=OUT/"wave7_seed_diversity_20261127"
# Amendment 01 (2026-11-29): execution-only changes, see AMENDMENT below.
AMEND=R/"protocol_amendment_01.json"
AMENDMENT=dict(id="HP-W11-scarcity-amendment-01",changes=["schema-tolerant strict provenance: archived configs may record the strict digest as strict_manifest_sha256 (Wave5/7) or strict_sha256 (Wave11); exactly one value, which must equal the strict manifest digest","reuse of the verified Wave7 hp6_s43 fits for ce_p100_d0_s43 (identical HP6 recipe, seed 43, full complement, same default_rng(seed+ep+1000) order/views, 20 epochs, 1000 updates); corruption conditions recomputed from the verified epoch-20 checkpoint","archived corruption predictions reused only when their recorded checkpoint digest equals the reused checkpoint","thermal: unchanged 90C hard limit enforced after every optimiser step/eval batch by the adaptive governor; an epoch is not discarded for touching 90C (computation temperature independent) but GPU work stops immediately","transfers: verified idempotent Dell archive with local ledger; an unreachable Dell defers (never skips) transfers; new terminal checkpoints additionally retained locally (runs/<name>/final.pt) so training does not depend on Dell availability","failed controller exits non-zero for supervised bounded retry"],unchanged=["design","memberships","models","seeds","percentages","draws","optimizer/schedule","matched updates and exposures","conditions","ensembles","bootstrap","review blinding","fold0 sealed","no final fit/test/upload"])
# Amendment 02 (2026-11-29): Kaggle T4 offload of whole replicate draw 1 (HP6 models).
AMEND2=R/"protocol_amendment_02.json";CLAIMS=R/"kaggle_claims.json"
AMEND3=R/"protocol_amendment_03.json"
AMENDMENT3=dict(id="HP-W11-scarcity-amendment-03",changes=["resume bug fix: snapshot() now checks the milestone under the tag it is published as (summary_<cell>), so a resume never rewrites an already-sealed summary snapshot. On 2026-11-30 07:57 a resume rewrote snapshots/frozen_p100_d0_s42 and the controller correctly aborted on provenance; the sealed files were restored byte-identical from the verified Dell archive (all milestone digests re-verified, 0 mismatches) and the overwritten copy quarantined in quarantine_20261130/"],unchanged=["design","all amendment-01 and amendment-02 provisions","training code path run()/setup()/cell_cfg()","memberships","claims","gates","analysis"])
OFF=Path(os.environ.get("HP_OFFLOAD_ROOT",str(OUT/"kaggle_offload_20261129")));KSTATE=OFF/"state.json"
AMENDMENT2=dict(id="HP-W11-scarcity-amendment-02",changes=["the 48 HP6 cells of subset draw 1 (models ce,gce; seeds 42,43; 25/50/75%; folds 1-4) are trained on Kaggle NVIDIA T4 with the identical sealed source, configuration, memberships, seeds and matched updates/exposures; hardware is confounded only with the draw (a replication factor), never with fraction, model or seed; the 100% endpoint, all frozen cells, draw 0 and the convergence controls stay on HP","Kaggle inputs: competition training PNGs verified byte-identical (sha256) to HP data/train; the 6-block DINOv2 prefix cache rebuilt on Kaggle with the identical builder and pinned weights and checked against an HP reference sample within a fixed tolerance before any training; no internet; reading any test path aborts","imports: HP verifies every file digest, the exact expected cell configuration, 20 epochs, matched updates/exposures and probability digests before copying a cell into runs/; the HP scarcity controller remains the only writer","fallback: claimed cells that the offload marks abandoned/failed, or all claimed cells when the offload state is absent or stale for 24 h once HP has finished its own queue, are trained on HP (recorded)","calibration: two archived 100% fold-2 references (CE Wave5 seed42, GCE Wave11 C1) are re-trained on Kaggle with identical seeds to measure the pure cross-hardware difference; calibration cells never enter curves"],unchanged=["design","all amendment-01 provisions","gates","analysis"])
def claimed_cells():
    return [f"{m}_p{p}_d1_s{s}_f{f}_e20" for m in ("ce","gce") for s in SEEDS for p in (25,50,75) for f in FOLDS]
GOV=ThermalGovernor(heartbeat=OUT/"campaign_w11_completion_20261129"/"heartbeat.json")
T=Transfer(R,REMOTE,SSH,R/"transfer_ledger.json")
MIN=6*2**30;CONDS=["identity","mixture_A","blur_1.5","perm_RBG"];FOLDS=[1,2,3,4];SEEDS=[42,43];FRACS=[25,50,75,100];DRAWS=[0,1];MODELS=["frozen","ce","gce"]
def j(p):return json.loads(Path(p).read_text())
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+".tmp");q.write_text(json.dumps(v,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+"\n");q.replace(p)
def status(stage,**kw):dump(STATUS,dict(stage=stage,at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),**kw))
def reg(k,state,**kw):
    a=j(REG) if REG.exists() else {};a[k]=dict(state=state,at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),**kw);dump(REG,a)
def guard(extra=0,thermal=True):
    if shutil.disk_usage(R).free<MIN+extra:raise RuntimeError("SAFE_STOP disk reserve")
    h=hardware()
    if thermal and h.get("temperature_c",0)>=HARD_LIMIT_C:GOV._hold(h["temperature_c"]);h=hardware()
    return h
def cool():
    guard();GOV.cool(PRE_EPOCH_C)
def ssh(cmd,stdin=None):
    return subprocess.check_output(SSH+[cmd],input=stdin,timeout=240).decode().strip()
def remote_put(rel,data):
    """Amendment 01: kept for reference only; superseded by Transfer (streamed, ledgered)."""
    raise NotImplementedError
def _remote_put_original(rel,data):
    """Publish immutable byte stream, verify digest remotely before acceptance.
    No local historical checkpoint is removed. Retry identical file safely."""
    import shlex
    target=REMOTE+"/"+str(rel);assert ".." not in Path(rel).parts
    digest=hashlib.sha256(data).hexdigest()
    code="""import sys,pathlib,hashlib,os
p=pathlib.Path(sys.argv[1]);expected=sys.argv[2];p.parent.mkdir(parents=True,exist_ok=True)
b=sys.stdin.buffer.read();assert hashlib.sha256(b).hexdigest()==expected
if p.exists():
 assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==expected
else:
 q=p.with_suffix(p.suffix+'.incoming')
 with q.open('wb') as f:f.write(b);f.flush();os.fsync(f.fileno())
 assert hashlib.file_digest(q.open('rb'),'sha256').hexdigest()==expected
 q.replace(p)
print(hashlib.file_digest(p.open('rb'),'sha256').hexdigest())
"""
    got=ssh("python3 -c "+shlex.quote(code)+" "+shlex.quote(target)+" "+digest,data);assert got==digest,(rel,got,digest);return dict(path=target,sha256=digest,bytes=len(data),verified=True)
def publish(tag,paths):
    """Milestone = local digest manifest; every listed file plus the manifest is sent
    through the verified ledgered transfer. Unreachable Dell defers, never skips."""
    p=R/"milestones"/f"{tag}.json"
    if p.exists():
        a=j(p);assert all(sha(R/n)==v["sha256"] for n,v in a["files"].items()),"provenance: milestone file changed";T.flush();return
    files={}
    for x in paths:
        if x.is_dir():xs=[q for q in x.rglob("*") if q.is_file() and q.name not in ("resume.pt","final.pt") and ".tmp" not in q.name]
        else:xs=[x] if x.exists() else []
        for q in xs:files[str(q.relative_to(R))]=dict(sha256=sha(q),bytes=q.stat().st_size)
    dump(p,dict(tag=tag,files=files,transfer="transfer_ledger.json"));ok=0
    for n in [*files,str(p.relative_to(R))]:
        try:T.put(n);ok+=1
        except TransferError as e:
            if "CONFLICT" in str(e):raise
    print("MILESTONE",tag,len(files),"verified" if ok==len(files)+1 else f"deferred {len(files)+1-ok}",flush=True)
def snapshot(tag,milestone=None):
    # Fix 2026-11-30: summary milestones are published as "summary_<tag>"; checking only "<tag>" let a resume
    # overwrite an already-sealed snapshot (provenance abort). Never rewrite a snapshot whose milestone exists.
    q=R/"snapshots"/tag;q.mkdir(parents=True,exist_ok=True)
    if (R/"milestones"/f"{milestone or tag}.json").exists():return q
    for n in ["REPORT.md","summary.csv","marginal.csv","class_curves.csv","registry.json","status.json","convergence.csv"]:
        if (R/n).exists():shutil.copyfile(R/n,q/n)
    for n in ["transfer_ledger.json"]:
        if (R/n).exists():shutil.copyfile(R/n,q/n)
    return q
def plan_protocol():
    d=load_strict();assert sha(STRICT)=="2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8";assert len(d)==2104 and d.group.nunique()==2097 and set(d.fold)==set(FOLDS)
    p=dict(source_sha256=sha(S),strict_sha256=sha(STRICT),astra_report_sha256=sha(ASTRA/"research_report.md"),astra_pilot_effects_sha256=sha(ASTRA/"tables/pilot_effects.csv"),logbook_sha256=sha(R/"logbook_20261128.txt"),models=MODELS,folds=FOLDS,percentages=FRACS,draws=DRAWS,seeds=SEEDS,design="Crossed 2 independent subset draws x 2 initialization/order seeds at 25/50/75%; 100% shared membership, 2 seeds. Subsets nested within draw and whole safety groups assigned by class-stratified group ordering; group majority label with deterministic tie, group labels recorded, all classes checked. Same subset across methods/seeds. Outer validation identical. 100% seed42 CE and GCE reuse exactly verified Wave5/Wave11 artifact if present; otherwise recreate. Frozen probe fixed affine LayerNorm+linear CLS, matched exposure. No label recovery or tuning from review.",budget="No artificial experiment deadline. Physical disk/RAM/thermal safety stops remain. Single GPU, exclusive existing Wave11 lock; serial runs; 6 GiB local reserve + atomic write headroom. New completed weights stored directly in verified immutable Dell archive; transient local resume slot overwritten only after verified archive/metrics, historical files untouched.",training="20 full-complement epoch-equivalents, exactly same optimizer updates AND exposures per outer fold; deterministic shuffled refill of subset, one C4 orientation per slot; seed42 full matches Wave5; seed43 analogous. LR AdamW HP6 backbone3e-5/head1e-3, frozen head1e-3, WD.01, warmup2 full epochs cosine, clip1, batch32 micro16 HP/32 frozen. GCE q=.5 stable expm1. Fixed terminal weights only. Train-only CE/GCE loss and accuracy per epoch. Convergence control independently predeclared extended 40-equivalent runs fold1 draw0 seed42 at 25% and 100% each model; same exposure comparison within extended budget, no early stopping or selected checkpoint. Compare 20 vs 40, not claiming exact continuation because schedules differ.",conditions=CONDS,primary_ensemble="0.5 candidate+0.25 ResGC4 N2+0.25 Dell D2",secondary=["equal ResGC4","equal Shared C4"],reporting="All fold scores and pooled OOF by method/fraction/draw/seed/condition. Equal draw/seed averaged point estimates (not a prediction ensemble); paired group bootstrap within matched replicate, report across-run dispersion separately, no selection. Adjacent marginal delta per 100 added families; class F1/recall/precision for all ten, focus 0/6/7. Robustness and ensemble complementarity (error correlations and rescue/harm) via fixed predictions. Blinded validation mistake sheets ordered by confidence, no names/labels/model outputs on panels; prioritize jointly wrong HP6/ResGC4/D2; controls drawn deterministic. Human review descriptive, no relabeling or optimization on validation. Pooled learning curves are exploratory development evidence not independent final-test estimates.",scope="Strict approved development only. No fold0 scoring, external images, test, final fit, uploads, commits, pushes. Preserve original Wave11 protocol/gates; finish C1 confirmation before curves. If prior gate failed, fill missing 100% GCE folds only as explicitly requested descriptive reference, not retroactive promotion.",bootstrap=dict(reps=2000,unit="strict safety group stratified by fold",seed=20261127))
    if P.exists():
        q=j(P)
        if q!=p:
            # Frozen protocol may differ only by the source digest, and only via a sealed amendment.
            a=j(AMEND) if AMEND.exists() else None
            assert a is not None and {k:v for k,v in q.items() if k!="source_sha256"}=={k:v for k,v in p.items() if k!="source_sha256"},"provenance: frozen scarcity protocol mismatch"
            assert a["predecessor_source_sha256"]==q["source_sha256"] and a["runtime_sha256"]==sha(ROOT/"src/hp_runtime_safety.py"),"provenance: scarcity amendment 01 chain"
            if AMEND2.exists():
                b=j(AMEND2);assert b["predecessor_source_sha256"]==a["source_sha256"] and b["runtime_sha256"]==a["runtime_sha256"] and b["claims_sha256"]==sha(CLAIMS) and j(CLAIMS)["cells"]==claimed_cells(),"provenance: scarcity amendment 02 chain"
                if AMEND3.exists():
                    c=j(AMEND3);assert c["predecessor_source_sha256"]==b["source_sha256"] and c["source_sha256"]==sha(S) and c["runtime_sha256"]==b["runtime_sha256"]==sha(ROOT/"src/hp_runtime_safety.py") and c["claims_sha256"]==sha(CLAIMS),"provenance: sources differ from sealed scarcity amendment 03"
                    shutil.copyfile(S,R/("amendment_03_"+S.name))
                else:
                    assert b["source_sha256"]==sha(S),"provenance: sources differ from sealed scarcity amendment 02"
                    shutil.copyfile(S,R/("amendment_02_"+S.name))
            else:
                assert a["source_sha256"]==sha(S),"provenance: sources differ from sealed scarcity amendment"
                shutil.copyfile(S,R/("amendment_01_"+S.name));shutil.copyfile(ROOT/"src/hp_runtime_safety.py",R/"amendment_01_hp_runtime_safety.py")
    else:
        dump(P,p);(R/"PROTOCOL.md").write_text("# Frozen grouped learning curves\n\n"+json.dumps(p,indent=2)+"\n");shutil.copyfile(S,R/S.name)
    return d
def seal_amendment():
    q=j(P);a=dict(AMENDMENT,predecessor_source_sha256=q["source_sha256"],source_sha256=sha(S),runtime_sha256=sha(ROOT/"src/hp_runtime_safety.py"),protocol_sha256=sha(P),strict_sha256=sha(STRICT),sealed_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    if AMEND.exists():
        b=j(AMEND);assert b["source_sha256"]==a["source_sha256"] and b["runtime_sha256"]==a["runtime_sha256"],"provenance: scarcity sources changed after sealing; create a new numbered amendment";return b
    dump(AMEND,a);(R/"PROTOCOL_AMENDMENT_01.md").write_text("# Scarcity protocol amendment 01\n\n"+json.dumps(a,indent=2)+"\n");return a
def seal_amendment_02():
    a=j(AMEND);cl=dict(cells=claimed_cells(),calibration=["ce_p100_d0_s42_f2_e20","gce_p100_d0_s42_f2_e20"],scope="draw 1 HP6 cells trained on Kaggle T4; calibration cells never enter curves")
    if not CLAIMS.exists():dump(CLAIMS,cl)
    assert j(CLAIMS)==cl
    b=dict(AMENDMENT2,predecessor_source_sha256=a["source_sha256"],source_sha256=sha(S),runtime_sha256=sha(ROOT/"src/hp_runtime_safety.py"),claims_sha256=sha(CLAIMS),protocol_sha256=sha(P),strict_sha256=sha(STRICT),sealed_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    if AMEND2.exists():
        c=j(AMEND2);assert c["source_sha256"]==b["source_sha256"] and c["claims_sha256"]==b["claims_sha256"],"provenance: scarcity sources changed after sealing amendment 02";return c
    dump(AMEND2,b);(R/"PROTOCOL_AMENDMENT_02.md").write_text("# Scarcity protocol amendment 02\n\n"+json.dumps(b,indent=2)+"\n");return b
def seal_amendment_03():
    b=j(AMEND2);c=dict(AMENDMENT3,predecessor_source_sha256=b["source_sha256"],source_sha256=sha(S),runtime_sha256=sha(ROOT/"src/hp_runtime_safety.py"),claims_sha256=sha(CLAIMS),protocol_sha256=sha(P),strict_sha256=sha(STRICT),sealed_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    assert c["runtime_sha256"]==b["runtime_sha256"] and c["claims_sha256"]==b["claims_sha256"],"provenance: runtime/claims changed; amendment 03 covers the snapshot fix only"
    if AMEND3.exists():
        e=j(AMEND3);assert e["source_sha256"]==c["source_sha256"],"provenance: scarcity sources changed after sealing amendment 03";return e
    dump(AMEND3,c);(R/"PROTOCOL_AMENDMENT_03.md").write_text("# Scarcity protocol amendment 03\n\n"+json.dumps(c,indent=2)+"\n");return c
def cell_cfg(model,pct,draw,seed,f,epochs,d):
    """Exactly the configuration run() records for a cell (used to verify imports)."""
    full=int(d.fold.ne(f).sum());mem=R/"memberships"/f"fold{f}"/f"draw{draw}"/f"p{pct}.csv";td=pd.read_csv(mem)
    return dict(model=model,percent=pct,draw=draw,seed=seed,fold=f,epochs=epochs,images=len(td),families=int(td.group.nunique()),full_images=full,full_families=int(d[d.fold.ne(f)].group.nunique()),membership_sha256=sha(mem),strict_sha256=sha(STRICT),protocol_sha256=sha(P),exposures=epochs*full,updates=epochs*math.ceil(full/32))
def import_offloaded(cell):
    """Copy one verified Kaggle cell into runs/ (single writer). True if present."""
    n=name(*cell);out=R/"runs"/n
    if (out/"complete.json").exists():return True
    man=OFF/"verified"/f"{n}.json";src=OFF/"verified"/n
    if not man.exists():return False
    a=j(man);d=load_strict()
    for rel,h in a["files"].items():assert sha(src/rel)==h,"provenance: offload file digest "+rel
    assert j(src/"config.json")==cell_cfg(*cell,d) if len(cell)==6 else j(src/"config.json")==cell_cfg(*cell,20,d),"provenance: offload config"
    c=j(src/"complete.json");v=d[d.fold.eq(cell[4])].reset_index(drop=True)
    for k,h in c["probabilities"].items():assert sha(src/f"{k}.csv")==h;checked(src/f"{k}.csv",v)
    fit=j(src/"fit.json");cfg=j(src/"config.json");assert fit["exposures"]==cfg["exposures"] and fit["updates"]==cfg["updates"] and len(j(src/"history.json"))==cfg["epochs"]
    assert file_sha(src/"final.pt")==fit["checkpoint"]["sha256"],"provenance: offload checkpoint"
    if out.exists():
        assert not any(out.iterdir()) or not (out/"fit.json").exists(),"SAFE_STOP unresolved partial HP run for claimed cell";shutil.move(str(out),str(out.with_name(n+f".hp_partial_{time.time_ns()}")))
    guard(extra=sum(q.stat().st_size for q in src.rglob("*") if q.is_file()))
    tmp=out.with_name(n+".importing");shutil.rmtree(tmp,ignore_errors=True);shutil.copytree(src,tmp);os.replace(tmp,out)
    try:rc=T.put(f"checkpoints/{n}.pt",src=out/"final.pt",digest=fit["checkpoint"]["sha256"])
    except TransferError as e:
        if "CONFLICT" in str(e):raise
        rc=dict(verified=False,deferred=True)
    dump(out/"offload_provenance.json",dict(a,imported_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),hp_local_checkpoint=str(out/"final.pt"),dell_receipt=rc,amendment="02"));print("IMPORTED OFFLOAD",n,flush=True);return True
def wait_offloaded(cells):
    """After HP's own queue: import or fall back for every claimed cell. No deadline,
    but never waits on a dead offload (stale 24 h) or an abandoned cell."""
    settings={c[:4] for c in cells}
    while cells:
        st=j(KSTATE) if KSTATE.exists() else {};stale=(not st) or time.time()-st.get("heartbeat",0)>24*3600;rest=[]
        for c in cells:
            n=name(*c)
            if import_offloaded(c):run(*c);continue
            s0=st.get("cells",{}).get(n,{}).get("state")
            if stale or s0 in ("abandoned","failed_permanent"):
                reg(n,"offload_fallback",reason="offload stale" if stale else s0);status("fit",run=n,offload_fallback=True);run(*c)
            else:rest.append(c)
        for m,pc,dr,se in settings:pooled(m,pc,dr,se)
        report();cells=rest
        if cells:status("waiting_kaggle",pending=len(cells),offload_state_age_s=None if not st else round(time.time()-st.get("heartbeat",0)));print("WAITING KAGGLE",len(cells),flush=True);time.sleep(600)
    for m,pc,dr,se in settings:
        pooled(m,pc,dr,se);publish("summary_"+f"{m}_p{pc}_d{dr}_s{se}",[snapshot(f"{m}_p{pc}_d{dr}_s{se}","summary_"+f"{m}_p{pc}_d{dr}_s{se}")])
def membership(d,f,draw):
    """Generate nested ladders by majority-label stratified randomized group ranks."""
    out=R/"memberships"/f"fold{f}"/f"draw{draw}";out.mkdir(parents=True,exist_ok=True)
    tr=d[d.fold.ne(f)].reset_index(drop=True);va=d[d.fold.eq(f)]
    g=tr.groupby("group").label.agg(lambda x:int(x.value_counts().sort_index().idxmax())).reset_index(name="stratum")
    rng=np.random.default_rng(761923+100*f+draw);parts=[]
    for k in range(10):
        q=g[g.stratum.eq(k)].copy();q=q.iloc[rng.permutation(len(q))].reset_index(drop=True);q["rank"]=np.arange(len(q));q["stratum_n"]=len(q);parts.append(q)
    order=pd.concat(parts,ignore_index=True);order.to_csv(out/"group_order.csv",index=False)
    previous=set();records=[]
    for pct in FRACS:
        groups=set(order.loc[order["rank"]<np.maximum(1,np.rint(order.stratum_n*pct/100).astype(int)),"group"]);assert previous<=groups;previous=groups
        m=tr[tr.group.isin(groups)].reset_index(drop=True);assert set(m.group).isdisjoint(va.group) and set(m.label)==set(range(10))
        for g0 in groups:assert set(m[m.group.eq(g0)].id)==set(tr[tr.group.eq(g0)].id)
        q=out/f"p{pct}.csv"
        if q.exists():assert pd.read_csv(q).equals(m)
        else:m.to_csv(q,index=False)
        records.append(dict(percent=pct,families=len(groups),images=len(m),class_counts=m.label.value_counts().sort_index().to_dict(),sha256=sha(q)))
    assert previous==set(tr.group);dump(out/"metadata.json",records)
def review(d):
    out=R/"review";out.mkdir(exist_ok=True);names=["hp6","resgc4","d2"];a=[model_oof(d,n) for n in names];y=d.label.to_numpy();wrong=np.stack([p.argmax(1)!=y for p in a],1);q=d[COLS].copy()
    q["joint_wrong"]=wrong.all(1);q["hp6_confident_wrong"]=wrong[:,0]&(a[0].max(1)>=.9);q["hp6_confidence"]=a[0].max(1)
    for n,p in zip(names,a):q[n+"_prediction"]=p.argmax(1);q[n+"_confidence"]=p.max(1)
    q.to_csv(out/"private_key.csv",index=False)
    # Priority: jointly missed first, then highest-confidence HP6 validation mistakes.
    # Blind labels AND filenames (randomized neutral specimen code, not class/pred).
    selected=q[q.joint_wrong|q.hp6_confident_wrong].sort_values(["joint_wrong","hp6_confidence","id"],ascending=[False,False,True]);ctrl=q[~wrong.any(1)].sample(n=min(40,int((~wrong.any(1)).sum())),random_state=42)
    chosen=pd.concat([selected,ctrl]).drop_duplicates("id").reset_index(drop=True)
    chosen["code"]=[f"V{i+1:04d}" for i in range(len(chosen))];chosen.to_csv(out/"sealed_mapping.csv",index=False)
    for start in range(0,len(chosen),20):
        rr=chosen.iloc[start:start+20];im=Image.new("RGB",(5*192,4*210),(24,24,24));dr=ImageDraw.Draw(im)
        for k,(_,r) in enumerate(rr.iterrows()):
            assert r.fold in FOLDS
            with Image.open(ROOT/"data/train"/f"{r.id}.png") as x:im.paste(x.convert("RGB").resize((180,180)),(k%5*192+6,k//5*210+6))
            dr.text((k%5*192+8,k//5*210+188),r.code,fill="white")
        im.save(out/f"blind_{start//20+1:03d}.jpg",quality=93)
    b=chosen[["code"]].copy();b["morphology_notes"]="";b["quality_notes"]="";b["reviewer"]="";b.to_csv(out/"blank_review.csv",index=False)
    dump(out/"summary.json",dict(joint_wrong=int(q.joint_wrong.sum()),hp6_confident_wrong=int(q.hp6_confident_wrong.sum()),union=int((q.joint_wrong|q.hp6_confident_wrong).sum()),controls=len(ctrl),sheets=math.ceil(len(chosen)/20),by_class=q.groupby("label")[["joint_wrong","hp6_confident_wrong"]].sum().to_dict(),scope="visual first; no class or predictions printed; private mapping separate; never use validation judgments to adjust these fits"))
    print("BLIND REVIEW",j(out/"summary.json"),flush=True)
def name(model,pct,draw,seed,f,epochs=20):return f"{model}_p{pct}_d{draw}_s{seed}_f{f}_e{epochs}"
def pathfor(*args):return R/"runs"/name(*args)
REUSABLE={("ce",42),("gce",42),("ce",43)}
def source_for(model,f,seed=42):
    if (model,seed)==("ce",43):return W7/"train/hp6_s43"/f"fold{f}"
    return W5/"train/six_block"/f"fold{f}" if model=="ce" else W11/"train/C1"/f"fold{f}"
def reuse_source(model,f,d,seed=42):
    """Verify an archived 100% fit is scientifically identical to the protocol cell.
    Returns (dir, checkpoint, probabilities, metrics, config) or None if absent.
    Any provenance discrepancy raises (never silently retrains or reuses)."""
    if (model,seed) not in REUSABLE:return None
    q=source_for(model,f,seed);v=d[d.fold.eq(f)].reset_index(drop=True);t=d[d.fold.ne(f)].reset_index(drop=True)
    if not (q/"metrics.json").exists():return None
    c=j(q/"config.json");m=j(q/"metrics.json");strict_hash(c,sha(STRICT))
    assert c["seed"]==seed and c["epochs"]==20 and c["spec"]==SPECS["six_block"],"provenance: recipe"
    if "strict_manifest_sha256" in m or "strict_sha256" in m:strict_hash(m,sha(STRICT))
    ck,pr=(q/"epoch20.pt",q/"probabilities_epoch20.csv") if (model,seed)==("ce",43) else (q/"final.pt",q/"probabilities.csv")
    assert pd.read_csv(q/"training_membership.csv").equals(t) and pd.read_csv(q/"evaluation_membership.csv").equals(v),"provenance: membership"
    assert sha(ck)==m["checkpoint_sha256"],"provenance: checkpoint digest"
    if "probabilities_sha256" in m:assert sha(pr)==m["probabilities_sha256"],"provenance: probabilities digest"
    assert m.get("training_exposures",m.get("exposures"))==20*len(t) and m.get("optimizer_updates",m.get("updates"))==20*math.ceil(len(t)/32),"provenance: exposures/updates"
    if model=="gce":assert c["name"]=="C1" and "q=.5" in c["objective"],"provenance: GCE objective"
    if model=="ce" and seed==43:
        assert c["experiment"]=="hp6_s43" and c["label_smoothing"]=="none" and set(c["label_smoothing_by_epoch"])=={0.0} and c["training_views"]=="random C4 from default_rng(seed+ep+1000)" and c["effective_batch"]==32 and c["backbone_lr"]==3e-5 and c["head_lr"]==.001 and c["weight_decay"]==.01 and c["warmup_epochs"]==2 and m["epoch"]==20,"provenance: Wave7 seed43 recipe"
    if model=="ce" and seed==42:assert c["experiment"]=="six_block","provenance: Wave5 HP6"
    return q,ck,pr,m,c
def condition_source(model,f,seed,q,ckh):
    """Archived corruption predictions, only when recorded checkpoint digest matches."""
    res={}
    for c0 in CONDS[1:]:
        if (model,seed)==("ce",42):p0=OUT/"wave9_hp6_spatial_specialisation_20261128"/"inference/224"/f"fold{f}"/f"{c0}.csv";m0=p0.with_suffix(".json")
        elif (model,seed)==("gce",42):p0=q/f"{c0}.csv";m0=q/f"{c0}.json"
        else:continue
        if p0.exists() and m0.exists():
            a=j(m0);assert a["checkpoint_sha256"]==ckh,"provenance: corruption predictions from another checkpoint";assert sha(p0)==a.get("sha256",a.get("probabilities_sha256")),"provenance: corruption digest";res[c0]=p0
    return res
def reuse_full(model,f,out,d,seed=42):
    if model=="frozen":return False
    r=reuse_source(model,f,d,seed)
    if r is None:return False
    q,ck,pr,m,c=r;v=d[d.fold.eq(f)].reset_index(drop=True);t=d[d.fold.ne(f)].reset_index(drop=True)
    a=checked(pr,v);prob_write(out/"identity.csv",v,a)
    shutil.copyfile(q/"history.json",out/"history.json");shutil.copyfile(q/"config.json",out/"archived_config.json")
    for c0,p0 in condition_source(model,f,seed,q,m["checkpoint_sha256"]).items():prob_write(out/f"{c0}.csv",v,checked(p0,v))
    dump(out/"reuse.json",dict(source=str(q),checkpoint_sha256=sha(ck),config_sha256=sha(q/"config.json"),probabilities_sha256=sha(pr),strict_sha256=strict_hash(c),historical_immutable=True,amendment="01" if (model,seed)==("ce",43) else None))
    dump(out/"fit.json",dict(reused=True,seconds=m["seconds"],checkpoint=dict(path=str(ck),sha256=m["checkpoint_sha256"]),exposures=20*len(t),updates=20*math.ceil(len(t)/32),scope=f"exact 100% seed{seed} archived reference; no new training"))
    return True
def sequence(tr,full_n,seed,ep):
    rng=np.random.default_rng(seed+ep+1000)
    if len(tr)==full_n:ii=rng.permutation(tr)
    else:
        chunks=[];n=0
        while n<full_n:
            q=rng.permutation(tr);chunks.append(q);n+=len(q)
        ii=np.concatenate(chunks)[:full_n]
    return ii,rng.integers(0,4,len(ii))
def frozen_head():
    return nn.Sequential(nn.LayerNorm(768),nn.Dropout(.1),nn.Linear(768,10)).to(DEVICE)
def setup(model,f,seed,d,epochs):
    seed_all(seed)
    if model=="frozen":
        m=frozen_head();g=np.load(BASE/"globals.npy",mmap_mode="r")
        get=lambda q,v:m(torch.from_numpy(np.ascontiguousarray(g[q,v,2])).to(DEVICE))
        state=lambda:{n:p.detach().cpu().clone() for n,p in m.state_dict().items()};restore=lambda s:m.load_state_dict(s);groups=[dict(params=list(m.parameters()),lr=.001)];frozen=None
    else:
        m,_=new(SPECS["six_block"]);path,meta,ids,p=cache_info(6);ix=pd.Index(ids.id).get_indexer(d.id);assert (ix>=0).all();get=lambda q,v:m(tensor_batch(p,ix[q],v,DEVICE));state=m.train_state;restore=m.restore
        groups=[dict(params=[p for p in m.model.parameters() if p.requires_grad],lr=3e-5),dict(params=list(m.head.parameters()),lr=.001)]
        frozen=frozen_digest(m)
    opt=torch.optim.AdamW(groups,weight_decay=.01);steps=math.ceil(int(d.fold.ne(f).sum())/32);warm=2*steps;total=epochs*steps
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:(i+1)/warm if i<warm else .5*(1+math.cos(math.pi*min(1,(i-warm)/max(1,total-warm)))))
    return m,get,state,restore,opt,sch,steps,frozen
def stress_frozen(d,f,c):
    """Reuse compact CLS-only corruption features for all frozen heads on a fold."""
    out=R/"frozen_stress"/f"fold{f}";out.mkdir(parents=True,exist_ok=True);p=out/f"{c}.npy";meta=out/f"{c}.json";va=d[d.fold.eq(f)].reset_index(drop=True)
    if meta.exists():assert sha(p)==j(meta)["sha256"];return np.load(p)
    cool();m,_=backbone("base");m=m.to(DEVICE).eval();a=[];t=time.perf_counter()
    with torch.inference_mode():
        for k in range(0,len(va),16):
            if k%160==0:guard()
            x=torch.stack([image_condition(i,c) for i in va.id.iloc[k:k+16]]).to(DEVICE)
            a.append(np.stack([m.forward_features(torch.rot90(x,r,(-2,-1)))["x_norm_clstoken"].cpu().numpy() for r in range(4)],1));GOV.step()
    z=np.concatenate(a);np.save(p,z);dump(meta,dict(sha256=sha(p),ids=va.id.tolist(),condition=c,seconds=time.perf_counter()-t));del m;torch.cuda.empty_cache();return z
def evaluate_conditions(model,f,m,get,d,out):
    va=np.flatnonzero(d.fold.eq(f));v=d.iloc[va].reset_index(drop=True);m.eval()
    for c in CONDS:
        p=out/f"{c}.csv"
        if p.exists():checked(p,v);continue
        cool();reset();sync();st=time.perf_counter();a=[]
        if model=="frozen" and c!="identity":g=stress_frozen(d,f,c)
        with torch.inference_mode():
            for k in range(0,len(va),16):
                if k%160==0:guard()
                q=va[k:k+16];views=[]
                if c!="identity" and model!="frozen":x=torch.stack([image_condition(i,c) for i in d.id.iloc[q]]).to(DEVICE)
                for r in range(4):
                    if c=="identity":z=get(q,np.full(len(q),r))
                    elif model=="frozen":z=m(torch.from_numpy(g[k:k+len(q),r]).to(DEVICE))
                    else:z=m(prefix(m.model,torch.rot90(x,r,(-2,-1)),6))
                    views.append(z.cpu().numpy())
                if model!="frozen" or c!="identity":GOV.step()
                a.append(np.stack(views,1))
        sync();l=np.concatenate(a);p0=aggregate(l,"prob");prob_write(p,v,p0);np.savez_compressed(out/f"{c}_logits.npz",ids=v.id.to_numpy(dtype=str),logits=l)
        dump(out/f"{c}.json",dict(sha256=sha(p),metrics=enrich(score(v,p0)),seconds=time.perf_counter()-st,hardware=hardware()))
def run(model,pct,draw,seed,f,epochs=20):
    d=load_strict();n=name(model,pct,draw,seed,f,epochs);out=R/"runs"/n;out.mkdir(parents=True,exist_ok=True)
    if (out/"complete.json").exists():
        q=j(out/"complete.json");assert all(sha(out/f"{c}.csv")==h for c,h in q["probabilities"].items());publish("fit_"+n,[out]);reg(n,"complete",checkpoint=q["checkpoint"],seconds=j(out/"fit.json")["seconds"]);return
    full=int(d.fold.ne(f).sum());mem=R/"memberships"/f"fold{f}"/f"draw{draw}"/f"p{pct}.csv";td=pd.read_csv(mem);tr=pd.Index(d.id).get_indexer(td.id);assert (tr>=0).all() and set(td.group).isdisjoint(d[d.fold.eq(f)].group)
    cfg=dict(model=model,percent=pct,draw=draw,seed=seed,fold=f,epochs=epochs,images=len(td),families=int(td.group.nunique()),full_images=full,full_families=int(d[d.fold.ne(f)].group.nunique()),membership_sha256=sha(mem),strict_sha256=sha(STRICT),protocol_sha256=sha(P),exposures=epochs*full,updates=epochs*math.ceil(full/32))
    if (out/"config.json").exists():assert j(out/"config.json")==cfg
    else:dump(out/"config.json",cfg);td.to_csv(out/"training_membership.csv",index=False);d[d.fold.eq(f)].to_csv(out/"evaluation_membership.csv",index=False)
    if pct==100 and epochs==20 and not (out/"fit.json").exists():reuse_full(model,f,out,d,seed)
    # New fits use one reusable transient resume slot. It is overwritten only after
    # previous run's immutable remote checkpoint and complete local metrics are verified.
    resume=R/"active_resume.pt";m,get,state,restore,opt,sch,steps,frozen=setup(model,f,seed,d,epochs);hist=[];first=0
    if (out/"fit.json").exists():
        fit=j(out/"fit.json");ckp=fit["checkpoint"]
        if all((out/f"{c}.csv").exists() for c in CONDS):ck=None
        elif fit["reused"]:assert file_sha(ckp["path"])==ckp["sha256"],"provenance: reused checkpoint";ck=torch.load(ckp["path"],map_location="cpu",weights_only=True)
        elif ckp.get("local") and Path(ckp["local"]).exists():assert file_sha(ckp["local"])==ckp["sha256"],"provenance: local checkpoint";ck=torch.load(ckp["local"],map_location="cpu",weights_only=True)
        else:
            import shlex
            raw=subprocess.check_output(SSH+["cat "+shlex.quote(ckp["path"])],timeout=900);assert hashlib.sha256(raw).hexdigest()==ckp["sha256"];ck=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
        if ck is not None:restore(ck["state"])
        first=epochs
    elif resume.exists():
        ck=torch.load(resume,map_location="cpu",weights_only=True)
        if ck["config"]==cfg:
            restore(ck["state"]);hist=ck["history"];first=ck["epoch"]
            if first<epochs:opt.load_state_dict(ck["optimizer"]);sch.load_state_dict(ck["scheduler"])
        else:
            old=R/"runs"/ck["name"]/"fit.json";assert old.exists(),"SAFE_STOP unresolved active resume from another fit"
        del ck
    param=sum(p.numel() for p in m.parameters() if p.requires_grad)
    if first<epochs:
        try:
            remote_free=int(ssh("python3 -c \"import shutil;print(shutil.disk_usage(\'/home/andre\').free)\""));assert remote_free>10*2**30+param*4,"SAFE_STOP Dell archive capacity"
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired,ValueError) as e:print("DELL UNREACHABLE (transfer will be deferred; local retention)",repr(e)[:200],flush=True)
    for ep in range(first,epochs):
        cool();guard(extra=param*24+64*2**20);seed_all(seed+ep+1000);ii,v=sequence(tr,full,seed,ep);assert len(ii)==full and set(ii)<=set(tr);m.train();reset();sync();mon=EpochMonitor(True);mon.start();st=time.perf_counter();loss=ce=correct=0.;up=0;counts=np.zeros(len(d),np.int64)
        try:
            for k in range(0,len(ii),32):
                if k%320==0:guard()
                b=ii[k:k+32];opt.zero_grad(set_to_none=True);micro=32 if model=="frozen" else 16
                for l in range(0,len(b),micro):
                    q=b[l:l+micro];y=torch.from_numpy(d.label.to_numpy()[q]).long().to(DEVICE);logits=get(q,v[k+l:k+l+len(q)]);lp=F.log_softmax(logits,dim=1).gather(1,y[:,None]).squeeze(1);ce0=-lp;lv=-torch.expm1(.5*lp)/.5 if model=="gce" else ce0;l0=lv.sum()/len(b);assert torch.isfinite(l0);l0.backward();loss+=float(lv.detach().sum());ce+=float(ce0.detach().sum());correct+=int((logits.detach().argmax(1)==y).sum());np.add.at(counts,q,1)
                check_gradients(m);nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.,error_if_nonfinite=True);opt.step();sch.step();up+=1
                if model!="frozen":sync();GOV.step()
            sync()
        finally:h=hardware();h.update(mon.finish());h.update(GOV.summary())
        assert up==steps and counts.sum()==full
        hist.append(dict(epoch=ep+1,loss=loss/full,ce=ce/full,train_accuracy=correct/full,unique_examples=int((counts>0).sum()),min_exposure=int(counts[tr].min()),max_exposure=int(counts[tr].max()),seconds=time.perf_counter()-st,updates=up,exposures=full,hardware=h))
        ck=dict(name=n,config=cfg,state=state(),epoch=ep+1,history=hist)
        if ep+1<epochs:ck.update(optimizer=opt.state_dict(),scheduler=sch.state_dict())
        torch_atomic(ck,resume);dump(out/"history.json",hist);status("training",run=n,epoch=ep+1,epochs=epochs,train_loss=hist[-1]["loss"])
        print("TRAIN",n,ep+1,round(hist[-1]["loss"],6),round(hist[-1]["seconds"],2),h.get("temperature_max_c"),flush=True)
        assert epoch_thermal_ok(h,GOV),"SAFE_STOP thermal epoch"
        if os.environ.get("HP_TEST_ABORT_AFTER_EPOCH")==str(ep+1):raise KeyboardInterrupt("test-only injected interruption after atomic checkpoint")
    if not (out/"fit.json").exists():
        assert frozen is None or frozen_digest(m)==frozen
        ck=torch.load(resume,map_location="cpu",weights_only=True);assert ck["name"]==n and ck["epoch"]==epochs;restore(ck["state"])
        assert all(torch.equal(p,ck["state"][k]) for k,p in state().items())
        # Stream exact terminal checkpoint bytes from existing transient slot to
        # verified immutable Dell archive; retain local resume until overwritten.
        guard(extra=resume.stat().st_size);local=out/"final.pt";tmp=out/"final.pt.tmp";shutil.copyfile(resume,tmp);os.replace(tmp,local);h0=file_sha(local);assert h0==file_sha(resume)
        try:receipt=T.put(f"checkpoints/{n}.pt",src=local,digest=h0)
        except TransferError as e:
            if "CONFLICT" in str(e):raise
            receipt=dict(path=REMOTE+f"/checkpoints/{n}.pt",sha256=h0,bytes=local.stat().st_size,verified=False,deferred=True)
        receipt["local"]=str(local);assert receipt["sha256"]==h0;dump(out/"checkpoint_receipt.json",receipt)
        dump(out/"fit.json",dict(reused=False,checkpoint=receipt,seconds=sum(x["seconds"] for x in hist),exposures=sum(x["exposures"] for x in hist),updates=sum(x["updates"] for x in hist),peak_reserved=max(x["hardware"]["peak_reserved_mib"] for x in hist),peak_temp=max(x["hardware"].get("temperature_max_c",0) for x in hist)))
    if os.environ.get("HP_TEST_STOP_BEFORE_EVAL"):return  # test-only hook
    status("evaluating",run=n);evaluate_conditions(model,f,m,get,d,out)
    fit=j(out/"fit.json");assert fit["exposures"]==cfg["exposures"] and fit["updates"]==cfg["updates"]
    dump(out/"complete.json",dict(probabilities={c:sha(out/f"{c}.csv") for c in CONDS},checkpoint=fit["checkpoint"],metrics={c:enrich(score(d[d.fold.eq(f)].reset_index(drop=True),checked(out/f"{c}.csv",d[d.fold.eq(f)].reset_index(drop=True)))) for c in CONDS}))
    publish("fit_"+n,[out]);reg(n,"complete",checkpoint=fit["checkpoint"],seconds=fit["seconds"],reused=fit["reused"])
    T.flush()
    del m,get,state,restore,opt,sch;gc.collect();torch.cuda.empty_cache()
def pooled(model,pct,draw,seed,epochs=20):
    d=load_strict();out=R/"curves"/f"{model}_p{pct}_d{draw}_s{seed}_e{epochs}";out.mkdir(parents=True,exist_ok=True)
    if (out/"metrics.json").exists():publish("curve_"+out.name,[out]);return
    if not all((pathfor(model,pct,draw,seed,f,epochs)/"complete.json").exists() for f in FOLDS):return
    r={}
    for c in CONDS:
        parts=[]
        for f in FOLDS:
            v=d[d.fold.eq(f)].reset_index(drop=True);v=v[COLS].copy();v[PC]=checked(pathfor(model,pct,draw,seed,f,epochs)/f"{c}.csv",v);parts.append(v)
        a=pd.concat(parts).set_index("id").loc[d.id,PC].to_numpy();prob_write(out/f"{c}.csv",d,a);r[c]=evaluation(d,prior_prob(d,c),a,c)
    fam=[j(pathfor(model,pct,draw,seed,f,epochs)/"config.json")["families"] for f in FOLDS];dump(out/"metrics.json",dict(model=model,percent=pct,draw=draw,seed=seed,epochs=epochs,mean_families=float(np.mean(fam)),conditions=r));publish("curve_"+out.name,[out])
def report(final=False,error=None):
    d=load_strict();rows=[];classes=[];marg=[];conv=[]
    for p in sorted(R.glob("curves/*/metrics.json")):
        a=j(p);k={n:a[n] for n in ("model","percent","draw","seed","epochs","mean_families")}
        for c,r in a["conditions"].items():
            m=r["candidate"];rows.append(dict(**k,condition=c,weighted=m["weighted_f1"],macro=m["macro_f1"],nll=m["nll"],ece=m["ece15"],primary=r["ensembles"]["primary"]["candidate"]["weighted_f1"],equal_res=r["ensembles"]["equal_res"]["candidate"]["weighted_f1"],equal_shared=r["ensembles"]["equal_shared"]["candidate"]["weighted_f1"],error_corr_res=r["error_correlation"]["resgc4"]["candidate"]))
            for cls in range(10):
                v=m["per_class"][str(cls)];classes.append(dict(**k,condition=c,label=cls,f1=v["f1-score"],precision=v["precision"],recall=v["recall"],support=v["support"]))
    # Matched replicate adjacent deltas; 100% membership shared across draws.
    w=draws(d)
    for model in MODELS:
        for draw in DRAWS:
            for seed in SEEDS:
                for lo,hi in zip(FRACS,FRACS[1:]):
                    a=R/"curves"/f"{model}_p{lo}_d{draw}_s{seed}_e20";b=R/"curves"/f"{model}_p{hi}_d{draw if hi<100 else 0}_s{seed}_e20"
                    if not ((a/"metrics.json").exists() and (b/"metrics.json").exists()):continue
                    na=j(a/"metrics.json")["mean_families"];nb=j(b/"metrics.json")["mean_families"]
                    for c in CONDS:
                        u=checked(a/f"{c}.csv",d);v=checked(b/f"{c}.csv",d);x,_=boot(d,u,w);y,_=boot(d,v,w);delta=score(d,v)["weighted_f1"]-score(d,u)["weighted_f1"]
                        res=external(d,c,"resgc4_N2");de=all_d2(d,c);pu=.5*u+.25*res+.25*de;pv=.5*v+.25*res+.25*de;eu,_=boot(d,pu,w);ev,_=boot(d,pv,w)
                        _,cu=boot(d,u,w);_,cv=boot(d,v,w)
                        marg.append(dict(model=model,draw=draw,seed=seed,from_percent=lo,to_percent=hi,condition=c,added_mean_families=nb-na,delta=delta,ci95=ci(y-x),delta_per_100_families=delta*100/(nb-na),ensemble_delta=score(d,pv)["weighted_f1"]-score(d,pu)["weighted_f1"],ensemble_ci95=ci(ev-eu),class_f1_delta_ci95=np.quantile(cv-cu,[.025,.975],axis=0).T.tolist()))
    # Actual convergence comparisons for fixed fold1; distinct extended cosine schedule.
    for m in MODELS:
        for pct in (25,100):
            a=pathfor(m,pct,0,42,1,20);b=pathfor(m,pct,0,42,1,40)
            if (a/"complete.json").exists() and (b/"complete.json").exists():
                x=j(a/"complete.json")["metrics"]["identity"]["weighted_f1"];y=j(b/"complete.json")["metrics"]["identity"]["weighted_f1"];conv.append(dict(model=m,percent=pct,f1_20=x,f1_40=y,delta=y-x))
    pd.DataFrame(rows).to_csv(R/"summary.csv",index=False);pd.DataFrame(classes).to_csv(R/"class_curves.csv",index=False);pd.DataFrame(marg).to_csv(R/"marginal.csv",index=False);pd.DataFrame(conv).to_csv(R/"convergence.csv",index=False)
    count=len(list(R.glob("runs/*/complete.json")));a=pd.DataFrame(rows);summary=a[a.condition.eq("identity")].groupby(["model","percent"]).weighted.agg(["mean","std","count"]).to_string() if len(a) else "No complete pooled curve yet."
    (R/"REPORT.md").write_text(f"# HP data-scarcity extension\n\nState: {'safe stop' if error else 'finished' if final else 'in progress'}; blocker: {error or 'none'}. Completed fold-runs: {count}.\n\n## Pooled learning curves\n{summary}\n\nFull per-condition scores, all-class curves, adjacent paired group-bootstrap intervals, convergence controls and fixed ensembles are in CSV/JSON. 100% shared membership is counted once per seed, not duplicated per draw. Uncertainty across draws/seeds is descriptive; group-bootstrap intervals condition on fitted replicates. No extrapolated promise for more data. Blinded validation inspection requires human interpretation; never use it to change training labels. High-confidence mistakes may indicate model limitations or label ambiguity; cannot distinguish without review. Extended 40-equivalent controls are not tuned or chosen by validation.\n\n## Prior evidence\nAstra's 75% frozen pilot had delta -0.00713 with CI crossing zero, so neither a quantity ceiling nor benefit from recovery was established. This crossed experiment estimates sensitivity to approved label count at matched updates and training exposure. Class-specific and joint-error reports distinguish data difficulty from label ambiguity hypotheses. No fold0/test/final fit.\n")
def controller():
    # Existing Wave11 owner remains sole GPU worker until its lock releases.
    d=plan_protocol();status("waiting_for_wave11",priority="C1 confirmation before any curves")
    with (R/"controller.lock").open("a") as own, (W11/"controller.lock").open("a") as prior:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(prior,fcntl.LOCK_EX)
        error=None
        try:
            assert j(W11/"status.json")["stage"] in ("complete","bounded_stop"),"SAFE_STOP prior controller not terminal"
            guard();print("ACQUIRED GPU EXCLUSIVITY",flush=True)
            # Verify generic cache once; all subset membership determined without outcomes.
            meta=j(BASE/"metadata.json");assert meta["strict_sha256"]==sha(STRICT) and sha(BASE/"globals.npy")==meta["globals_sha256"] and pd.read_csv(BASE/"ids.csv").equals(d[COLS])
            for f in FOLDS:
                for draw in DRAWS:membership(d,f,draw)
            if not (R/"milestones/01_protocol_review.json").exists():review(d)  # Amendment 01: sealed review sheets are never regenerated
            publish("01_protocol_review",[R/"protocol.json",R/"PROTOCOL.md",R/S.name,R/"logbook_20261128.txt",R/"memberships",R/"review"])
            # Complete all full seed42 GCE fold predictions first. Preserve original
            # Wave11 independent gate, do not reinterpret a failed gate as promotion.
            for f in [2,1,3,4]:
                n=name("gce",100,0,42,f);status("c1_completion",run=n);run("gce",100,0,42,f)
            pooled("gce",100,0,42);dump(R/"C1_completion.json",dict(original_registry=j(W11/"EXPERIMENT_REGISTRY.json"),scope="full reference OOF for learning curve; original Wave11 gate unchanged",curve="curves/gce_p100_d0_s42_e20/metrics.json"));publish("02_c1_reference",[R/"C1_completion.json"]);report();publish("02_c1_report",[snapshot("02_c1_report")])
            # Cohort ordering: paired methods, all folds, full references then
            # increasingly scarce subsets; fixed crossed design, no outcome pruning.
            queue=[(100,0,s) for s in SEEDS]+[(p,a,s) for a in DRAWS for s in SEEDS for p in [25,50,75]]
            claims=set(j(CLAIMS)["cells"]) if AMEND2.exists() else set();deferred=[]
            for pct,draw,seed in queue:
                for model in MODELS:
                    for f in FOLDS:
                        n=name(model,pct,draw,seed,f);status("fit",run=n)
                        if n in claims and not import_offloaded((model,pct,draw,seed,f)):deferred.append((model,pct,draw,seed,f));continue
                        try:run(model,pct,draw,seed,f)
                        except Exception as e:
                            reg(n,"failed",error=repr(e),traceback=traceback.format_exc());raise # unresolved resume cannot be overwritten; preserve scientific evidence
                    pooled(model,pct,draw,seed);report();publish("summary_"+f"{model}_p{pct}_d{draw}_s{seed}",[snapshot(f"{model}_p{pct}_d{draw}_s{seed}","summary_"+f"{model}_p{pct}_d{draw}_s{seed}")])
            for model in MODELS:
                for pct in (25,100):
                    n=name(model,pct,0,42,1,40);status("convergence",run=n);run(model,pct,0,42,1,40);report();publish("convergence_"+n,[snapshot("convergence_"+n)])
            wait_offloaded(deferred)
        except Exception as e:error=repr(e);traceback.print_exc();dump(R/"failure.json",dict(error=error,traceback=traceback.format_exc()))
        report(True,error);status("complete" if error is None else "safe_stop",error=error,pending_transfers=len(T.pending()));tag="99_final" if error is None else "stop_"+str(time.time_ns());publish(tag,[snapshot(tag)]);print("SCARCITY FINISHED",error,flush=True)
        return error
if __name__=="__main__":
    torch.set_num_threads(4);assert DEVICE.type=="cuda" or os.environ.get("HP_ALLOW_CPU_ADMIN");ap=argparse.ArgumentParser();ap.add_argument("--preflight",action="store_true");ap.add_argument("--seal-amendment",action="store_true");ap.add_argument("--flush",action="store_true");ap.add_argument("--seal-amendment-02",action="store_true");ap.add_argument("--seal-amendment-03",action="store_true");a=ap.parse_args()
    if a.seal_amendment:print(json.dumps(seal_amendment(),indent=1))
    elif a.seal_amendment_02:print(json.dumps(seal_amendment_02(),indent=1))
    elif a.seal_amendment_03:print(json.dumps(seal_amendment_03(),indent=1))
    elif a.flush:print("FLUSH",T.flush(),len(T.pending()),flush=True)
    elif a.preflight:
        d=plan_protocol()
        for f in FOLDS:
            for draw in DRAWS:membership(d,f,draw)
        review(d)
        # exact full seed42 order; every subset fills exactly full exposures.
        for f in FOLDS:
            tr=np.flatnonzero(d.fold.ne(f));ii,v=sequence(tr,len(tr),42,0);rng=np.random.default_rng(1042);assert np.array_equal(ii,rng.permutation(tr)) and np.array_equal(v,rng.integers(0,4,len(tr)))
            for draw in DRAWS:
                for pct in FRACS:
                    q=pd.read_csv(R/"memberships"/f"fold{f}"/f"draw{draw}"/f"p{pct}.csv");ix=pd.Index(d.id).get_indexer(q.id);z,v=sequence(ix,len(tr),43,0);assert len(z)==len(tr) and set(z)<=set(ix)
        print("PREFLIGHT PASS",flush=True)
    else:sys.exit(0 if controller() is None else 75)
