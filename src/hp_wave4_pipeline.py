"""Wave 4 primary development-only pipeline. Teacher delivery precedes GPU experiments."""
import json,math,time,shutil,sys,subprocess,itertools,platform,hashlib,gc
from pathlib import Path
import numpy as np,pandas as pd,torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hp_foundation import ROOT,OUT,MANIFEST,SPLIT,sha,git,load_image
from hp_wave2 import dev,backbone,DEVICE,prefix,tail,reset,sync,hardware,atomic_json,seed_all,WEIGHT_HASH
from hp_wave2_train import frozen_digest
from hp_wave3 import W3,COLS,PC,save,score,readprob
from hp_wave3_train import AdaptedClassifier,ids_hash
from hp_wave2_summary import paired
from hp_wave1_summary import grouped_ci
W4=OUT/"wave4";TRAIN=W4/"train";REF=W3/"train_oof/HP-W3-011_b2_cls_seed42/probabilities.csv"
def status(stage,**kw):atomic_json(W4/"pipeline_status.json",dict(stage=stage,updated_at=time.strftime("%Y-%m-%d %H:%M:%S %z"),**kw))
def audit():
    sub=OUT/"independent_submission_v1";r=json.loads((sub/"completion_report.json").read_text())
    # Byte-integrity verification only, not an inspection of competition predictions.
    for n,h in r["files_sha256"].items():assert sha(sub/n)==h,n
    old={}
    for p in [W3/"train",W3/"train_oof",W3/"inference_oof"]:
        for f in p.rglob("*"):
            if f.is_file():old[str(f.relative_to(OUT))]=sha(f)
    d=dev();assert set(d.fold)=={1,2,3,4}
    atomic_json(W4/"audit.json",dict(independent_submission_files=r["files_sha256"],previous_wave3_files=old,public_score_team_reported=.7846,manifest_sha256=sha(MANIFEST),split_sha256=sha(SPLIT),source_sha256={n:sha(ROOT/"src"/n) for n in ["hp_wave4_teacher.py","hp_wave4_train.py","hp_wave4_pipeline.py","hp_wave3_train.py","hp_wave3.py","hp_wave2.py","hp_wave2_train.py","hp_foundation.py"]},python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),git_commit=git("rev-parse","HEAD"),uv_lock_sha256=sha(ROOT/"uv.lock"),dependencies=subprocess.check_output([sys.executable,"-m","pip","list","--format=json"],text=True) if __import__("importlib").util.find_spec("pip") else subprocess.check_output(["uv","pip","list","--format","json","--python",sys.executable],text=True)))
def qualify(blocks):
    c=W4/f"prefix_base_blocks{blocks}_224_c4";c.mkdir(exist_ok=True)
    q=c/"qualification.json"
    if q.exists():return json.loads(q.read_text())["batch"]
    d=dev();attempts=[]
    for b in (32,16,8):
        try:
            seed_all(42);m,_=backbone("base");m=m.to(DEVICE).eval();x=torch.stack([load_image(i,224) for i in d.id.iloc[:b]]).to(DEVICE)
            with torch.no_grad():
                z=prefix(m,x,blocks);full=m.forward_features(x);t=tail(m,z,blocks)
                ce=float((t[:,0]-full["x_norm_clstoken"]).abs().max());pe=float((t[:,1:]-full["x_norm_patchtokens"]).abs().max());assert ce==0 and pe==0
            net=AdaptedClassifier(m,"cls",blocks).to(DEVICE);net.train();initial=net.train_state();frozen=frozen_digest(net)
            expected={id(p) for l in net.model.blocks[-blocks:] for p in l.parameters()}|{id(p) for p in net.head.parameters()};assert expected=={id(p) for p in net.parameters() if p.requires_grad}
            opt=torch.optim.AdamW([{"params":[p for l in net.model.blocks[-blocks:] for p in l.parameters()],"lr":3e-5},{"params":net.head.parameters(),"lr":.001}],weight_decay=.01)
            reset();sync();start=time.perf_counter()
            for _ in range(32//b):
                loss=torch.nn.functional.cross_entropy(net(z),torch.tensor(d.label.iloc[:b].to_numpy(),device=DEVICE))/(32//b);assert torch.isfinite(loss);loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad) and all(p.grad is None for p in net.parameters() if not p.requires_grad)
            torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1,error_if_nonfinite=True);opt.step();sync()
            h=hardware();assert frozen_digest(net)==frozen and all((v!=initial[k]).any() for k,v in net.train_state().items())
            net.restore(initial);assert all(torch.equal(v,initial[k]) for k,v in net.train_state().items())
            result=dict(blocks=blocks,prefix_boundary=12-blocks,batch=b,accum=32//b,effective_batch=32,trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),cls_max_abs=ce,patch_max_abs=pe,frozen_unchanged=True,all_trainable_changed=True,restore_exact=True,hardware=h,update_seconds=time.perf_counter()-start,failed_attempts=attempts)
            atomic_json(q,result);print("QUALIFIED",result,flush=True);return b
        except torch.cuda.OutOfMemoryError as e:
            attempts.append(dict(batch=b,error=str(e)));print("OOM qualification",blocks,b,flush=True)
        # Release all GPU objects before a smaller-microbatch retry.
        net=m=x=z=full=t=opt=initial=loss=expected=None
        gc.collect();torch.cuda.empty_cache()
    atomic_json(c/"qualification_failed.json",attempts);raise RuntimeError("memory qualification failed")
def cache(blocks):
    c=W4/f"prefix_base_blocks{blocks}_224_c4";b=qualify(blocks);gc.collect();torch.cuda.empty_cache()
    d=dev()[COLS].reset_index(drop=True);shape=(len(d),4,257,768)
    if (c/"metadata.json").exists():
        m=json.loads((c/"metadata.json").read_text());assert m["prefix_sha256"]==sha(c/"prefix.npy") and m["prefix_blocks"]==12-blocks;return b
    assert shutil.disk_usage(c).free>math.prod(shape)*4+8*2**30,"insufficient disk margin"
    status("cache",blocks=blocks,batch=b);m,base=backbone("base");m=m.to(DEVICE).eval();path=c/"prefix.npy"
    identity=dict(blocks=blocks,prefix_blocks=12-blocks,ids_sha256=ids_hash(d),checkpoint_sha256=WEIGHT_HASH["base"],manifest_sha256=sha(MANIFEST),split_sha256=sha(SPLIT),views=[0,90,180,270],preprocessing="Wave 1 full RGB bicubic resize 224, ImageNet mean/std",precision="float32")
    d.to_csv(c/"ids.csv",index=False);prog=c/"progress.json";start=0;prior=0
    if prog.exists():
        a=json.loads(prog.read_text());assert a["identity"]==identity;start=a["completed"];prior=a["seconds"];p=np.lib.format.open_memmap(path,mode="r+");assert p.shape==shape
    else:p=np.lib.format.open_memmap(path,mode="w+",dtype=np.float32,shape=shape)
    reset();t=time.perf_counter()
    with torch.inference_mode():
        for j in range(start,len(d),16):
            x=torch.stack([load_image(i,224) for i in d.id.iloc[j:j+16]]).to(DEVICE)
            for v in range(4):
                z=prefix(m,torch.rot90(x,v,(-2,-1)),blocks);assert torch.isfinite(z).all();p[j:j+len(x),v]=z.cpu().numpy()
            if j%160==0 or j+len(x)==len(d):
                p.flush();atomic_json(prog,dict(identity=identity,completed=j+len(x),total=len(d),seconds=prior+time.perf_counter()-t,hardware=hardware()));print("CACHE",blocks,j+len(x),len(d),flush=True)
    p.flush();sync();atomic_json(c/"metadata.json",dict(**identity,model=base,prefix_sha256=sha(path),ids_csv_sha256=sha(c/"ids.csv"),shape=list(shape),bytes=path.stat().st_size,seconds=prior+time.perf_counter()-t,hardware=hardware()));return b
def fit(e,blocks,seed,fold,b=32,llrd=False):
    status("training",experiment=e,blocks=blocks,seed=seed,fold=fold,batch=b,accum=32//b)
    out=TRAIN/f"{e}_b{blocks}_cls_fold{fold}_seed{seed}"
    args=[sys.executable,"-u",str(ROOT/"src/hp_wave4_train.py"),"train","--id",e,"--blocks",str(blocks),"--fold",str(fold),"--seed",str(seed),"--batch",str(b),"--accum",str(32//b)]
    if llrd:args+=["--llrd"]
    subprocess.run(args,check=True,cwd=ROOT);m=json.loads((out/"metrics.json").read_text());summarize();return m
def diagnostics(name,d,p,extra):
    out=W4/"oof"/name;s=save(out,d,p,extra);conf=p.max(1);err=p.argmax(1)!=d.label.to_numpy()
    s["high_confidence_errors"]={str(t):dict(count=int((err&(conf>=t)).sum()),n_confident=int((conf>=t).sum())) for t in [.8,.9,.95,.99]}
    frame=readprob(out/"probabilities.csv");ref=readprob(REF);ref=ref.set_index("id").loc[frame.id].reset_index();s["paired_vs_two_block_seed42"]=paired(frame,ref,dev().set_index("id"))
    s["group_bootstrap_ci95"]=grouped_ci(frame,d.group.to_numpy())
    atomic_json(out/"metrics.json",s)
    fig,ax=plt.subplots(figsize=(5,4));ax.plot([0,1],[0,1],"--");bins=s["calibration_bins"];ax.scatter([b["confidence"] for b in bins],[b["accuracy"] for b in bins],s=[max(10,b["n"]/3) for b in bins]);ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean confidence",ylabel="Empirical accuracy",title=name);fig.tight_layout();fig.savefig(out/"reliability.png",dpi=120);plt.close(fig)
    return s
def summarize():
    d=dev()[COLS].reset_index(drop=True);ref=readprob(REF).set_index("id").loc[d.id].reset_index();assert ref[COLS].equals(d)
    results=[];groups={};complete={"two_block_seed42":ref[PC].to_numpy()}
    for f in sorted(TRAIN.glob("*/metrics.json")):
        m=json.loads(f.read_text());k=(m["experiment"],m["blocks"],m["seed"]);groups.setdefault(k,[]).append((m,readprob(f.parent/"probabilities.csv")));results.append({n:m[n] for n in ("experiment","blocks","seed","fold","weighted_f1","macro_f1","nll","ece15","brier","seconds","peak_vram_mib","trainable_parameters")})
    pd.DataFrame(results).to_csv(W4/"train_folds.csv",index=False)
    table=[]
    for (e,b,s),items in groups.items():
        if len(items)!=4:continue
        q=pd.concat([x[1] for x in items]).set_index("id").loc[d.id].reset_index();assert q[COLS].equals(d)
        name=f"{e}_b{b}_seed{s}";p=q[PC].to_numpy();complete[name]=p
        ms=[x[0] for x in items];folds=[m["weighted_f1"] for m in ms];a=diagnostics(name,d,p,dict(experiment=e,blocks=b,seed=s,fold_mean=float(np.mean(folds)),fold_sd=float(np.std(folds,ddof=1)),fold_scores={str(m["fold"]):m["weighted_f1"] for m in ms},confirmation_folds_1_3_mean=float(np.mean([m["weighted_f1"] for m in ms if m["fold"]!=4])),seconds=sum(m["seconds"] for m in ms),peak_vram_mib=max(m["peak_vram_mib"] for m in ms),trainable_parameters=ms[0]["trainable_parameters"]))
        table.append(dict(name=name,**{k:a[k] for k in ["weighted_f1","macro_f1","nll","brier","ece15","fold_mean","fold_sd","paired_vs_two_block_seed42"]}))
    seeds={n:p for n,p in complete.items() if n=="two_block_seed42" or n.startswith(("HP-W4-002_","HP-W4-003_"))}
    pairs=[]
    for n1,n2 in itertools.combinations(seeds,2):
        p1,p2=seeds[n1],seeds[n2];a=p1.argmax(1);b=p2.argmax(1);y=d.label.to_numpy();pairs.append(dict(a=n1,b=n2,prediction_agreement=float((a==b).mean()),error_disagreement=float(((a!=y)!=(b!=y)).mean()),both_wrong=float(((a!=y)&(b!=y)).mean())))
    for n in (2,3):
        for keys in itertools.combinations(seeds,n):
            name="ensemble_"+"_".join(k[-2:] for k in keys);p=np.mean([seeds[k] for k in keys],0);a=diagnostics(name,d,p,dict(members=list(keys),equal_weights=True));table.append(dict(name=name,**{k:a[k] for k in ["weighted_f1","macro_f1","nll","brier","ece15","paired_vs_two_block_seed42"]}))
    atomic_json(W4/"oof_summary.json",table);atomic_json(W4/"seed_diversity.json",pairs)
    if not (W4/"oof/two_block_seed42/metrics.json").exists():diagnostics("two_block_seed42",d,complete["two_block_seed42"],dict(reference=True))
def publish():
    # No activation caches or optimizer snapshots sent; explicit immutable files.
    names=["audit.json","train_folds.csv","oof_summary.json","seed_diversity.json","promotion.json","research_report.md"]
    for folder in ("train","oof"):
        for p in sorted((W4/folder).rglob("*")):
            if p.is_file() and p.name in ("config.json","metrics.json","history.json","probabilities.csv","logits.npz","final.pt","reliability.png"):names.append(str(p.relative_to(W4)))
    for c in W4.glob("prefix_base_blocks*"):
        for n in ("metadata.json","qualification.json","ids.csv"):
            if (c/n).exists():names.append(str((c/n).relative_to(W4)))
    for n in ("hp_wave4_teacher.py","hp_wave4_train.py","hp_wave4_pipeline.py","hp_wave4_report.py","hp_04_foundation_model_wave4.ipynb","RESEARCH_LOG_HP.md"):
        p=W4/"reproduction"/n;p.parent.mkdir(exist_ok=True);shutil.copyfile(ROOT/"src"/n,p);names.append(str(p.relative_to(W4)))
    atomic_json(W4/"reproduction_inventory.json",{n:sha(W4/n) for n in names});names.append("reproduction_inventory.json")
    atomic_json(W4/"transfer_files.json",names)
def main():
    torch.set_num_threads(4);W4.mkdir(exist_ok=True);status("awaiting_teachers")
    end=time.monotonic()+3600
    while not (W4/"teachers/complete.json").exists():
        if time.monotonic()>end:raise TimeoutError("teacher phase")
        time.sleep(10)
    status("audit");audit()
    decision=dict(screen_threshold=.005,reference_fold4=.799977288916663,rule="promote four-block only if fold4 improves >=.005; require full CV and positive folds1-3 mean gain before deeper screening; no leaderboard feedback")
    b=cache(4);m=fit("HP-W4-001",4,42,4,b);decision.update(four_block_fold4=m["weighted_f1"],promote_four_block=m["weighted_f1"]>=decision["reference_fold4"]+.005)
    atomic_json(W4/"promotion.json",decision)
    for seed,e in [(43,"HP-W4-002"),(44,"HP-W4-003")]:fit(e,2,seed,4)
    for seed,e in [(43,"HP-W4-002"),(44,"HP-W4-003")]:
        for f in (1,2,3):fit(e,2,seed,f)
    if decision["promote_four_block"]:
        for f in (1,2,3):fit("HP-W4-001",4,42,f,b)
        four=json.loads((W4/"oof/HP-W4-001_b4_seed42/metrics.json").read_text());ref=json.loads((W3/"train_oof/HP-W3-011_b2_cls_seed42/metrics.json").read_text())
        ref123=np.mean([json.loads((W3/"train"/f"HP-W3-011_b2_cls_fold{f}_seed42/metrics.json").read_text())["weighted_f1"] for f in (1,2,3)])
        good=four["weighted_f1"]>ref["weighted_f1"] and four["confirmation_folds_1_3_mean"]>ref123
        decision["four_block_confirmed"]=bool(good)
        if good:
            # One predefined layerwise decay screen, not a sweep. Six-block qualification only if disk/memory/time budget permits.
            ll=fit("HP-W4-005",4,42,4,b,True);decision["llrd_fold4"]=ll["weighted_f1"]
            if shutil.disk_usage(W4).free>18*2**30 and four["seconds"]/4<2400:
                try:
                    b6=cache(6);six=fit("HP-W4-004",6,42,4,b6);decision["six_block_fold4"]=six["weighted_f1"]
                except (RuntimeError,torch.cuda.OutOfMemoryError) as e:decision["six_block_skipped"]=str(e)
            else:decision["six_block_skipped"]="predeclared disk/runtime budget"
    decision["lora"]="deferred pending primary measured evidence and resource review; no environment changes"
    atomic_json(W4/"promotion.json",decision);summarize()
    # Report + executed notebook generated from development-only results.
    subprocess.run([sys.executable,str(ROOT/"src/hp_wave4_report.py")],check=True,cwd=ROOT)
    publish();status("primary_complete",decision=decision);print("WAVE4 PRIMARY COMPLETE",decision,flush=True)
if __name__=="__main__":
    try:main()
    except BaseException as e:status("failed",error=repr(e));raise
