"""HP Wave 8 controller: waits for Wave 7 to finish and release the GPU, then runs the frozen
programme serially (one GPU process at a time). Development only; no final fit/test inference.
Run: cd src && uv run --locked --no-sync python -u hp_wave8_controller.py
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import json,sys,time,subprocess,shutil,fcntl,traceback
from pathlib import Path
from hp_foundation import ROOT,sha
from hp_wave5_audit import STRICT
from hp_wave2 import atomic_json
from hp_wave8_features import R8,BACKBONES,read
from hp_wave8_heads import REPRS,MLP,REC,VARIANTS
W7=ROOT/"outputs/runs/hp/wave7_seed_diversity_20261127"
STAT=R8/"status.json";REG=R8/"registry.json";LOGS=R8/"logs";A=R8/"analysis"
DELL="andre@192.168.1.8";DEST="university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/hp/received_wave8_new_foundation_recurrence_20261127"
BUDGET_H=8.
GATES=dict(
 promotion=dict(blend_gain=.003,macro_drop=.005,focus_class_f1_drop=.02,class_recall_drop=.05,mixed_drop=.01,standalone_gain=.003),
 stageB_screen=dict(rule="a DINOv3 config proceeds to folds 1-3 if fold-4 standalone wF1 >= matched DINOv2-B (same rep/classifier) fold-4 wF1, or fold-4 B3-E1 >= +0.003"),
 adaptation_entry=dict(rule="adapt DINOv3 ViT-S+ final 2 blocks only if the best confirmed DINOv3 frozen probe is within 0.005 (pooled 4-fold) of the matched DINOv2-B frozen probe or passes the heterogeneous promotion gate",tolerance=.005),
 adaptation_screen=dict(rule="fold-4 adapted model proceeds to folds 1-3 if fold-4 standalone >= HP6 fold-4 - 0.03 or fold-4 B3-E1 >= 0",hp6_fold4=.8338844379359772,margin=.03),
 stageC=dict(backbone_rule="token backbone with the higher pooled 4-fold cls_mean logreg wF1",recurrence_gain=.003,match_tolerance=.003,
             conditional_rule="R3mix and the 50%-family comparison run only if pooled R3 >= pooled R1",did_gain=.005,fraction=.5))
SOURCES=["hp_wave8_features.py","hp_wave8_heads.py","hp_wave8_adapt.py","hp_wave8_analysis.py","hp_wave8_controller.py","hp_wave8_report.py"]
def now():return time.strftime("%Y-%m-%dT%H:%M:%S%z")
def status(stage,**kw):atomic_json(STAT,dict(stage=stage,at=now(),**kw))
def reg(tag,state,**kw):
    a=read(REG) if REG.exists() else {};a[tag]=dict(state=state,at=now(),**kw);atomic_json(REG,a)
def protocol():
    p=R8/"protocol.json"
    a=dict(protocol_id="HP-wave8-dinov3-recurrence-v1",frozen_at="before any Wave8 measurement on strict labels",strict_sha256=sha(STRICT),strict_population=dict(images=2104,safety_groups=2097,folds=[1,2,3,4],locked_fold=0),
      backbones={k:{kk:vv for kk,vv in v.items()} for k,v in BACKBONES.items()},representations=REPRS,mlp=MLP,recurrent=REC,variants=VARIANTS,gates=GATES,
      blends=dict(E1="0.5 HP6 s42 + 0.5 X58 original (reference, 0.824357)",B1="0.5 HP6 + 0.5 new",B2="1/3 HP6 + 1/3 X58 original + 1/3 new",B3="0.4 HP6 + 0.4 X58 original + 0.2 new (PRIMARY heterogeneous candidate)"),
      promotion_definition="Promoted iff pooled 4-fold B3-E1 >= +0.003, B3 macro >= E1-0.005, class 0/6/7 F1 drops <= 0.02, no class (support>=15) recall drop >0.05, mixture_A B3-E1 >= -0.01 when available, folds 1-3 B3-E1 > 0; OR standalone new-HP6 >= +0.003 with macro >= -0.005. Practical screen, not a significance test.",
      bootstrap=dict(unit="safety group within fold",reps=2000,seed=20261127),
      schedule=["wait: Wave7 status complete/failed, Wave7 controller lock free, GPU idle, temp<=65C","qualify 4 backbones (FP32 vs FP16/BF16 autocast)","extract identity features; corrupted (mixture_A, blur_1.5) for dinov3_vitsp16 and dinov2_vitb14 if budget",
                "Stage B fold-4 screen: 4 backbones x 4 reprs logreg + cls_mean MLP","confirmation folds 1-3: cls_mean logreg for all backbones + screened DINOv3 configs and matched DINOv2-B controls","Stage C on chosen token backbone: R0,R1,R2,R3,I3 x 3 seeds all folds; contrasts",
                "conditional R3mix + 50% families","conditional DINOv3 ViT-S+ last-2-block adaptation","report, SHA256SUMS, transfer"],
      budget=dict(gpu_hours=BUDGET_H,min_disk_gib=6,thermal_cooldown_c=84,thermal_stop_c=92,start_max_temp_c=65),
      dependencies="isolated vendor/pylib: timm 1.0.20, safetensors 0.6.2, torchvision 0.29.1+cu126 (no change to the locked uv environment)",
      scope="Strict development only; no fold 0, test, Kaggle, final fit, commits or pushes; no astronomy/satellite checkpoints.",source_sha256={n:sha(ROOT/"src"/n) for n in SOURCES if (ROOT/"src"/n).exists()})
    if p.exists():
        old=read(p);assert {k:v for k,v in old.items() if k!="source_sha256"}=={k:v for k,v in a.items() if k!="source_sha256"},"protocol drift"
    else:atomic_json(p,a)
def gpu_state():
    o=subprocess.run(["nvidia-smi","--query-gpu=temperature.gpu,utilization.gpu,memory.used","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout.strip().split(",")
    return dict(temp=int(o[0]),util=int(o[1]),mem=int(o[2]))
def wave7_done():
    s=read(W7/"status.json").get("stage") if (W7/"status.json").exists() else None
    if s not in ("complete","failed"):return False
    with (W7/"controller.lock").open("a") as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(f,fcntl.LOCK_UN);return True
        except BlockingIOError:return False
def wait_gpu():
    status("waiting_for_wave7")
    while not wave7_done():time.sleep(60)
    reg("wave7_release","observed",wave7_status=read(W7/"status.json"))
    status("waiting_for_idle_cool_gpu")
    while True:
        g=gpu_state()
        if g["util"]<10 and g["mem"]<700 and g["temp"]<=65:return g
        time.sleep(30)
def cmd(tag,script,*args):
    LOGS.mkdir(exist_ok=True);p=LOGS/f"{tag}_{time.time_ns()}.log";status("running",task=tag,log=str(p.relative_to(R8)));reg(tag,"running",command=[script,*args])
    env=dict(os.environ)
    with p.open("x") as f:a=subprocess.run([sys.executable,"-u",str(ROOT/"src"/script),*args],cwd=ROOT/"src",stdout=f,stderr=subprocess.STDOUT,env=env)
    if a.returncode:
        tail=p.read_text()[-2500:];reg(tag,"failed",exit_code=a.returncode,tail=tail[-1200:]);print("FAILED",tag,tail[-800:],flush=True);return False
    reg(tag,"complete",log=str(p.relative_to(R8)));return True
def retry(tag,script,*args):
    for i in range(3):
        if cmd(tag+("" if i==0 else f"_retry{i}"),script,*args):return True
        t=(read(REG)[tag+("" if i==0 else f"_retry{i}")].get("tail",""))
        if "thermal" in t or "cool" in t:time.sleep(300);continue
        return False
    return False
def transfer(tag):
    skip=lambda p:p.suffix in (".pt",".tmp",".lock",".npy") or "vendor" in p.parts or p.name.startswith("controller") or p.parent.name=="transfer_manifests" or (p.suffix==".safetensors")
    files=sorted(str(p.relative_to(R8)) for p in R8.rglob("*") if p.is_file() and not skip(p))
    tm=R8/"transfer_manifests";tm.mkdir(exist_ok=True);mf=tm/f"SHA256SUMS_{tag}.txt";mf.write_text("".join(f"{sha(R8/f)}  {f}\n" for f in files))
    big={str(p.relative_to(R8)):sha(p) for p in sorted(R8.rglob("*")) if p.is_file() and (p.suffix in (".pt",".npy",".safetensors")) and "vendor" not in p.parts};atomic_json(tm/f"not_transferred_{tag}.json",big)
    lst=tm/f"files_{tag}.txt";lst.write_text("\n".join(files+[str(mf.relative_to(R8)),f"transfer_manifests/not_transferred_{tag}.json"])+"\n")
    try:
        subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=20",DELL,f"mkdir -p {DEST}"],check=True,timeout=60)
        subprocess.run(["rsync","-a","--files-from",str(lst),str(R8)+"/",f"{DELL}:{DEST}/"],check=True,timeout=3600)
        v=subprocess.run(["ssh","-o","BatchMode=yes",DELL,f"cd {DEST} && sha256sum -c --quiet transfer_manifests/SHA256SUMS_{tag}.txt && echo VERIFIED"],capture_output=True,text=True,timeout=600)
        rec=dict(at=now(),files=len(files),verified=v.returncode==0 and "VERIFIED" in v.stdout,dest=f"{DELL}:{DEST}",manifest_sha256=sha(mf))
    except Exception as e:rec=dict(at=now(),verified=False,error=repr(e))
    t=read(R8/"transfers.json") if (R8/"transfers.json").exists() else {};t[tag]=rec;atomic_json(R8/"transfers.json",t);print("TRANSFER",tag,rec.get("verified"),flush=True)
def milestone(tag):
    subprocess.run([sys.executable,"-u",str(ROOT/"src/hp_wave8_report.py")],cwd=ROOT/"src");transfer(tag)
def decision(k,v):
    a=read(R8/"decisions.json") if (R8/"decisions.json").exists() else {};a[k]=v;atomic_json(R8/"decisions.json",a)
def m(path):
    p=R8/path;return read(p) if p.exists() else None
def probe_ok(name,rep,clf,folds):return all((R8/"probes"/f"{name}_{rep}_{clf}"/f"fold{f}"/"metrics.json").exists() for f in folds)
def main():
    R8.mkdir(parents=True,exist_ok=True);protocol();repro=R8/"reproduction";repro.mkdir(exist_ok=True)
    for n in SOURCES:
        if (ROOT/"src"/n).exists():shutil.copyfile(ROOT/"src"/n,repro/n)
    with (R8/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            milestone("00_protocol");g=wait_gpu();reg("gpu_acquired","ok",gpu=g);t0=time.monotonic();left=lambda:BUDGET_H*3600-(time.monotonic()-t0)
            # Stage A — qualification and extraction
            for b in BACKBONES:
                if not (R8/"qualification"/b/"qualification.json").exists():retry(f"qualify_{b}","hp_wave8_features.py","qualify",b)
            for b in BACKBONES:
                if (R8/"qualification"/b/"qualification.json").exists():retry(f"extract_{b}","hp_wave8_features.py","extract",b)
            for b in ("dinov3_vitsp16","dinov2_vitb14"):
                est=read(R8/"qualification"/b/"qualification.json")["estimated_full_extraction_seconds"] if (R8/"qualification"/b/"qualification.json").exists() else 1e9
                for c in ("mixture_A","blur_1.5"):
                    if left()>6*3600 and est<1800:retry(f"extract_{b}_{c}","hp_wave8_features.py","extract",b,"--cond",c)
                    else:reg(f"extract_{b}_{c}","skipped_budget",estimate=est)
            ok=[b for b in BACKBONES if (R8/"features"/b/"metadata.json").exists()];decision("extracted",ok);milestone("A_features")
            # Stage B — fold-4 screen
            for b in ok:
                for r in REPRS:cmd(f"probe_{b}_{r}_logreg_f4","hp_wave8_heads.py","probe",b,r,"--clf","logreg","--folds","4")
                cmd(f"probe_{b}_cls_mean_mlp_f4","hp_wave8_heads.py","probe",b,"cls_mean","--clf","mlp","--folds","4")
            confirm=set((b,"cls_mean","logreg") for b in ok);scr={}
            for b in ok:
                for r in REPRS:
                    for c in ("logreg","mlp"):
                        if probe_ok(b,r,c,[4]):
                            subprocess.run([sys.executable,"-u",str(ROOT/"src/hp_wave8_analysis.py"),"screen",f"{b}_{r}_{c}",f"probes/{b}_{r}_{c}"],cwd=ROOT/"src")
                            s=m(f"analysis/screen_{b}_{r}_{c}.json");scr[f"{b}_{r}_{c}"]=dict(wf1=s["standalone"]["weighted_f1"],b3=s["B3_minus_E1"]["delta"]) if s else None
            for b in [x for x in ok if x.startswith("dinov3")]:
                cands=[(k,v) for k,v in scr.items() if v and k.startswith(b+"_")]
                for k,v in cands:
                    r,c=k[len(b)+1:].rsplit("_",1);ctl=scr.get(f"dinov2_vitb14_{r}_{c}")
                    if (ctl and v["wf1"]>=ctl["wf1"]) or v["b3"]>=.003:confirm.add((b,r,c));confirm.add(("dinov2_vitb14",r,c))
            decision("stageB_screen",dict(fold4=scr,confirmation_set=sorted(map(list,confirm))))
            for b,r,c in sorted(confirm):cmd(f"probe_{b}_{r}_{c}_f123","hp_wave8_heads.py","probe",b,r,"--clf",c,"--folds","1,2,3")
            for b,r,c in sorted(confirm):
                if probe_ok(b,r,c,[1,2,3,4]):cmd(f"cand_{b}_{r}_{c}","hp_wave8_analysis.py","candidate",f"probe_{b}_{r}_{c}",f"probes/{b}_{r}_{c}","1,2,3,4")
            milestone("B_frozen_probes")
            # Stage C — recurrence on the stronger token backbone
            pooled={b:m(f"analysis/candidate_probe_{b}_cls_mean_logreg.json") for b in ("dinov3_vitsp16","dinov2_vitb14")}
            pooled={b:v["scopes"]["pooled"]["standalone"]["weighted_f1"] for b,v in pooled.items() if v}
            cb=max(pooled,key=pooled.get) if pooled else "dinov2_vitb14";decision("stageC_backbone",dict(choice=cb,pooled_cls_mean_logreg=pooled))
            for v in ("R0","R1","R2","R3","I3"):
                if left()>1800:cmd(f"rec_{cb}_{v}","hp_wave8_heads.py","recurrent",cb,v,"--folds","4,1,2,3")
            P=lambda v:f"recurrent/{cb}_{v}"
            for a,b,t in (("R0","R1","R1_vs_R0"),("R1","R2","R2_vs_R1"),("R1","R3","R3_vs_R1"),("I3","R3","R3_vs_I3"),("R1","I3","I3_vs_R1")):
                if all((R8/P(x)/f"fold{f}"/"metrics.json").exists() for x in (a,b) for f in (1,2,3,4)):cmd(f"contrast_{t}","hp_wave8_analysis.py","contrast",P(a),P(b),"1,2,3,4",t)
            for v in ("R1","R3","I3"):
                if all((R8/P(v)/f"fold{f}"/"metrics.json").exists() for f in (1,2,3,4)):cmd(f"cand_rec_{v}","hp_wave8_analysis.py","candidate",f"rec_{cb}_{v}",P(v),"1,2,3,4")
            c31=m("analysis/contrast_R3_vs_R1.json");cond=bool(c31 and c31["pooled"]["b"]>=c31["pooled"]["a"]);decision("stageC_conditional",dict(R3_ge_R1=cond))
            if cond and left()>1800:
                cmd(f"rec_{cb}_R3mix","hp_wave8_heads.py","recurrent",cb,"R3mix","--folds","4,1,2,3");cmd("contrast_R3mix_vs_R3","hp_wave8_analysis.py","contrast",P("R3"),P("R3mix"),"1,2,3,4","R3mix_vs_R3")
                for v in ("R1","R3"):cmd(f"rec_{cb}_{v}_frac50","hp_wave8_heads.py","recurrent",cb,v,"--folds","4,1,2,3","--fraction","0.5")
                cmd("did","hp_wave8_analysis.py","did",P("R1"),P("R3"),P("R1")+"_frac50",P("R3")+"_frac50")
            milestone("C_recurrence")
            # Conditional adaptation of DINOv3 ViT-S+
            pairs=[]
            for b,r,c in sorted(confirm):
                if b.startswith("dinov3"):
                    x=m(f"analysis/candidate_probe_{b}_{r}_{c}.json");y=m(f"analysis/candidate_probe_dinov2_vitb14_{r}_{c}.json")
                    if x and y:pairs.append(dict(config=f"{b}_{r}_{c}",dinov3=x["scopes"]["pooled"]["standalone"]["weighted_f1"],dinov2b=y["scopes"]["pooled"]["standalone"]["weighted_f1"],promoted=x["gate"]["promoted"]))
            best=max(pairs,key=lambda z:z["dinov3"],default=None)
            entry=bool(best and (best["dinov3"]>=best["dinov2b"]-GATES["adaptation_entry"]["tolerance"] or best["promoted"]))
            decision("adaptation_entry",dict(pairs=pairs,best=best,entry=entry))
            if entry and left()>3600:
                if retry("adapt_qualify","hp_wave8_adapt.py","qualify"):
                    q=read(R8/"adapt/qualification/qualification.json")
                    if q["qualified"] and left()>q["estimated_fold_training_seconds"]*1.3+900 and retry("adapt_fold4","hp_wave8_adapt.py","fit","--fold","4"):
                        cmd("screen_adapt","hp_wave8_analysis.py","screen","adapt_f4",f"adapt/dinov3_vitsp16_last2");s=m("analysis/screen_adapt_f4.json")
                        go=s["standalone"]["weighted_f1"]>=GATES["adaptation_screen"]["hp6_fold4"]-GATES["adaptation_screen"]["margin"] or s["B3_minus_E1"]["delta"]>=0
                        decision("adaptation_screen",dict(fold4=s["standalone"]["weighted_f1"],b3=s["B3_minus_E1"]["delta"],proceed=bool(go)))
                        if go:
                            done=True
                            for f in (1,2,3):
                                if left()<q["estimated_fold_training_seconds"]*1.3+900 or not retry(f"adapt_fold{f}","hp_wave8_adapt.py","fit","--fold",str(f)):done=False;reg("adapt_confirmation","incomplete",fold=f);break
                            if done:cmd("cand_adapt","hp_wave8_analysis.py","candidate","adapt_dinov3_vitsp16_last2","adapt/dinov3_vitsp16_last2","1,2,3,4")
            else:reg("adaptation","not_run",entry=bool(entry))
            milestone("D_adaptation")
            status("complete");milestone("99_final");print("WAVE8 COMPLETE",flush=True)
        except BaseException as e:
            status("failed",error=repr(e));traceback.print_exc()
            try:milestone("98_failure")
            except Exception:pass
            raise
if __name__=="__main__":main()
