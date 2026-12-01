"""Serial, resumable HP Wave 7 controller (development only; no final fit, no test inference).

One GPU process at a time. Gates frozen in protocol.json before any Wave7 outcome.
Milestones are transferred to Dell (non-checkpoint files) and verified with sha256sum.
Run:  uv run --locked --no-sync python -u src/hp_wave7_controller.py
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import json,sys,time,subprocess,shutil,fcntl,traceback
from pathlib import Path
from hp_foundation import ROOT,sha
from hp_wave5_audit import STRICT
from hp_wave2 import atomic_json
from hp_wave7 import R,ARMS,EVAL_EPOCHS,epsilon,read
STAT=R/"status.json";REG=R/"registry.json";M=R/"milestones";LOGS=R/"logs"
DELL="andre@192.168.1.8";DEST="university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/hp/received_wave7_seed_diversity_20261127"
GATES=dict(
 seed=dict(weighted_gain=.003,macro_drop=.005,class_f1_drop=.05,nll_increase=.02,ece_increase=.01,heterogeneous_min_delta=0.,mixed_drop=.01),
 curriculum=dict(screen_weighted_gain=.005,macro_drop=.005,recall_drop=.10,ece_increase=.01,nll_increase=.05,heterogeneous_drop=.003,confirm_weighted_gain=.003,confirm_min_positive_folds=2),
 epoch16=dict(pooled_max_loss=.005,fold_max_loss=.01,min_folds_within=3))
SOURCES=["hp_wave7.py","hp_wave7_analysis.py","hp_wave7_controller.py","hp_wave7_report.py","hp_wave5_train.py","hp_wave6_train.py","hp_wave6_analysis.py"]
def now():return time.strftime("%Y-%m-%dT%H:%M:%S%z")
def status(stage,**kw):atomic_json(STAT,dict(stage=stage,at=now(),**kw))
def reg(tag,state,**kw):
    a=read(REG) if REG.exists() else {};a[tag]=dict(state=state,at=now(),**kw);atomic_json(REG,a)
def protocol():
    p=R/"protocol.json"
    a=dict(protocol_id="HP-wave7-seed-curriculum-v1",frozen_at="before any Wave7 training outcome",strict_sha256=sha(STRICT),strict_population=dict(images=2104,safety_groups=2097,folds=[1,2,3,4],locked_fold=0),
      arms={k:dict(v,label_smoothing_by_epoch=[epsilon(v["smoothing"],e) for e in range(1,21)]) for k,v in ARMS.items()},eval_epochs=list(EVAL_EPOCHS),gates=GATES,
      seed_candidates=dict(A="HP6 seed42 (Wave5 six_block)",B="HP6 seed43",C="0.5 A + 0.5 B (primary seed-diversity candidate)"),
      heterogeneous_candidates={"1":"0.5 s42 + 0.5 X58 original","2":"0.5 s43 + 0.5 X58 original","3":"0.25 s42 + 0.25 s43 + 0.5 X58 original","4":"0.3 s42 + 0.3 s43 + 0.2 X58 original + 0.2 X58 mild","5":"0.3 s42 + 0.3 s43 + 0.2 X58 original + 0.2 Dell permutation"},
      heterogeneous_definitions=dict(x58_original="X58 Shared-C4 strict OOF seed43 baseline (wave6_morphology_recovery metrics/oof/baseline_identity.csv; == wave5 baseline_oof, sha 1beb9487...)",x58_mild="X58 wave6 metrics/oof/mild_identity.csv (complete strict OOF)",dell_perm="mean of Dell Wave9 permutation primary/seed43/seed44 strict OOF clean_d4 (as in HP Wave6 ensembles)",paired_references=["cand3 vs cand1","cand4 vs 0.6 s42+0.2 X58o+0.2 X58m","cand5 vs 0.6 s42+0.2 X58o+0.2 Dell perm"]),
      gate_definitions=dict(
        seed="Promote s43 into the HP6 component iff pooled 4-fold C-A weighted F1 >= +0.003, macro delta >= -0.005, no class (support>=15) F1 drop >0.05, NLL(C)<=NLL(A)+0.02, ECE(C)<=ECE(A)+0.01, cand3-cand1 >= 0, mixture_A C-A >= -0.01.",
        curriculum_screen="Fold 4 (exploratory) vs matched HP6 seed42: weighted >= +0.005, macro >= -0.005, no class (support>=15) recall drop >0.10, ECE increase <=0.01, NLL increase <=0.05, 50/50 X58-original ensemble delta >= -0.003.",
        curriculum_confirmation="Folds 1-3 pooled vs matched HP6 seed42: weighted >= +0.003, >=2/3 folds positive, macro >= -0.005, no recall collapse, X58 ensemble delta >= -0.003. 4-fold aggregate reported separately. No schedule change after confirmation results.",
        stage_E="decay5_8 schedule (eps .1 for epochs 1-4; .08,.06,.04,.02 for 5-8; 0 after) only if the switch4 fold-4 screen passes; same screen gates; compared also against switch4.",
        epoch16="s43 epoch16 'competitive' iff pooled epoch20-epoch16 <= 0.005 and per-fold loss <= 0.01 in >=3/4 folds; only then prepare (not launch) a fixed-budget proposal."),
      bootstrap=dict(unit="safety group resampled within fold (stratified), multinomial weights",reps=2000,seed=20261127,source="hp_wave6_analysis.draws/boot"),
      schedule=["A: hp6_s43 folds 4,1,2,3 (checkpoints 4/8/12/16/20; full state at 16)","bench hp6_s42+hp6_s43 all folds (Wave6 native corruption conditions)","C/G: seed diversity + epoch16 analyses",
                "D: hp6_ls4_s42 fold4 -> screen","F: if passed, hp6_ls4_s42 folds1-3 -> confirmation","E: if screen passed, hp6_lsdecay_s42 fold4","F-seed: if confirmed, hp6_ls4_s43 fold4 vs hp6_s43 fold4"],
      budget=dict(max_controller_hours=24,min_disk_gib=6,thermal_stop_c=92,cooldown_c=84,max_thermal_retries=2,checkpoint_disk_estimate_gib=dict(hp6_s43=4*(5*0.17+0.51),curriculum_per_fold=5*0.17,ls4_s42_fold4_extra=0.51,transient_last_pt=0.51)),
      scope="Strict development only. No final fitting, competition inference, leaderboard use, Kaggle submission, commits or pushes. S3 public .8371 is team-reported context only.",
      source_sha256={n:sha(ROOT/"src"/n) for n in SOURCES if (ROOT/"src"/n).exists()})
    if p.exists():
        old=read(p);assert {k:v for k,v in old.items() if k!="source_sha256"}=={k:v for k,v in a.items() if k!="source_sha256"},"protocol drift"
    else:atomic_json(p,a)
    return read(p)
def cmd(tag,script,*args):
    LOGS.mkdir(exist_ok=True);p=LOGS/f"{tag}_{time.time_ns()}.log";reg(tag,"running",command=[script,*args],log=str(p.relative_to(R)));status("running",task=tag,log=str(p.relative_to(R)))
    with p.open("x") as f:a=subprocess.run([sys.executable,"-u",str(ROOT/"src"/script),*args],cwd=ROOT/"src",stdout=f,stderr=subprocess.STDOUT)
    if a.returncode:
        tail=p.read_text()[-3000:];reg(tag,"failed",exit_code=a.returncode,log=str(p.relative_to(R)),tail=tail[-1500:]);print("FAILED",tag,tail[-1200:],flush=True);return False,tail
    reg(tag,"complete",log=str(p.relative_to(R)));return True,""
def fit(arm,fold):
    o=R/"train"/arm/f"fold{fold}"
    if (o/"metrics.json").exists():
        m=read(o/"artifact_manifest.json");assert all(sha(o/k)==v for k,v in m.items()),"artifact hash mismatch";return True
    tag=f"fit_{arm}_fold{fold}"
    for attempt in range(3):
        ok,tail=cmd(tag+("" if attempt==0 else f"_resume{attempt}"),"hp_wave7.py","fit",arm,"--fold",str(fold))
        if ok:return True
        if ("thermal" in tail or "failed to cool" in tail) and (o/"last.pt").exists():status("thermal_cooldown",task=tag);time.sleep(300);continue
        return False
    return False
def bench(fold,names):
    if all((R/"bench"/n/f"fold{fold}"/"benchmark.json").exists() for n in names):return True
    for attempt in range(2):
        ok,tail=cmd(f"bench_{'_'.join(names)}_fold{fold}"+("" if attempt==0 else "_retry"),"hp_wave7.py","bench",*names,"--fold",str(fold))
        if ok:return True
        if "thermal" in tail or "cool" in tail:time.sleep(300);continue
        return False
    return False
def analysis(tag,*args):
    ok,_=cmd(tag,"hp_wave7_analysis.py",*args);return ok
def transfer(tag):
    """Copy all non-checkpoint files to Dell and verify every hash there."""
    files=sorted(str(p.relative_to(R)) for p in R.rglob("*") if p.is_file() and p.suffix not in (".pt",".tmp",".lock") and not p.name.startswith("controller") and p.parent.name!="transfer_manifests")
    tm=R/"transfer_manifests";tm.mkdir(exist_ok=True);mf=tm/f"SHA256SUMS_{tag}.txt"
    mf.write_text("".join(f"{sha(R/f)}  {f}\n" for f in files))
    ckpts={str(p.relative_to(R)):sha(p) for p in sorted(R.rglob("*.pt")) if p.name!="last.pt"};atomic_json(tm/f"checkpoints_{tag}.json",ckpts)
    files+= [str(mf.relative_to(R)),f"transfer_manifests/checkpoints_{tag}.json"]
    lst=tm/f"files_{tag}.txt";lst.write_text("\n".join(files)+"\n")
    try:
        subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=20",DELL,f"mkdir -p {DEST}"],check=True,timeout=60)
        subprocess.run(["rsync","-a","--files-from",str(lst),str(R)+"/",f"{DELL}:{DEST}/"],check=True,timeout=3600)
        v=subprocess.run(["ssh","-o","BatchMode=yes",DELL,f"cd {DEST} && sha256sum -c --quiet transfer_manifests/SHA256SUMS_{tag}.txt && echo VERIFIED"],capture_output=True,text=True,timeout=600)
        ok=v.returncode==0 and "VERIFIED" in v.stdout
        rec=dict(tag=tag,at=now(),files=len(files),verified=ok,dest=f"{DELL}:{DEST}",manifest_sha256=sha(mf),stderr=v.stderr[-500:],checkpoints_not_transferred=len(ckpts))
    except Exception as e:rec=dict(tag=tag,at=now(),verified=False,error=repr(e))
    t=read(R/"transfers.json") if (R/"transfers.json").exists() else {};t[tag]=rec;atomic_json(R/"transfers.json",t);print("TRANSFER",tag,rec.get("verified"),flush=True);return rec.get("verified",False)
def milestone(tag):
    M.mkdir(exist_ok=True);atomic_json(M/f"{tag}.json",dict(tag=tag,at=now(),registry=read(REG) if REG.exists() else {}))
    subprocess.run([sys.executable,"-u",str(ROOT/"src/hp_wave7_report.py")],cwd=ROOT/"src")
    transfer(tag)
def decision(key,value):
    a=read(R/"decisions.json") if (R/"decisions.json").exists() else {};a[key]=value;atomic_json(R/"decisions.json",a)
def gate(path):
    p=R/"analysis"/path;return read(p)["gate"]["passed"] if p.exists() else None
def main():
    R.mkdir(parents=True,exist_ok=True);M.mkdir(exist_ok=True);protocol()
    repro=R/"reproduction";repro.mkdir(exist_ok=True)
    for n in SOURCES:
        if (ROOT/"src"/n).exists():shutil.copyfile(ROOT/"src"/n,repro/n)
    with (R/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)   # duplicate-run prevention
        deadline=time.monotonic()+24*3600;left=lambda:deadline-time.monotonic()
        try:
            status("started");milestone("00_protocol")
            # Stage A — HP6 seed 43 on all four strict folds (fold 4 first for qualification).
            for f in (4,1,2,3):
                if not fit("hp6_s43",f):raise RuntimeError(f"hp6_s43 fold{f} failed")
                milestone(f"A_hp6_s43_fold{f}")
            # Corruption benchmark for seeds 42 and 43 (shared transformed inputs and prefix).
            for f in (4,1,2,3):
                if not bench(f,["hp6_s42","hp6_s43"]):reg(f"bench_fold{f}","failed")
            analysis("analysis_seed","seed");analysis("analysis_epoch16","epoch","hp6_s43")
            decision("seed_diversity",dict(passed=gate("seed_diversity.json")));decision("epoch16_s43",dict(competitive=read(R/"analysis/epoch_budget_hp6_s43.json")["gate"].get("competitive") if (R/"analysis/epoch_budget_hp6_s43.json").exists() else None))
            milestone("C_seed_diversity")
            # Stage D — switch4 curriculum, fold 4 seed 42 screen.
            if not fit("hp6_ls4_s42",4):raise RuntimeError("hp6_ls4_s42 fold4 failed")
            bench(4,["hp6_ls4_s42"]);analysis("analysis_ls4_screen","curriculum","hp6_ls4_s42","4","screen")
            screen=gate("curriculum_hp6_ls4_s42_screen.json");decision("ls4_screen",dict(passed=screen));milestone("D_ls4_screen")
            if screen:
                # Stage F — confirmation on folds 1-3 (fixed schedule).
                done=True
                for f in (1,2,3):
                    if left()<3.5*3600:reg("ls4_confirmation","incomplete_budget",last_fold=f);done=False;break
                    if not fit("hp6_ls4_s42",f):done=False;break
                    milestone(f"F_ls4_fold{f}")
                if done:
                    analysis("analysis_ls4_confirm","curriculum","hp6_ls4_s42","1,2,3","confirmation");analysis("analysis_ls4_aggregate","curriculum","hp6_ls4_s42","1,2,3,4","aggregate")
                    for f in (1,2,3):bench(f,["hp6_ls4_s42"])
                conf=gate("curriculum_hp6_ls4_s42_confirmation.json");decision("ls4_confirmation",dict(passed=conf));milestone("F_ls4_confirmation")
                # Stage E — single frozen gradual schedule, fold 4.
                if left()>3.5*3600 and fit("hp6_lsdecay_s42",4):
                    analysis("analysis_decay_screen","curriculum","hp6_lsdecay_s42","4","screen");analysis("analysis_decay_vs_ls4","curriculum","hp6_lsdecay_s42","4","screen_vs_switch4","hp6_ls4_s42")
                    decision("decay_screen",dict(passed=gate("curriculum_hp6_lsdecay_s42_screen.json")));milestone("E_decay_screen")
                else:reg("hp6_lsdecay_s42","skipped_budget_or_failure")
                # Independent-seed check of the curriculum.
                if conf and left()>3.5*3600 and fit("hp6_ls4_s43",4):
                    analysis("analysis_ls4_s43","curriculum","hp6_ls4_s43","4","seed43_screen","hp6_s43");decision("ls4_s43_screen",dict(passed=gate("curriculum_hp6_ls4_s43_seed43_screen.json")));milestone("F_ls4_s43")
            else:
                for n in ("hp6_lsdecay_s42","hp6_ls4_s43"):reg(n,"not_run_primary_screen_failed")
                reg("hp6_ls4_s42_confirmation","not_run_primary_screen_failed")
            status("complete");milestone("99_final");print("WAVE7 COMPLETE",flush=True)
        except BaseException as e:
            status("failed",error=repr(e));traceback.print_exc()
            try:milestone("98_failure_snapshot")
            except Exception:pass
            raise
if __name__=="__main__":main()
