"""Bounded Wave 5 research controller. All GPU experiments serial, strict development only.

The first control fold was started by the operator before this controller. No
candidate fit begins until that control has finished. Failed candidates are
recorded and skipped rather than repeatedly retried or silently changed.
"""
import json,time,sys,subprocess,shutil,platform,math
from pathlib import Path
import numpy as np,pandas as pd
from hp_wave5_audit import W5,ROOT,STRICT,ASTRA,load_strict
from hp_foundation import sha,OUT
from hp_wave2 import atomic_json
from hp_wave3 import score,save,PC
from hp_wave2_summary import paired
from hp_wave5_train import SPECS,enrich
TRAIN=W5/"train"
POLICY=W5/"protocol.json"
STATUS=W5/"pipeline_status.json"
GATES=dict(weighted_delta=.005,macro_max_drop=.005,nll_max_increase=.10,targeted_confusion_max_increase=3,qualification_max_fold_seconds=5400,max_confirmed_candidates=2,confirmation_min_pooled_delta=.005,confirmation_min_better_folds_123=2)
def status(stage,**kw):
    atomic_json(STATUS,dict(stage=stage,updated_at=time.strftime("%Y-%m-%d %H:%M:%S %z"),**kw))
def read(p):return json.loads(p.read_text())
def proc(*args):
    subprocess.run([sys.executable,"-u",str(ROOT/"src"/args[0]),*args[1:]],cwd=ROOT,check=True)
def mpath(name,fold):return TRAIN/name/f"fold{fold}"/"metrics.json"
def pred(name,fold):
    f=pd.read_csv(mpath(name,fold).parent/"probabilities.csv");f["prediction"]=f[PC].to_numpy().argmax(1);return f
def qualify(name,decisions):
    p=W5/"qualification"/name/"qualification.json"
    if not p.exists():
        status("qualification",experiment=name)
        try:proc("hp_wave5_train.py","qualify",name)
        except subprocess.CalledProcessError as e:
            decisions[name]={"status":"qualification_failed","reason":str(e)};atomic_json(W5/"decisions.json",decisions);return False
    q=read(p);passed=q["safe"] and q["estimated_fold_training_seconds"]<=GATES["qualification_max_fold_seconds"]
    if not passed:
        decisions[name]={"status":"qualification_budget_or_memory_stop","qualification":q};atomic_json(W5/"decisions.json",decisions)
    return passed
def fit(name,fold,decisions):
    p=mpath(name,fold)
    if p.exists():return read(p)
    status("training",experiment=name,fold=fold)
    try:proc("hp_wave5_train.py","fit",name,"--fold",str(fold));return read(p)
    except subprocess.CalledProcessError as e:
        decisions.setdefault(name,{})["failed_fold_"+str(fold)]=str(e);atomic_json(W5/"decisions.json",decisions);return None
def compare(name,fold,d):
    a=read(mpath(name,fold));b=read(mpath("hp4_control",fold));ci=paired(pred(name,fold),pred("hp4_control",fold),d.set_index("id"))
    dt=a["weighted_f1"]-b["weighted_f1"];dm=a["macro_f1"]-b["macro_f1"];dn=a["nll"]-b["nll"];dc=sum(a["targeted_confusions"].values())-sum(b["targeted_confusions"].values())
    gate=dt>=GATES["weighted_delta"] and dm>=-GATES["macro_max_drop"] and dn<=GATES["nll_max_increase"] and dc<=GATES["targeted_confusion_max_increase"]
    return dict(weighted_delta=dt,macro_delta=dm,nll_delta=dn,targeted_confusion_delta=dc,paired=ci,screen_pass=bool(gate))
def summarize(decisions):
    d=load_strict();table=[];complete={}
    for name in SPECS:
        found=[]
        for fold in (1,2,3,4):
            if not mpath(name,fold).exists():continue
            m=read(mpath(name,fold));found.append(m)
            table.append({k:m[k] for k in ["experiment","fold","weighted_f1","macro_f1","accuracy","nll","brier","ece15","trainable_parameters","seconds","peak_allocated_mib","peak_reserved_mib","training_exposures","optimizer_updates","final_loss","inference_seconds","targeted_confusions"]})
        if len(found)==4:
            p=pd.concat([pred(name,f) for f in (1,2,3,4)]).set_index("id").loc[d.id].reset_index()
            assert np.array_equal(p.label,d.label) and np.array_equal(p.fold,d.fold) and np.array_equal(p.group,d.group)
            z=p[PC].to_numpy();out=W5/"oof"/name;out.mkdir(parents=True,exist_ok=True);m=enrich(save(out,d,z,dict(experiment=name,fold_scores={str(x["fold"]):x["weighted_f1"] for x in found},mean_fold_f1=float(np.mean([x["weighted_f1"] for x in found])),sd_fold_f1=float(np.std([x["weighted_f1"] for x in found],ddof=1)),confirmation_folds123_mean=float(np.mean([x["weighted_f1"] for x in found if x["fold"]!=4])),seconds=sum(x["seconds"] for x in found),peak_allocated_mib=max(x["peak_allocated_mib"] for x in found),peak_reserved_mib=max(x["peak_reserved_mib"] for x in found),trainable_parameters=found[0]["trainable_parameters"],strict_manifest_sha256=sha(STRICT))))
            complete[name]=(p,m);atomic_json(out/"metrics.json",m)
    pd.DataFrame(table).to_csv(W5/"train_folds.csv",index=False)
    result=[]
    for name,(p,m) in complete.items():
        r={k:m[k] for k in ["experiment","weighted_f1","macro_f1","accuracy","nll","brier","ece15","fold_scores","mean_fold_f1","sd_fold_f1","confirmation_folds123_mean","seconds","peak_allocated_mib","peak_reserved_mib","trainable_parameters","targeted_confusions"]}
        if name!="hp4_control" and "hp4_control" in complete:
            base=complete["hp4_control"];r["paired_vs_strict_hp4"]=paired(p,base[0],d.set_index("id"))
            better=sum(m["fold_scores"][str(f)]>base[1]["fold_scores"][str(f)] for f in (1,2,3))
            # Promotion means further research only; competition proposal also needs strict X58 OOF.
            r["confirmed_standalone_gain"]=bool(m["weighted_f1"]>=base[1]["weighted_f1"]+GATES["confirmation_min_pooled_delta"] and m["macro_f1"]>=base[1]["macro_f1"]-GATES["macro_max_drop"] and better>=GATES["confirmation_min_better_folds_123"] and m["confirmation_folds123_mean"]>base[1]["confirmation_folds123_mean"])
            r["confirmation_better_folds123"]=better
            r["paired_ci_excludes_zero"]=r["paired_vs_strict_hp4"]["ci95"][0]>0
        result.append(r)
    atomic_json(W5/"oof_summary.json",result)
    atomic_json(W5/"decisions.json",decisions)
    return result
def wait_initial_control():
    status("training",experiment="hp4_control",fold=4,external_job="4b6c7c89")
    deadline=time.monotonic()+7200
    while not mpath("hp4_control",4).exists():
        if time.monotonic()>deadline:raise TimeoutError("initial strict control did not publish final metrics")
        time.sleep(15)
    return read(mpath("hp4_control",4))
def publish(decisions):
    # Preserve both positive and negative results. No prefix caches or optimizer states sent.
    root=W5;names=["audit.json","strict_development.csv","historical_clean_embargo.csv","course_reference.json","protocol.json","decisions.json","train_folds.csv","oof_summary.json","research_report.md","results.json","reproduce.md","hardware_audit.json","dell_dependency.json"]
    for folder in ("probes","qualification","train","oof"):
        for p in sorted((root/folder).rglob("*")):
            if p.is_file() and (p.suffix in (".csv",".json",".npz",".npy") or p.name in ("final.pt","head.pt")):
                names.append(str(p.relative_to(root)))
    rep=root/"reproduction";rep.mkdir(exist_ok=True)
    for n in ["hp_wave5_audit.py","hp_wave5_probes.py","hp_wave5_train.py","hp_wave5_pipeline.py","hp_wave5_report.py","hp_05_foundation_model_wave5.ipynb","RESEARCH_LOG_HP.md"]:
        p=rep/n;shutil.copyfile(ROOT/"src"/n,p);names.append(str(p.relative_to(root)))
    names=sorted(set(names));assert all((root/n).is_file() for n in names)
    atomic_json(root/"reproduction_inventory.json",{n:sha(root/n) for n in names});names.append("reproduction_inventory.json")
    atomic_json(root/"transfer_files.json",names);return len(names)
def main():
    assert POLICY.exists(),"predeclared protocol missing"
    assert read(POLICY)["gates"]==GATES
    decisions={}
    control=wait_initial_control();decisions["hp4_control"]={"status":"screen_complete","fold4":control["weighted_f1"]}
    summarize(decisions)
    # Conventional depth and hybrid LoRA isolate two ways of reaching the same block-6 boundary.
    candidates=["six_block","hybrid_qv_r8","full_qv_r8"]
    if read(W5/"probes/summary.json")["spatial_gate"]:candidates.append("hp4_cls_radial")
    else:decisions["hp4_cls_radial"]={"status":"frozen_probe_gate_failed"}
    for name in candidates:
        if not qualify(name,decisions):continue
        if fit(name,4,decisions) is None:continue
        decisions[name]={"status":"screen_complete","comparison":compare(name,4,load_strict())}
        summarize(decisions)
    # No candidate may bypass matching strict HP4 confirmation controls.
    for f in (1,2,3):
        if fit("hp4_control",f,decisions) is None:raise RuntimeError(f"matched HP4 control fold{f} failed")
        summarize(decisions)
    promoted=[n for n in candidates if decisions.get(n,{}).get("comparison",{}).get("screen_pass")]
    promoted=sorted(promoted,key=lambda n:decisions[n]["comparison"]["weighted_delta"],reverse=True)[:GATES["max_confirmed_candidates"]]
    decisions["promotion_policy"]={"promoted":promoted,"reason":"predeclared gate and bounded two-candidate confirmation budget"}
    for name in promoted:
        for f in (1,2,3):
            if fit(name,f,decisions) is None:break
            summarize(decisions)
    result=summarize(decisions)
    decisions["eight_or_all_conventional"]={"status":"deferred","reason":"Six-block conventional isolates depth first; no incompatible new multi-GiB cache, all-depth original-weight training not attempted."}
    decisions["alternate_family"]={"status":"deferred","reason":"Existing S/B probes are complete. Official ViT-L general-purpose weights available, 1.217 GB; live Kaggle rules could not be refreshed; prioritize validated environment and adaptation. No new checkpoints downloaded in this run."}
    decisions["corruption_augmentation"]={"status":"deferred","reason":"Dell stageD permutation screen is single-fold/single-seed under historical membership; no strict confirmation and live eligibility not established."}
    decisions["ensemble"]={"status":"blocked","reason":"Historical X58 OOF fits used older family membership; strict X58 OOF needed. No historical predictions used for promotion or blending on strict rows."}
    atomic_json(W5/"decisions.json",decisions)
    status("reporting");proc("hp_wave5_report.py","--final")
    n=publish(decisions);status("primary_complete",transferred_file_count_expected=n,complete_oof=len(result),promoted=promoted);print("WAVE5 PRIMARY COMPLETE",n,flush=True)
if __name__=="__main__":
    try:main()
    except BaseException as e:status("failed",error=repr(e));raise
