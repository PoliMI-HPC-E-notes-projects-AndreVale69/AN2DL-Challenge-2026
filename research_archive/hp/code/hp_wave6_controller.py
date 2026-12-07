"""Serial, resumable Wave6 controller; no competition fitting or inference.
A failed scientific gate stops that arm, not the other isolated hypotheses.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import json,sys,time,subprocess,shutil,fcntl,traceback
from pathlib import Path
import numpy as np,pandas as pd
from hp_wave6_audit import R,D,X,read,checked
from hp_wave5_audit import W5,STRICT,load_strict
from hp_foundation import ROOT,sha
from hp_wave2 import atomic_json
from hp_wave3 import score,PC
from hp_wave6_train import ARMS,CONDS
from hp_wave6_analysis import compare,gate
P=R/"protocol.json";STAT=R/"status.json";REG=R/"registry.json";M=R/"milestones"
GATES=dict(perm_clean_drop=.005,macro_drop=.01,nll_max_increase=.10,ece_max_increase=.025,class0_f1_drop=.10,class0_recall_drop=.10,perm_mean_gain=.02,mixed_gain=.02,architecture_clean_gain=.005,architecture_mix_drop=.01)
def status(stage,**kw):atomic_json(STAT,dict(stage=stage,at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),**kw))
def reg(tag,state,**kw):
    a=read(REG) if REG.exists() else {};a[tag]=dict(state=state,at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),**kw);atomic_json(REG,a)
def source_files():return ["hp_wave6_audit.py","hp_wave6_train.py","hp_wave6_analysis.py","hp_wave6_controller.py"]
def protocol():
    a=dict(protocol_id="HP-wave6-strict-v1",strict_sha256=sha(STRICT),gates=GATES,arms=ARMS,conditions=CONDS,seed=42,epochs=20,effective_batch=32,bootstrap=dict(unit="safety group, stratified by fold",reps=2000,seed=20261127),schedule=["HP6-perm fold4 qualification and fit","matched HP6 robustness and primary screen","if passed, HP6-perm folds1-3 plus paired corruption evaluation","if passed, HP4-perm factorial fold4","HP6 radial fold4 and if passed remaining folds","conditional HP8 direct-stream qualification/pilot if budget","hybrid and combined interventions deferred pending evidence"],budget=dict(max_projected_fold_training_s=5400,max_controller_hours=17,min_disk_gib=6,thermal_stop_c=92,cooldown_between_epochs_above_c=84,max_retry_thermal=1),source_sha256={n:sha(ROOT/"src"/n) for n in source_files()},audit_sha256=sha(R/"audit.json"),benchmark="native Dell/X58 transform source; ImageNet normalization; C4 softmax mean; native sigma units; seed fixed per ID; no test",gating="all practical thresholds must pass; all fixed clean and mixed ensemble deltas >= -0.005; no minority collapse; confirmation requires 3 positive mixed folds for perm or 2/3 new clean folds for architecture; not proof of equivalence",scope="development only, strict folds1-4. No final fit, test inference, leaderboard selection, uploads, commits or pushes. Public HP6 .8250 team-reported context only.",alternative_cache_estimates=dict(all_20_nonidentity_views_bytes=2104*20*257*768*4,one_nonidentity_view_per_source_bytes=2104*257*768*4,resized_uint8_training_bank_bytes_approx=1580*224*224*3,decision="reuse existing identity FP32 prefixes; stream actual nonidentity prefix exactly, no restricted augmentation bank or quantization. HP8 streams identity prefix instead of new 6.6GB cache; stop if projected budget exceeded."))
    if P.exists():assert read(P)==a
    else:atomic_json(P,a)
    return a
def publish(tag,paths):
    M.mkdir(exist_ok=True);p=M/f"{tag}.json"
    if p.exists():return
    names=[]
    for x in paths:
        x=Path(x)
        if x.is_dir():names.extend(str(y.relative_to(R)) for y in sorted(x.rglob("*")) if y.is_file() and y.name not in ("last.pt","qualification.pt"))
        elif x.exists():
            if x.name in ("decisions.json","registry.json"):
                q=R/"milestone_snapshots"/tag/x.name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(x,q);names.append(str(q.relative_to(R)))
            else:names.append(str(x.relative_to(R)))
    names=sorted(set(names));assert names
    atomic_json(p,dict(tag=tag,files={n:sha(R/n) for n in names},strict_sha256=sha(STRICT),scope="strict development only"))
    print("MILESTONE",tag,len(names),flush=True)
def cmd(tag,*args):
    log=R/"logs";log.mkdir(exist_ok=True);p=log/f"{tag}_{time.time_ns()}.log";reg(tag,"running",command=list(args),log=str(p.relative_to(R)));status("running",task=tag,log=str(p.relative_to(R)))
    with p.open("x") as f:
        a=subprocess.run([sys.executable,"-u",str(ROOT/"src/hp_wave6_train.py"),*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if a.returncode:
        tail=p.read_text()[-4000:];reg(tag,"failed",exit_code=a.returncode,log=str(p.relative_to(R)),tail=tail);print("FAILED",tag,tail[-1800:],flush=True);return False,tail
    reg(tag,"complete",log=str(p.relative_to(R)));return True,""
def qualify(n):
    q=R/"qualification"/n/"result.json"
    if not q.exists():
        ok,_=cmd("qualify_"+n,"qualify",n)
        if not ok:return False
    a=read(q);safe=a["qualified"] and a["estimated_fold_training_seconds"]<=5400
    if not safe:reg("qualify_"+n,"stopped_budget_or_memory",qualification=a)
    return safe
def fit(n,f):
    q=R/"train"/n/f"fold{f}";tag=f"fit_{n}_fold{f}"
    if (q/"metrics.json").exists():
        m=read(q/"artifact_manifest.json");assert all(sha(q/k)==v for k,v in m.items());return True
    ok,tail=cmd(tag,"fit",n,"--fold",str(f))
    if not ok and ("thermal safety stop" in tail or "GPU failed to cool" in tail) and (q/"last.pt").exists():
        status("thermal_cooldown",task=tag);time.sleep(180);ok,_=cmd(tag+"_resume","fit",n,"--fold",str(f))
    return ok
def bench(f,names):
    if all((R/"bench"/n/f"fold{f}"/"benchmark.json").exists() for n in names):return True
    tag=f"bench_{'_'.join(names)}_fold{f}";ok,tail=cmd(tag,"bench",*names,"--fold",str(f))
    if not ok and "thermal stop" in tail:
        time.sleep(180);ok,_=cmd(tag+"_resume","bench",*names,"--fold",str(f))
    return ok
def dec(name,phase,r,kind):
    a=read(R/"decisions.json") if (R/"decisions.json").exists() else {};g=gate(r,kind,phase=="confirmation");a.setdefault(name,{})[phase]=g;atomic_json(R/"decisions.json",a);print("GATE",name,phase,g,flush=True);return g["passed"]
def run_arm(n,base,kind,deadline,confirm=True):
    if time.monotonic()+7200>deadline:reg(n,"skipped_budget");return False
    if not qualify(n):reg(n,"qualification_rejected");return False
    if not fit(n,4):reg(n,"failed_screen_fit");return False
    publish(n+"_fold4_fit",[R/"train"/n/"fold4",R/"qualification"/n])
    if not bench(4,[base,n]):reg(n,"failed_screen_bench");return False
    try:a=compare(n,base,[4],n+"_screen");passed=dec(n,"screen",a,kind)
    except Exception as e:reg(n,"screen_analysis_failed",error=repr(e));return False
    publish(n+"_screen",[R/"comparisons"/(n+"_screen"),R/"bench"/base/"fold4",R/"bench"/n/"fold4",R/"decisions.json"])
    if not passed or not confirm:reg(n,"screen_passed" if passed else "screen_rejected",screen=passed);return passed
    # Full coverage is mandatory for a confirmed candidate. No partial OOF claims.
    for f in (1,2,3):
        est=read(R/"qualification"/n/"result.json")["estimated_fold_training_seconds"]+2400
        if time.monotonic()+est+600>deadline:reg(n,"confirmation_incomplete_budget",last_fold=f);return False
        if not fit(n,f) or not bench(f,[base,n]):reg(n,"confirmation_incomplete_failure",last_fold=f);return False
        publish(f"{n}_confirmation_fold{f}",[R/"train"/n/f"fold{f}",R/"bench"/base/f"fold{f}",R/"bench"/n/f"fold{f}"])
    try:a=compare(n,base,[1,2,3,4],n+"_oof");passed=dec(n,"confirmation",a,kind)
    except Exception as e:reg(n,"confirmation_analysis_failed",error=repr(e));return False
    reg(n,"confirmed" if passed else "confirmation_rejected")
    publish(n+"_oof",[R/"comparisons"/(n+"_oof"),R/"decisions.json"]);return passed
def report(final=False):
    a=read(R/"audit.json");dec=read(R/"decisions.json") if (R/"decisions.json").exists() else {};registry=read(REG) if REG.exists() else {};p=read(P)
    qs=[read(q) for q in sorted((R/"qualification").glob("*/result.json"))];fits=[read(q) for q in sorted((R/"train").glob("*/*/metrics.json"))]
    comps=[read(q) for q in sorted((R/"comparisons").glob("*/analysis.json"))];summary=[]
    for c in comps:
        summary.append(dict(experiment=c["experiment"],baseline=c["baseline"],folds=c["folds"],complete_oof=c["complete_oof"],**c["candidate_summary"],clean_delta=c["delta"]["clean"],mixed_delta=c["delta"]["mix"],perm_delta=c["delta"]["perm_mean"],clean_ci95=c["paired"]["identity"]["ci95"],mix_ci95=c["paired"]["mixture_A"]["ci95"],gate=dec.get(c["experiment"],{}).get("confirmation" if c["complete_oof"] else "screen")))
    eligible=[x for x in summary if x["complete_oof"] and x["gate"] and x["gate"]["passed"]];best=max(eligible,key=lambda x:x["clean"],default=None)
    best_clean=max([("six_block",.816130865353136)]+[(x["experiment"],x["clean"]) for x in summary if x["complete_oof"]],key=lambda x:x[1])
    dashboard=dict(state="complete" if final else "interim",best_complete_strict_clean=dict(experiment=best_clean[0],weighted_f1=best_clean[1]),recommended_new_candidate=best["experiment"] if best else None,final_authorization=False,decisions=dec,comparisons=summary,qualification=qs,registry=registry,ensemble_scope="fixed development comparisons in each analysis.json; comprehensive integration owned by Dell; no competition blends",warnings=["Single seed HP; paired intervals conditional on fits and fold selection. No claim of equivalence from an interval including zero.","X58 permutation-only benchmark uses post-preprocessing permutation; native mixture and blur agree.","Team-reported public HP6 .8250 is context only. No new public selection.","Astra handoff not available as a completed verified handoff at initial audit; optional independent review not a dependency."])
    atomic_json(R/("dashboard.json" if final else "interim_dashboard.json"),dashboard)
    if fits:pd.DataFrame(fits).drop(columns=["per_class","confusion","calibration_bins","confusion_normalized"],errors="ignore").to_csv(R/"fit_summary.csv",index=False)
    if summary:pd.DataFrame(summary).to_csv(R/"comparison_summary.csv",index=False)
    def table(rows,fields):
        if not rows:return "No completed measured results in this section."
        return "\n".join(["| "+" | ".join(fields)+" |","|"+"|".join(["---"]*len(fields))+"|"]+["| "+" | ".join(f"{r.get(k):.6f}" if isinstance(r.get(k),float) else str(r.get(k,"—")) for k in fields)+" |" for r in rows])
    report=["# HP Wave 6 — corruption-resistant foundation models",f"Status: {'completed bounded programme; see rejected, skipped and incomplete arms' if final else 'interim measured audit and qualification; candidate fitting not yet concluded'}",
    "## Executive summary",f"Best complete strict clean model observed: {best_clean[0]} {best_clean[1]:.6f}. Recommended new candidate for separate final authorization: {best['experiment'] if best else 'none yet'}.",
    "## Prior evidence and integrity","Wave5 strict HP4 .789585, HP4 CLS+radial .798970, HP6 .816131 (+.026546 CI [.01523,.03807], all four folds). HP6 final 2,979 approved rows, 20 epochs, 42,544,138 parameters; historical final checkpoint hash verified but never deserialized or used for development. Team reports public HP6 .8250, prior V3 ensemble .8282; no use for selection. Astra excludes all locked-relative/cross-fold families and unresolved labels in development. Strict 2,104 rows, 2,097 safety groups; manifest and all prior fit memberships/checkpoints verified.",
    "Dell Wave9 archived results verify 27 training fits; simple perm probability .5 with five uniform nonidentity orders improves all twelve matched seed/fold comparisons. Balanced scheduling and JS not repeated. X58 strict seed43 original .731748 pooled, augmented arms failed their gates and class0 recall/F1 severely deteriorated. Verified external sources, predictions and receipts in external/. Current authenticated Dell rules permit generic pretrained models only and no external data.",
    "## Protocol and augmentation/cache design","Same seed42, same random C4 and effective batch32, same AdamW warmup/cosine, fixed20 and classifier. Training-only deterministic per-ID/epoch Bernoulli .5 then uniform nonidentity order reproduces Dell source exactly. All six uint8 permutations before ImageNet norm. Channel-wise bicubic resize commutes with permutation on representative inputs (bit exact). Identity cache reused by strict ID and original orientation; nonidentity prefixes streamed under no-grad, preserving full random support and avoiding a ~33GB transformed bank. Small raw resized training-only bank, no new multi-GiB disk cache. Assignments.csv records every exposure and cache_manifest.json pins prefix/weight/shape/source. No cached untransformed features substituted for transformed inputs.",
    "## GPU qualification and computational costs",table([dict(experiment=q["experiment"],parameters=q["trainable_parameters"],allocated=q["hardware"]["peak_allocated_mib"],reserved=q["hardware"]["peak_reserved_mib"],temp=q["hardware"].get("temperature_max_c"),img_s=q["images_per_second"],estimated_fold_seconds=q["estimated_fold_training_seconds"],gradient_relative_l2=q["gradient_relative_l2"]) for q in qs],["experiment","parameters","allocated","reserved","temp","img_s","estimated_fold_seconds","gradient_relative_l2"]),
    "Eight actual optimizer steps, frozen digest and exact restoration, same-batch gradient comparison dropout disabled, fold-specific baseline replay. GPU Pascal FP32 retained. Thermal stop 92C at epoch boundary with atomic checkpoint; cooldown before subsequent epochs; no device settings changed. Disk reserve 6GiB. Shared condition inference wall times are not independent per-model timings.",
    "## Controlled fits",table(fits,["experiment","fold","weighted_f1","macro_f1","nll","ece15","seconds","peak_allocated_mib","peak_reserved_mib","temperature_max_c","training_exposures","optimizer_updates","final_loss","inference_seconds"]),
    "## Corruption robustness, morphology and statistical uncertainty",table(summary,["experiment","folds","complete_oof","clean","macro","perm_mean","perm_worst","perm_pooled","mix","strong_blur","nll","ece","class0_f1","class0_recall","targeted_errors","clean_delta","mixed_delta","clean_ci95"]),
    "All per-image condition probabilities, per-class precision/recall/F1, class-normalized confusion, true-class margin/rank/confidence, paired group bootstrap intervals, own-clean consistency and harm/rescue counts are in bench/ and comparisons/. Native Dell and X58 mixture assignments match all 2,104 IDs; X58 perm-only transforms after its own normalization whereas HP uses native raw before ImageNet normalization. Fixed synthetic blur uses native 256px sigma; 0.7/1.5, gain0.6, noise8 use X58 definitions. Rotation consistency recorded by view agreement; C4 orbit averaging is invariant to view order. Permutation mean F1 is different from pooled five-condition F1. Group bootstrap resamples within fold; no seed or model selection uncertainty.",
    "## Architecture interaction and ensemble contributions","HP4-perm only follows a passing HP6 primary screen and confirmation priority. HP6 radial uses original annular CLS+patch aggregation, no simultaneous perm. HP8 qualified only after primary and spatial programme if runtime allows; no speculative full-depth LoRA repeat. Fixed 70/30 HP/Dell-perm three-seed, 50/50 HP/X58 seed43 and 50/25/25 comparisons with identical strict membership; no weight search. Complete OOF ensembles only when four folds available. Dell owns comprehensive integration.",
    "## Gates, negative results and technical failures","~~~json",json.dumps(dec,indent=2),"~~~","~~~json",json.dumps(registry,indent=2),"~~~",
    "## Independent scientific review and limitations","Astra's completed prior data research is verified. Dell Wave10 review work in progress at audit; no completed handoff yet. External reviewer not required; deterministic numerical and provenance checks used. No new unverified labels, no class-specific policies, no final checkpoint evaluation, no leaderboard selection. Minor class support (especially disturbed and class4) limits intervals. Mechanism diagnostics are observational, not causal evidence for colour vs morphology.",
    "## Recommendation and reproduction",f"Confirmed new candidates: {[x['experiment'] for x in eligible]}. Best measured complete clean model: {best_clean}. Any new final fitting requires separate user authorization. Use protocol.json and reproduce.md. For a promoted recipe retain exact source/configuration and planned augmentation schedule; estimate final fitting by measured per-image throughput for 2,979 approved rows, then separate C4 inference. No final data accessed in Wave6. All files preserved and milestone receipts verified by Dell."]
    (R/("REPORT.md" if final else "INTERIM.md")).write_text("\n\n".join(report)+"\n")
    if best:
        name=best["experiment"];m=[v for v in fits if v["experiment"]==name];secs=sum(v["seconds"] for v in m);ex=sum(v["training_exposures"] for v in m);atomic_json(R/"recommended_recipe.json",dict(experiment=name,spec=ARMS[name],seed=42,epochs=20,effective_batch=32,strict_confirmation=best,estimated_final_training_seconds=secs/ex*2979*20,final_fitting_authorized=False,required_new_authorization=True))
    log=ROOT/"src/RESEARCH_LOG_HP.md";marker="## Wave 6 — "+("bounded final research" if final else "audit and qualification")
    if marker not in log.read_text():
        with log.open("a") as f:f.write("\n\n"+marker+"\n\n"+(R/("REPORT.md" if final else "INTERIM.md")).read_text()+"\nAI assistance: GPT-6.2 via MCP; Dell Wave9 and X58 Wave5 sources and Astra prior audit retained.\n")
def main():
    M.mkdir(exist_ok=True);protocol()
    with (R/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=time.monotonic()+17*3600
        try:
            # Original qualification completed separately; wait for result and GPU release
            if not (R/"qualification/hp6_perm/result.json").exists():
                status("waiting_primary_qualification")
                end=time.monotonic()+300
                while not (R/"qualification/hp6_perm/result.json").exists() and time.monotonic()<end:time.sleep(5)
            if (R/"qualification/hp6_perm/result.json").exists():time.sleep(5)
            repro=R/"reproduction";repro.mkdir(exist_ok=True)
            for n in source_files():shutil.copyfile(ROOT/"src"/n,repro/n)
            shutil.copyfile(STRICT,repro/"strict_development.csv")
            (R/"reproduce.md").write_text("Run from HP repo with pinned environment: uv run --locked --no-sync python -u src/hp_wave6_audit.py (fresh isolated run); uv run --locked --no-sync python -u src/hp_wave6_train.py qualify hp6_perm --fold 4; uv run --locked --no-sync python -u src/hp_wave6_controller.py. Controller resumes from exact epoch checkpoints and completed condition outputs, refuses mismatched config. For fresh reproduction use a separate output root; no competition fitting or inference. Benchmark: uv run --locked --no-sync python -u src/hp_wave6_train.py bench --fold 4 six_block hp6_perm. Source snapshots and strict manifest under reproduction/.\n")
            report();publish("00_protocol_qualification",[R/"audit.json",P,R/"reproduction",R/"reproduce.md",R/"qualification/hp6_perm",R/"INTERIM.md",R/"interim_dashboard.json",R/"external/transfer_receipt.json"])
            primary=run_arm("hp6_perm","six_block","perm",deadline)
            # Factorial screen only after primary success. No rescue search after a negative result.
            if primary:
                run_arm("hp4_perm","hp4_control","perm",deadline,confirm=False)
                if (R/"comparisons/hp4_perm_screen/analysis.json").exists():
                    a=read(R/"comparisons/hp4_perm_screen/analysis.json");b=read(R/"comparisons/hp6_perm_screen/analysis.json")
                    atomic_json(R/"factorial.json",dict(fold=4,hp4_perm_delta=a["delta"],hp6_perm_delta=b["delta"],interaction={k:b["delta"][k]-a["delta"][k] for k in a["delta"]},scope="exploratory fixed fold/seed interaction; not complete HP4 permutation OOF"))
            else:reg("hp4_perm","skipped_primary_not_confirmed")
            run_arm("hp6_radial","six_block","architecture",deadline)
            # HP8 direct prefix avoids another huge cache; gate runtime/memory then only screen.
            if time.monotonic()+9000<deadline:run_arm("hp8","six_block","architecture",deadline,confirm=False)
            else:reg("hp8","deferred_budget")
            reg("hybrid_hp6_lora","deferred",reason="prioritize primary and spatial confirmation; full-depth Q/V cost failed Wave5 budget; no additional speculative search")
            reg("combined_radial_perm","deferred",reason="separate interventions first; require independent evidence and separate compute budget")
            report(final=True);publish("99_final_report",[R/"REPORT.md",R/"dashboard.json",R/"fit_summary.csv",R/"comparison_summary.csv",R/"decisions.json",R/"registry.json",R/"factorial.json",R/"recommended_recipe.json",R/"reproduce.md"])
            status("complete",report=str(R/"REPORT.md"),milestones=len(list(M.glob("*.json"))));print("WAVE6 COMPLETE",flush=True)
        except BaseException as e:status("failed",error=repr(e));traceback.print_exc();raise
if __name__=="__main__":main()
