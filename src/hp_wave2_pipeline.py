"""Explicit staged training job. GPU experiments run serially; no fold 0 access.
The main rotation job is started independently before this pipeline. Waiting is
bounded and recorded; after screening, promote only the best adapted pooling.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="4"
import json, subprocess, time, sys
from pathlib import Path
from hp_wave2 import W2, ROOT, atomic_json
from hp_foundation import sha

def call(script,*args):
    cmd=[sys.executable,"-u",str(ROOT/"src"/script),*map(str,args)]
    print("PIPELINE START",cmd,flush=True)
    subprocess.run(cmd,cwd=ROOT,check=True)
    print("PIPELINE DONE",cmd,flush=True)
def status(stage,**fields):
    atomic_json(W2/"pipeline_status.json",dict(stage=stage,updated_at=time.strftime("%Y-%m-%d %H:%M:%S %z"),**fields))
def run(eid,kind,pool,fold=4,tune=False,seed=42):
    status("training",experiment=eid,backbone=kind,pooling=pool,fold=fold,seed=seed,trainable_blocks=int(tune))
    args=["train","--id",eid,"--kind",kind,"--pool",pool,"--fold",fold,"--seed",seed,"--epochs",20,"--batch",32]
    if tune: args+=["--tune"]
    call("hp_wave2_train.py",*args)
    return json.loads((W2/"finetune"/f"{eid}_{kind}_{pool}_fold{fold}_seed{seed}"/"metrics.json").read_text())
def verify_prefix(kind):
    c=W2/f"prefix_{kind}_224_c4"; m=json.loads((c/"metadata.json").read_text()); assert sha(c/"prefix.npy")==m["prefix_sha256"]
def main():
    status("waiting_for_rotation_cache",dependency="HP MCP job 30e0b87d")
    start=time.monotonic()
    while not (W2/"rotation"/"HP-W2-004b_fold3"/"metrics.json").exists():
        if time.monotonic()-start>3600: raise TimeoutError("rotation job did not finish within bounded wait")
        time.sleep(5)
    verify_prefix("base")
    call("hp_wave2_summary.py")
    # Same head, rotation augmentation, schedule, checkpoint criterion. CPU frozen
    # heads avoid wasted GPU time. GPU training is serial to avoid contention.
    controls={pool:run(eid,"base",pool) for pool,eid in [("cls","HP-W2-013c"),("radial","HP-W2-013")]}
    tuned={pool:run(eid,"base",pool,tune=True) for pool,eid in [("cls","HP-W2-014"),("radial","HP-W2-015")]}
    call("hp_wave2_summary.py")
    winner=max(tuned,key=lambda p:tuned[p]["weighted_f1"])
    delta=tuned[winner]["weighted_f1"]-controls[winner]["weighted_f1"]
    base_score=json.loads((W2/"rotation"/"HP-W2-001_fold4"/"metrics.json").read_text())["weighted_f1"]
    decision=dict(winner=winner,fold4_tuned=tuned[winner]["weighted_f1"],matched_head_only=controls[winner]["weighted_f1"],delta=delta,single_view_radial_reference=base_score,reason="Promote best adapted head to CV if >0.005 above matched head-only or >0.015 above single-view frozen reference; otherwise prioritize lower-cost ViT-S adaptation before deciding additional B runs.")
    atomic_json(W2/"selection.json",decision); print("SELECTION",decision,flush=True)
    promote=delta>.005 or tuned[winner]["weighted_f1"]>base_score+.015
    if promote:
        eid="HP-W2-014" if winner=="cls" else "HP-W2-015"
        ctrl="HP-W2-013c" if winner=="cls" else "HP-W2-013"
        for fold in (1,2,3):
            run(ctrl,"base",winner,fold)
            run(eid,"base",winner,fold,tune=True)
            call("hp_wave2_summary.py")
    # Matched lower-capacity adaptation on the development-selected B head.
    status("small_prefix_extraction",pooling=winner)
    call("hp_wave2.py","prepare","--kind","small","--batch",16)
    verify_prefix("small")
    ctrl="HP-W2-010c" if winner=="cls" else "HP-W2-010"
    eid="HP-W2-011" if winner=="cls" else "HP-W2-012"
    s0=run(ctrl,"small",winner); s1=run(eid,"small",winner,tune=True)
    call("hp_wave2_summary.py")
    decision["small_fold4_head_only"]=s0["weighted_f1"]; decision["small_fold4_tuned"]=s1["weighted_f1"]
    atomic_json(W2/"selection.json",decision)
    if s1["weighted_f1"]>s0["weighted_f1"]+.005 and s1["weighted_f1"]>=tuned[winner]["weighted_f1"]-.03:
        for fold in (1,2,3):
            run(ctrl,"small",winner,fold)
            run(eid,"small",winner,fold,tune=True)
            call("hp_wave2_summary.py")
    status("primary_experiments_complete",selection=decision)
    print("PRIMARY PIPELINE COMPLETE",decision,flush=True)
if __name__=="__main__":
    try: main()
    except BaseException as e:
        status("failed",error=repr(e)); raise
