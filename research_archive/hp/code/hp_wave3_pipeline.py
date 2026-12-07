"""Serial GPU workstream with explicit status and fixed-schedule selection policy."""
import json,sys,time,subprocess
from pathlib import Path
from hp_wave3 import W3,ROOT
from hp_wave2 import atomic_json
def status(stage,**kw):
    atomic_json(W3/"pipeline_status.json",dict(stage=stage,updated_at=time.strftime("%Y-%m-%d %H:%M:%S %z"),**kw))
def call(script,*args):
    cmd=[sys.executable,"-u",str(ROOT/"src"/script),*map(str,args)];print("START",cmd,flush=True);subprocess.run(cmd,cwd=ROOT,check=True);print("DONE",cmd,flush=True)
def run(eid,seed,fold,blocks=1,pool="cls"):
    status("training",experiment=eid,seed=seed,fold=fold,blocks=blocks,pooling=pool)
    call("hp_wave3_train.py","train","--id",eid,"--seed",seed,"--fold",fold,"--blocks",blocks,"--pool",pool,"--batch",32,"--epochs",20)
    call("hp_wave3_train.py","summary")
    return json.loads((W3/"train"/f"{eid}_b{blocks}_{pool}_fold{fold}_seed{seed}"/"metrics.json").read_text())
def main():
    status("awaiting_inference",dependency="HP MCP job be577179")
    start=time.monotonic()
    while not (W3/"inference_summary.csv").exists():
        if time.monotonic()-start>7200:raise TimeoutError("Inference stage not complete; stop safely")
        time.sleep(5)
    # Readiness: compare raw direct C4/D4 replay, using original epoch-20 checkpoint.
    status("development_replay")
    cp=ROOT/"outputs/runs/hp/wave2/finetune/HP-W2-014_base_cls_fold4_seed42/last.pt"
    for n in (1,4,8):
        out=W3/"readiness"/f"direct_{n}views"
        if not out.exists():call("hp_wave3_submit.py","--checkpoint",cp,"--views",n,"--limit",32,"--output",out)
    # Begin seed confirmation, then screen adaptation capacity before finishing all CV.
    run("HP-W3-010",43,4)
    status("prepare_two_block_prefix",blocks=2)
    call("hp_wave3_train.py","prepare","--blocks",2,"--batch",16)
    s=run("HP-W3-011",42,4,2)
    ref=json.loads((W3/"inference/fold4/HP-W3-002/metrics.json").read_text())
    promote=s["weighted_f1"]>ref["weighted_f1"]+.005
    decision=dict(two_block_fold4=s["weighted_f1"],reference=ref["weighted_f1"],promote_two_block=promote,threshold=.005,reason="Compute allocation threshold; no claim of statistical superiority based on a screened fold.")
    atomic_json(W3/"capacity_selection.json",decision)
    for seed in (43,44):
        for fold in (4,1,2,3):run("HP-W3-010",seed,fold)
    if promote:
        for f in (1,2,3):run("HP-W3-011",42,f,2)
    # One combined head screen, using the original exact matched cache and schedule.
    combined=run("HP-W3-020",42,4,1,"cls_radial")
    decision["combined_fold4"]=combined["weighted_f1"]
    decision["promote_combined"]=combined["weighted_f1"]>ref["weighted_f1"]+.005
    atomic_json(W3/"capacity_selection.json",decision)
    if decision["promote_combined"]:
        for f in (1,2,3):run("HP-W3-020",42,f,1,"cls_radial")
    status("primary_complete",selection=decision)
    call("hp_wave3_train.py","summary")
    print("PRIMARY COMPLETE",decision,flush=True)
if __name__=="__main__":
    try:main()
    except BaseException as e:status("failed",error=repr(e));raise
