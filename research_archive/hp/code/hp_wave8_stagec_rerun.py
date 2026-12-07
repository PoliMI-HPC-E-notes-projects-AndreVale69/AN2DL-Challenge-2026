"""Wave 8 Stage C rerun after an implementation bug (no protocol change).

The first Stage C attempt crashed before producing any prediction: in hp_wave8_heads.recurrent
the corruption-condition loop variable `c` shadowed the frozen REC config, so the second seed's
optimizer construction failed. The controller then recorded stageC_conditional from missing
files (invalid). This runner waits for the main Wave 8 controller to exit, takes its lock,
re-executes exactly the frozen Stage C schedule with the fixed code, and replaces the invalid
decision with the measured one. Hyperparameters, seeds, folds and gates are unchanged.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import time,fcntl,traceback
import hp_wave8_controller as C
from hp_wave8_features import R8,read
def main():
    lockp=R8/"controller.lock"
    with lockp.open("a") as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:time.sleep(60)
        try:
            C.reg("stageC_rerun","started",reason="first attempt crashed (variable shadowing bug, no predictions produced); decision stageC_conditional from that attempt is invalid")
            while True:
                g=C.gpu_state()
                if g["util"]<10 and g["mem"]<700 and g["temp"]<=65:break
                time.sleep(30)
            cb=read(R8/"decisions.json")["stageC_backbone"]["choice"]
            for v in ("R0","R1","R2","R3","I3"):C.cmd(f"rec_{cb}_{v}_rerun","hp_wave8_heads.py","recurrent",cb,v,"--folds","4,1,2,3")
            P=lambda v:f"recurrent/{cb}_{v}"
            done=lambda v:all((R8/P(v)/f"fold{f}"/"metrics.json").exists() for f in (1,2,3,4))
            for a,b,t in (("R0","R1","R1_vs_R0"),("R1","R2","R2_vs_R1"),("R1","R3","R3_vs_R1"),("I3","R3","R3_vs_I3"),("R1","I3","I3_vs_R1")):
                if done(a) and done(b):C.cmd(f"contrast_{t}","hp_wave8_analysis.py","contrast",P(a),P(b),"1,2,3,4",t)
            for v in ("R0","R1","R2","R3","I3"):
                if done(v):C.cmd(f"cand_rec_{v}","hp_wave8_analysis.py","candidate",f"rec_{cb}_{v}",P(v),"1,2,3,4")
            c31=C.m("analysis/contrast_R3_vs_R1.json");cond=bool(c31 and c31["pooled"]["b"]>=c31["pooled"]["a"])
            C.decision("stageC_conditional",dict(R3_ge_R1=cond,note="measured in the rerun; the first-attempt value was computed from missing files and is invalid"))
            if cond:
                C.cmd(f"rec_{cb}_R3mix","hp_wave8_heads.py","recurrent",cb,"R3mix","--folds","4,1,2,3")
                if done("R3mix"):C.cmd("contrast_R3mix_vs_R3","hp_wave8_analysis.py","contrast",P("R3"),P("R3mix"),"1,2,3,4","R3mix_vs_R3");C.cmd("cand_rec_R3mix","hp_wave8_analysis.py","candidate",f"rec_{cb}_R3mix",P("R3mix"),"1,2,3,4")
                for v in ("R1","R3"):C.cmd(f"rec_{cb}_{v}_frac50","hp_wave8_heads.py","recurrent",cb,v,"--folds","4,1,2,3","--fraction","0.5")
                if done("R1_frac50") and done("R3_frac50"):C.cmd("did","hp_wave8_analysis.py","did",P("R1"),P("R3"),P("R1")+"_frac50",P("R3")+"_frac50")
            C.reg("stageC_rerun","complete");C.status("complete",note="main programme complete; Stage C rerun complete");C.milestone("C2_recurrence_rerun");C.milestone("99_final_v2")
        except BaseException as e:
            C.status("failed",error=repr(e),phase="stageC_rerun");traceback.print_exc();raise
if __name__=="__main__":main()
