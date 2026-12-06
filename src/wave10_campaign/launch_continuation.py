"""Tracked supervisor for the A3-to-controller handoff. One XPU job at a time."""
import datetime, fcntl, json, os, py_compile, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
O=(ROOT/'outputs/runs/dell/wave10_autonomous_campaign_20261128').resolve()
DEADLINE=datetime.datetime.fromisoformat((O/'started_at.txt').read_text().strip()).timestamp()+16*3600
def state(stage,**kw):
    p=O/'bootstrap_status.json';q=p.with_suffix('.tmp')
    q.write_text(json.dumps(dict(stage=stage,time=datetime.datetime.now().astimezone().isoformat(),deadline=DEADLINE,**kw),indent=2)+'\n');os.replace(q,p)
    print(stage,kw,flush=True)
def main():
    # Do not acquire the accelerator while another managed campaign process is running.
    with (O/'accelerator.lock').open('a') as f:
        state('waiting_for_A3_lock')
        while True:
            if time.time()>=DEADLINE:state('budget_exhausted');return 0
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:time.sleep(15)
        fcntl.flock(f,fcntl.LOCK_UN)
    # The implementation agent runs CPU-only. Allow a bounded handoff window.
    state('waiting_for_controller_qualification')
    end=min(time.time()+600,DEADLINE-300)
    ready=HERE/'READY';controller=HERE/'controller.py'
    while time.time()<end and not (ready.is_file() and controller.is_file()):time.sleep(10)
    if ready.is_file() and controller.is_file():
        try:
            py_compile.compile(str(controller),doraise=True)
            state('launching_codex_controller',controller=str(controller))
            r=subprocess.run([sys.executable,'-u',str(controller)],cwd=ROOT,timeout=max(1,DEADLINE-time.time()))
            if r.returncode==0:state('controller_exited',exit_code=0);return 0
            state('controller_failed',exit_code=r.returncode)
        except Exception as e:state('controller_failed',error=repr(e))
    else:state('codex_controller_not_ready')
    # Fail-safe runs independently verified, frozen A3/A4/A5 queue, then any
    # further manually implemented eligible modules. No duplicate XPU launches.
    if time.time()<DEADLINE-300:
        state('launching_manual_fallback')
        r=subprocess.run([sys.executable,'-u',str(HERE/'manual_fallback.py')],cwd=ROOT,timeout=max(1,DEADLINE-time.time()))
        state('manual_fallback_exited',exit_code=r.returncode)
        return r.returncode
    state('budget_exhausted');return 0
if __name__=='__main__':raise SystemExit(main())
