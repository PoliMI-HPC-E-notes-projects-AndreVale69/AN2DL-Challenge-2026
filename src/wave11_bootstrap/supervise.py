"""Live supervisor: resume bootstrap and start verified controller after agent exits.
No scientific time limit. No test access; no GPU worker overlap. """
import os, sys, json, time, hashlib, fcntl, subprocess
from pathlib import Path
ROOT=Path(os.environ['WAVE10_ROOT']).resolve()
BASE=ROOT/'outputs/runs/dell'
OUT=BASE/'wave11_foundation_optimization_20261128'
SRC=ROOT/'src/wave11_foundation'
BOOT=OUT/'bootstrap_F'
LOCK=BASE/'wave10_autonomous_campaign_20261128/accelerator.lock'
STATUS=OUT/'supervisor.json'
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def write(stage,**v):
    payload=dict(stage=stage,time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**v)
    tmp=STATUS.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2)+'\n');os.replace(tmp,STATUS)
    print(payload,flush=True)
def live(pid,start):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return fields[0]!='Z' and fields[19]==start
    except (OSError,IndexError):return False
def token(pid):return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
def verify_ready(path):
    d=json.loads(path.read_text())
    files=d.get('files',d.get('sha256'))
    assert d.get('status','ready')=='ready' and isinstance(files,dict) and files,'invalid release marker'
    for name,digest in files.items():
        p=(SRC/name).resolve()
        assert p.is_relative_to(SRC.resolve()) and p.is_file() and sha(p)==digest, f'release mismatch {name}'
    argv=d.get('argv',['stage2.py'] if path.name=='PHASE2_READY' else ['controller.py'])
    assert isinstance(argv,list) and argv and isinstance(argv[0],str)
    entry=(SRC/argv[0]).resolve()
    assert entry.is_relative_to(SRC.resolve()) and entry.is_file()
    assert argv[0] in files,'unhashed entry'
    return [sys.executable,'-B','-u',str(entry),*argv[1:]]
def run():
    agent=int(sys.argv[1]);start=token(agent)
    bootstrap_pid=int(sys.argv[2]);boot_start=token(bootstrap_pid)
    write('waiting_for_bootstrap_F',bootstrap_pid=bootstrap_pid,agent_pid=agent)
    while live(bootstrap_pid,boot_start):time.sleep(15)
    # Bootstrap owns lock while running; retry once if interrupted with same source/valid caches.
    if not (BOOT/'pooled.json').exists():
        write('resuming_bootstrap_F')
        p=subprocess.run([sys.executable,'-B','-u',str(ROOT/'src/wave11_bootstrap/robust_dev.py')],cwd=ROOT)
        if p.returncode:
            write('bootstrap_failed',exit_code=p.returncode,reason='F bootstrap blocked; continue verified architecture queue if available')
    if (BOOT/'pooled.json').exists():write('bootstrap_complete',pooled_sha256=sha(BOOT/'pooled.json'))
    write('waiting_for_implementation',agent_pid=agent)
    while live(agent,start):time.sleep(15)
    for marker in ('READY','PHASE2_READY'):
        if not (SRC/marker).exists():continue
        try:cmd=verify_ready(SRC/marker)
        except Exception as exc:
            write('invalid_release',marker=marker,reason=str(exc));continue
        write('launching_controller',marker=marker,argv=cmd)
        ret=subprocess.run(cmd,cwd=ROOT).returncode
        write('controller_exited',marker=marker,exit_code=ret)
        if ret==0:return 0
        # Never start a second controller after a full controller failure, without diagnosis.
        if marker=='READY':return ret
    write('implementation_blocked',reason='No verified executable release from coding agent; no unvalidated training started.')
    return 1
def recover():
    pid=int(sys.argv[2]);start=token(pid)
    print('Compatibility watcher: original supervisor PID',pid,flush=True)
    while live(pid,start):time.sleep(15)
    old=json.loads(STATUS.read_text())
    if old.get('stage')=='controller_exited':
        print('Original controller already executed; no duplicate launch.',old,flush=True)
        return int(old['exit_code'])
    for marker in ('READY','PHASE2_READY'):
        if not (SRC/marker).exists():continue
        try:cmd=verify_ready(SRC/marker)
        except Exception as exc:
            write('invalid_release',marker=marker,reason=str(exc));continue
        write('launching_controller',marker=marker,argv=cmd,recovered=True)
        ret=subprocess.run(cmd,cwd=ROOT).returncode
        write('controller_exited',marker=marker,exit_code=ret,recovered=True)
        return ret
    write('implementation_blocked',reason='No hash-verified release; implementation needs intervention.')
    return 1
if __name__=='__main__':raise SystemExit(recover() if sys.argv[1]=='--recover-original' else run())
