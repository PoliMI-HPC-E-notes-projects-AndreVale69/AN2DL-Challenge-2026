"""Sequential post-Wave11 launcher. Waits on tracked process, never starts before verified completion."""
import os,sys,time,json,hashlib,subprocess
from pathlib import Path
ROOT=Path(os.environ['WAVE10_ROOT']).resolve()
RUN=ROOT/'outputs/runs/dell/wave11_foundation_optimization_20261128'
OUT=RUN/'detail_context'
SOURCE=ROOT/'src/wave11_detail/detail.py'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(stage,**kw):
    p=OUT/'queue_status.json';tmp=p.with_suffix('.tmp');d=dict(state=stage,time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),deadline=None,**kw)
    tmp.write_text(json.dumps(d,indent=2)+'\n');os.replace(tmp,p);print(d,flush=True)
def read(p):return json.loads(p.read_text())
def token(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
    except (OSError,IndexError):return None
def live(pid,start):
    if start is None:return False
    try:
        f=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return f[0]!='Z' and f[19]==start
    except (OSError,IndexError):return False
def main():
    receipt=read(OUT/'release.json')
    for p,h in receipt['sha256'].items():
        if sha(ROOT/p)!=h:raise ValueError(f'extension release hash mismatch {p}')
    if sha(OUT/'PROTOCOL.md')!=receipt['protocol_sha256']:raise ValueError('protocol changed')
    pid=int(sys.argv[1]);start=token(pid)
    put('waiting_for_wave11',predecessor_pid=pid,predecessor_start=start)
    while live(pid,start):time.sleep(20)
    predecessor=read(RUN/'supervisor.json')
    state=read(RUN/'status.json')
    if predecessor.get('stage')!='controller_exited' or predecessor.get('marker')!='READY' or predecessor.get('exit_code')!=0 or state.get('state')!='queue_processed':
        put('blocked_predecessor',predecessor=predecessor,controller_state=state.get('state'));return 1
    if not (RUN/'bootstrap_F/pooled.json').exists():
        put('blocked_missing_F',reason='No verified complete bootstrap bank for required F reproduction');return 1
    put('starting_detail_context',predecessor=predecessor,controller_state=state['state'])
    ret=subprocess.run([sys.executable,'-B','-u',str(SOURCE)],cwd=ROOT).returncode
    put('finished' if ret==0 else 'detail_failed',exit_code=ret)
    return ret
if __name__=='__main__':raise SystemExit(main())
