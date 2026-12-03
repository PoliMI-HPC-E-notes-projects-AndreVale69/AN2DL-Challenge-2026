"""Persistent process supervision for the original Wave10 controller; no wall limit."""
from pathlib import Path
import json,sys,os,subprocess,time,datetime,fcntl,signal
O=Path(__file__).resolve().parents[1];R=O/'recovery/20261129'
LOCK=(R/'supervisor.lock').open('a');fcntl.flock(LOCK,fcntl.LOCK_EX|fcntl.LOCK_NB)
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def get(p):
 try:return json.loads(p.read_text())
 except (FileNotFoundError,json.JSONDecodeError):return {}
def put(p,x):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2));q.replace(p)
def progress(s):
 a=s.get('active');h=None
 if isinstance(a,dict) and a.get('run'):
  p=O/'runs'/a['run']/'history.json';x=get(p);h=len(x) if isinstance(x,list) else None
 return {'phase':s.get('phase'),'active':a,'completed':len(s.get('completed_runs',[])),'epoch':h}
statefile=R/'supervisor_state.json';heartbeat=R/'heartbeat.json'
previous=get(statefile);s=get(O/'status.json')
if s.get('phase')=='finished' and previous.get('state')=='complete':sys.exit(0)
start=progress(s)
def durable_progress():
    total=0
    for h in list((O/'runs').glob('*/history.json'))+list((O/'family_views/runs').glob('*/history.json')):
        q=get(h);total+=len(q) if isinstance(q,list) else 0
    return {'epochs':total,'geometry':len(list((O/'metrics/geometry').glob('*/geometry.json'))),'completed_benchmarks':len(list((O/'metrics').glob('*/benchmark.json')))+len(list((O/'family_views/runs').glob('*/benchmark.json')))}
start_durable=durable_progress()
# Bounded repeated no-progress failures, durable across restarts.
tries=int(previous.get('consecutive_no_progress_failures',0))
if tries>=3:
 put(statefile,{**previous,'state':'operator_required','updated_utc':utc()});sys.exit(0)
state=dict(state='running',start_utc=utc(),start_progress=start,consecutive_no_progress_failures=tries,pid=os.getpid())
put(statefile,state)
env=os.environ.copy();env.pop('W8_TRAIN_STOP_EPOCH',None)
child=subprocess.Popen([sys.executable,'-u',str(O/'src/w10_controller.py')],env=env)
while child.poll() is None:
 s=get(O/'status.json');put(heartbeat,dict(utc=utc(),controller_pid=child.pid,progress=progress(s),family=get(O/'family_views/status.json').get('phase'),no_deadline=True))
 time.sleep(15)
code=child.returncode;s=get(O/'status.json');end=progress(s)
if code==0 and s.get('phase')=='finished':
 state.update(state='complete',consecutive_no_progress_failures=0)
else:
 state.update(state='interrupted_or_failed',consecutive_no_progress_failures=0 if durable_progress()!=start_durable else tries+1)
state.update(exit_code=code,end_progress=end,updated_utc=utc());put(statefile,state)
sys.exit(0 if state['state']=='complete' else 1)
