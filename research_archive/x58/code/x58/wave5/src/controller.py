"""Persistent deadline-aware serial GPU controller. All decisions local, no external dependencies."""
from common import *
import fcntl,signal,traceback,shutil
from robust_fit import validate_run
from bench import validate_benchmark
from gates import decision,confirm
from ensemble import hp_input
REG=O/'experiment_registry.json';STATUS=O/'status.json';LOG=O/'decision_log.jsonl'
START=time.time()
reg=j(REG) if REG.exists() else {}
def log(event,**kw):
 r=dict(utc=now(),event=event,**kw)
 with LOG.open('a') as f:f.write(json.dumps(r)+'\n')
 print('CONTROLLER',json.dumps(r),flush=True)
def state(phase,**kw):
 dump(STATUS,dict(utc=now(),phase=phase,deadline=P['deadline_utc'],training_stop=P['training_stop_utc'],elapsed_s=time.time()-START,resources=resource(),**kw))
def record(key,**kw):
 reg[key]={**reg.get(key,{}),**kw,'updated':now()};dump(REG,reg)
def enough(seconds):return time.time()+seconds<STOP
def run(key,script,args,estimate=0,retries=0,validate=None,final=False):
 if reg.get(key,{}).get('status')=='complete':
  if validate:validate()
  return True
 if not final and not enough(estimate):record(key,status='skipped',reason='deadline reserve');log('skip',key=key,reason='deadline reserve');return False
 argv=[sys.executable,'-u',str(O/'src'/script),*map(str,args)]
 old=reg.get(key,{});attempts=int(old.get('attempts',0))
 while attempts<=retries:
  attempts+=1;record(key,status='running',attempts=attempts,command=argv,started=now());state(key,active=key);log('start',key=key,attempt=attempts,command=argv)
  f=O/'logs'/f'{key}_attempt{attempts}.log';t=time.time()
  with f.open('a') as stream:
   child=subprocess.Popen(argv,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
   try:code=child.wait(timeout=max(1,(DEADLINE-30 if final else STOP)-time.time()))
   except subprocess.TimeoutExpired:
    child.terminate()
    try:code=child.wait(timeout=20)
    except subprocess.TimeoutExpired:child.kill();code=child.wait()
    log('deadline_terminate_owned_child',key=key,exit_code=code)
  if code==0:
   try:
    if validate:validate()
    record(key,status='complete',exit_code=code,wall_s=time.time()-t,completed=now());log('complete',key=key,exit_code=code);return True
   except Exception as e:log('validation_failure',key=key,reason=repr(e));code=90
  record(key,status='failed',exit_code=code,wall_s=time.time()-t,log=str(f));log('failure',key=key,exit_code=code,log=str(f))
  if attempts>retries or not enough(60):return False
 return False
def fit(p,f,s):
 if p=='baseline' and s==43:
  d,m=verify_baseline(f);record(f'baseline_seed43_fold{f}',status='complete',reused=True,checkpoint_sha256=m['checkpoint_sha256'],source=str(d),exit_code=0);return True
 return run(f'{p}_seed{s}_fold{f}','robust_fit.py',[p,f,s],estimate=2200 if p in ('permblur','mild') else 1950,retries=1,validate=lambda:validate_run(O/'runs'/f'{p}_seed{s}_fold{f}',p,f,s))
def bench(f,s,ps):
 return run(f'bench_seed{s}_fold{f}_'+'_'.join(ps),'bench.py',['bench',f,s,*ps],estimate=300,retries=1,validate=lambda:[validate_benchmark(p,f,s) for p in ps])
def analysis(tag,folds,s,ps):
 if not run('analysis_'+tag,'bench.py',['analyze',tag,','.join(map(str,folds)),s,*ps],estimate=120,validate=lambda:j(O/'metrics'/tag/'analysis.json')):return None
 # This may be rerun when additional compatible HP inputs arrive; no blocking or test use.
 try:
  subprocess.run([sys.executable,'-u',str(O/'src/ensemble.py'),tag,','.join(map(str,folds)),str(s),*ps],cwd=ROOT,timeout=min(150,max(1,STOP-time.time())),check=True)
 except Exception as e:log('optional_ensemble_failed',tag=tag,reason=repr(e))
 r=j(O/'metrics'/tag/'analysis.json');e=O/'metrics'/tag/'heterogeneous.json';return r,j(e) if e.exists() else {}
def milestone(stage):
 return run('report_'+stage,'report.py',[stage],estimate=0,retries=0,validate=lambda:assert_bundle(stage),final=True)
def assert_bundle(stage):
 d=O/'transfer'/stage;assert sha(d/'bundle.tar.gz')==(d/'bundle.sha256').read_text().split()[0]
def review(stage):
 # Optional bounded, read-only review; never edits or blocks experiment success.
 d=O/'reviews'/stage;d.mkdir(exist_ok=True)
 if (d/'exit.json').exists():return
 prompt=f"""Read-only scientific/code review of X58 Wave5 stage {stage}. Read only {O}/src, {O}/configs/protocol.json, {O}/qualification/*.json, {O}/metrics/*/analysis.json and completed metadata/config/history. Do not open dataset images, competition data, credentials, unrelated files or invoke agents. Do not edit files, launch experiments or upload. Check native-space augmentation, matched controls, strict group isolation, RNG/resume, metric/bootstrap correctness, frozen promotion, deadline and evidence limitations. Return concise issues and recommended checks. Explicitly state when no result exists."""
 (d/'prompt.txt').write_text(prompt);cmd=['/home/andre/.local/bin/codex','exec','--sandbox','read-only','-c','approval_policy="never"','-m','gpt-6.2-sol','--ephemeral','-']
 dump(d/'invocation.json',dict(argv=cmd,requested_model='gpt-6.2-sol',read_only=True,timeout_s=150))
 try:
  with (d/'response.txt').open('w') as f:cp=subprocess.run(cmd,input=prompt,text=True,stdout=f,stderr=subprocess.STDOUT,cwd=O,timeout=150);code=cp.returncode
 except Exception as e:code=124;(d/'error.txt').write_text(repr(e))
 dump(d/'exit.json',dict(exit_code=code,utc=now(),accepted='No automatic edits. Deterministic checks remain authoritative; human review of recommendations deferred unless a verified blocker is found.',status='completed' if code==0 else 'unavailable'));log('review',stage=stage,exit_code=code)
def wait_wave4():
 state('waiting_wave4');log('wait_wave4')
 while time.time()<STOP-2400:
  a=subprocess.check_output(['systemctl','--user','show','an2dl-x58-wave4-followup','-p','ActiveState','--value'],text=True).strip()
  if a in ('inactive','failed'):
   for f in (1,2,3,4):fit('baseline',f,43)
   # No other CUDA processes, two observations. Existing Wave4 job never interrupted.
   def active():
    s=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip();return any(x.strip().isdigit() for x in s.splitlines())
   if not active():
    time.sleep(5)
    if not active():log('gpu_handoff',wave4_state=a);return True
  time.sleep(20)
 return False
def main():
 verify_input();assert j(O/'qualification/cpu.json')['status']=='PASS'
 if not wait_wave4():raise RuntimeError('Wave4 not completed or GPU not free within budget')
 if not run('gpu_qualification','robust_fit.py',['qualify'],estimate=120,retries=0,validate=lambda: j(O/'qualification/gpu.json')['status']=='PASS'):raise RuntimeError('GPU qualification failed')
 milestone('qualified')
 # Primary matched comparison, existing baseline reused.
 if not fit('perm',4,43):raise RuntimeError('Primary permutation fit incomplete')
 if not fit('permblur',4,43):raise RuntimeError('Primary permutation+blur fit incomplete')
 ps=['baseline','perm','permblur'];assert bench(4,43,ps)
 r,e=analysis('screening',[4],43,ps);d=decision(r,e);dump(O/'metrics/screen_gate.json',d);log('screen_gate',decision=d);milestone('screening')
 winner=d['selected'];initial=winner
 # If no qualifying primary arm, one prespecified milder arm only if strong-blur/clean trade-off observed.
 if winner is None and d['mild_trigger'] and enough(3000):
  if fit('mild',4,43) and bench(4,43,['mild']):
   ps.append('mild');r2,e2=analysis('mild_screen',[4],43,ps);d2=decision(r2,e2);dump(O/'metrics/mild_gate.json',d2);winner=d2['selected'];milestone('mild_screen')
 if winner:
  complete=[4]
  for f in (1,2,3):
   if not enough(2500):log('confirmation_budget_stop',policy=winner,completed=complete);break
   if not fit(winner,f,43):break
   if not bench(f,43,['baseline',winner]):break
   complete.append(f);milestone('confirmed_fold'+str(f))
  if len(complete)==4:
   r3,e3=analysis('oof_'+winner,[1,2,3,4],43,['baseline',winner]);c=confirm(r3,winner,e3);dump(O/'metrics/confirmation_gate.json',c);log('confirmation_gate',decision=c);milestone('confirmation')
   # Only complete confirmed winner gets one additional seed pair, no seed search.
   if c['promote'] and enough(5300):
    if fit('baseline',4,42) and fit(winner,4,42) and bench(4,42,['baseline',winner]):
     analysis('seed42_screen',[4],42,['baseline',winner]);milestone('seed42_screen')
   # Optional milder alternative only after complete confirmation, one screen, no grid.
   if d['mild_trigger'] and winner!='mild' and not (O/'metrics/mild_gate.json').exists() and enough(3000):
    if fit('mild',4,43) and bench(4,43,['mild']):
     ps=['baseline','perm','permblur','mild'];rm,em=analysis('mild_screen',[4],43,ps);dm=decision(rm,em);dump(O/'metrics/mild_gate.json',dm);milestone('mild_screen')
  else:
   log('incomplete_confirmation',policy=winner,folds=complete)
   if len(complete)>1 and enough(180):analysis('partial_'+winner,complete,43,['baseline',winner])
 else:log('no_policy_promoted',reason='frozen screening failed; no automatic additional architecture/seed search')
 # Ensure baseline robustness OOF even if no arm passes, time permitting.
 if enough(1100):
  ok=True
  for f in (1,2,3,4):
   if not bench(f,43,['baseline']):ok=False;break
  if ok:analysis('baseline_oof',[1,2,3,4],43,['baseline'])
 log('optional_deferred',consistency='No new matched evidence; not duplicating Dell overnight programme',architecture='No new evidence justifies logpolar or alternate CNN',final_fit='not authorized')
 if enough(240):review('final')
 state('scientific_queue_complete',selected=winner);log('queue_complete',selected=winner,initial=initial)
if __name__=='__main__':
 lock=(O/'controller.lock').open('w')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise SystemExit('Controller already running')
 code=0
 try:main()
 except BaseException as e:
  code=1;log('controller_failure',error=repr(e),traceback=traceback.format_exc());state('failed',reason=repr(e))
 finally:
  try:
   state('finalizing',scientific_exit=code);milestone('final');state('finished' if code==0 else 'finished_with_failure',scientific_exit=code)
  except Exception as e:log('finalization_error',error=repr(e));code=1
  log('controller_exit',exit_code=code)
 raise SystemExit(code)
