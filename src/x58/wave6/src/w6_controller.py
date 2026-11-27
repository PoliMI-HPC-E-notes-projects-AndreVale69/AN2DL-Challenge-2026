"""Bounded autonomous Wave6 confirmation; no dependency on HP/Dell or AI reviewer."""
from w6_common import *
import fcntl,traceback
REG=O/'experiment_registry.json';STATUS=O/'status.json';LOG=O/'decision_log.jsonl';deadline_path=O/'configs/execution_deadline.json'
if deadline_path.exists():DEADLINE=j(deadline_path)['deadline_epoch']
else:
 DEADLINE=time.time()+6*3600;dump(deadline_path,dict(deadline_epoch=DEADLINE,utc=datetime.datetime.fromtimestamp(DEADLINE,datetime.timezone.utc).isoformat()))
STOP=DEADLINE-600;reg=j(REG) if REG.exists() else {}
def log(event,**kw):
 x=dict(utc=now(),event=event,**kw)
 with LOG.open('a') as f:f.write(json.dumps(x)+'\n')
 print('W6',json.dumps(x),flush=True)
def state(phase,**kw):dump(STATUS,dict(utc=now(),phase=phase,deadline_epoch=DEADLINE,resources=resource(),**kw))
def record(k,**kw):
 reg[k]={**reg.get(k,{}),**kw,'updated':now()};dump(REG,reg)
def service(s):
 x=subprocess.check_output(['systemctl','--user','show',s,'-p','ActiveState','-p','Result'],text=True);return dict(l.split('=',1) for l in x.splitlines() if '=' in l)
def run(k,script,args,timeout=1800,retry=0,validate=None,final=False):
 if reg.get(k,{}).get('status')=='complete':
  if validate:validate()
  return True
 limit=DEADLINE if final else STOP
 if time.time()+min(timeout,120)>limit:record(k,status='skipped',reason='deadline');return False
 cmd=[sys.executable,'-u',str(O/'src'/script),*map(str,args)]
 tries=reg.get(k,{}).get('attempts',0)
 while tries<=retry:
  tries+=1;record(k,status='running',attempts=tries,command=cmd);state(k,active=k);log('start',key=k,attempt=tries,command=cmd)
  t=time.time()
  with (O/'logs'/f'{k}_attempt{tries}.log').open('a') as stream:
   p=subprocess.Popen(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
   try:code=p.wait(timeout=max(1,min(timeout,limit-time.time())))
   except subprocess.TimeoutExpired:
    p.terminate()
    try:code=p.wait(timeout=20)
    except subprocess.TimeoutExpired:p.kill();code=p.wait()
  if code==0:
   try:
    if validate:validate()
    record(k,status='complete',exit_code=code,wall_s=time.time()-t);log('complete',key=k);return True
   except Exception as e:code=90;log('validation_failure',key=k,error=repr(e))
  record(k,status='failed',exit_code=code,wall_s=time.time()-t);log('failure',key=k,exit_code=code)
 return False
def milestone(s):
 def check():
  d=O/'transfer'/s;assert sha(d/'bundle.tar.gz')==(d/'bundle.sha256').read_text().split()[0]
 return run('report_'+s,'w6_report.py',[s],timeout=300,validate=check,final=True)
def wait_diagnostics():
 state('waiting_diagnostics')
 for s,file in [('an2dl-x58-wave6-features','diagnostics/representation.json'),('an2dl-x58-wave6-colour','diagnostics/colour_summary.json')]:
  while service(s)['ActiveState'] in ('active','activating','deactivating') and time.time()<STOP-2400:time.sleep(15)
  z=service(s);complete=z['Result']=='success' and (O/file).exists()
  record(s,status='complete' if complete else 'failed',service=z)
  if not complete:log('diagnostic_incomplete',service=s,state=z)
 # Never begin training if feature process is still using GPU, or another workload appeared.
 for _ in range(2):
  x=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
  assert not any(v.strip().isdigit() for v in x.splitlines()),'GPU occupied'
  time.sleep(3)
def review(stage):
 d=O/'reviews'/stage;d.mkdir(exist_ok=True)
 if (d/'exit.json').exists():return
 prompt=f"Read-only independent scientific review of {O}. Inspect only configs, source scripts, diagnostic summary JSON, metric analysis JSON, and completed run metadata. Verify matched controls, train-side probe isolation, class0 collapse evidence, frozen dual gate, confirmation plan and limitations. Do not modify files, inspect credentials, use test/locked data, launch training or agents. Return concise concerns. No external dependencies."
 (d/'prompt.txt').write_text(prompt);cmd=['/home/andre/.local/bin/codex','exec','--sandbox','read-only','-c','approval_policy="never"','-m','gpt-6.2-sol','--ephemeral','-'];dump(d/'invocation.json',dict(argv=cmd,requested_model='gpt-6.2-sol',timeout_s=150))
 try:
  with (d/'response.txt').open('w') as f:code=subprocess.run(cmd,input=prompt,text=True,stdout=f,stderr=subprocess.STDOUT,cwd=O,timeout=150).returncode
 except Exception as e:code=124;(d/'error.txt').write_text(repr(e))
 dump(d/'exit.json',dict(exit_code=code,utc=now(),resolution='No automatic changes or reviewer-dependent scheduling. Human interpretation of concerns retained.'));log('review',stage=stage,exit_code=code)
def main():
 wc.verify_input();assert j(O/'metrics/dual_analysis.json')['gates']['mild_0.50']['promote'];assert j(O/'configs/confirmation_addendum.json')['frozen_before_new_confirmation_results'];wait_diagnostics();milestone('diagnostics')
 if time.time()<STOP-7200:review('diagnostics')
 complete=[4]
 for f in (1,2,3):
  if time.time()+2500>STOP:log('budget_stop',completed=complete);break
  def check(f=f):
   d=O/'replication'/'runs'/f'mild_seed43_fold{f}';m=j(d/'metadata.json');assert m['checkpoint_epoch']==80 and m['checkpoint_sha256']==sha(d/'last.pt');b=O/'replication'/'metrics'/f'mild_seed43_fold{f}';z=j(b/'benchmark.json');assert set(z['conditions'])==set(CONDS) and all(sha(b/f'{c}.csv')==v['probabilities_sha256'] for c,v in z['conditions'].items())
  if not run(f'mild_fold{f}','w6_confirm.py',['fit',f,STOP],timeout=4200,retry=1,validate=check):break
  complete.append(f);tag='fold'+str(f)
  run('analysis_'+tag,'w6_confirm.py',['analyze',str(f),tag],timeout=300,validate=lambda tag=tag:j(O/'metrics'/tag/'analysis.json'));milestone(tag)
 if len(complete)==4:
  run('analysis_confirmation_only','w6_confirm.py',['analyze','1,2,3','confirmation_only'],timeout=300,validate=lambda:j(O/'metrics/confirmation_only/analysis.json'))
  run('analysis_oof','w6_confirm.py',['analyze','1,2,3,4','oof'],timeout=300,validate=lambda:j(O/'metrics/oof/analysis.json'))
  assert (O/'metrics/oof/analysis.json').exists(), 'Missing pooled OOF analysis';log('final_gate',gate=j(O/'metrics/oof/analysis.json')['gate'])
 else:log('partial_confirmation',folds=complete)
 if time.time()<STOP-240:review('final')
 state('research_queue_complete',completed_folds=complete)
if __name__=='__main__':
 lock=(O/'controller.lock').open('w')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise SystemExit('already running')
 code=0
 try:main()
 except BaseException as e:code=1;log('controller_error',error=repr(e),traceback=traceback.format_exc())
 finally:
  state('finalizing',exit_code=code)
  try:
   if milestone('final'):
    logp=ROOT/'src/RESEARCH_LOG_X58.md';marker='### Wave 6 morphology recovery — 2026-11-27'
    if marker not in logp.read_text():
     with logp.open('a') as f:f.write('\n\n'+marker+'\n\n'+(O/'REPORT.md').read_text())
   else:code=1
  except Exception as e:log('report_failure',error=repr(e));code=1
  state('finished' if code==0 else 'finished_with_error',exit_code=code);log('controller_exit',exit_code=code)
 raise SystemExit(code)
