"""Single-GPU, complete-fold-set-first bounded execution controller."""
from w9 import *
from w9_report import render,pack
import fcntl,traceback
B=P9['budget'];QUEUE=[tuple(z) for z in P9['queue']]
S=O/'status.json';LOCK=O/'controller.lock'
lock=LOCK.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
s=j(S) if S.exists() else dict(start_epoch=time.time(),start_utc=now(),phase='initialising',gpu_seconds=0.,completed_runs=[],completed_sets=[],skipped=[],errors=[],runtime_seconds={},active=None)
deadline=s['start_epoch']+B['wall_seconds']
def status(phase,active=None):
    s.update(phase=phase,active=active,updated_utc=now(),wall_elapsed_seconds=time.time()-s['start_epoch'],wall_deadline_utc=datetime.datetime.fromtimestamp(deadline,datetime.timezone.utc).isoformat(),gpu_remaining_seconds=B['gpu_seconds']-s['gpu_seconds'])
    write(S,s)
def invoke(args,log,gpu=False,timeout=None):
    if gpu:
        # Do not compete with an existing compute job; never terminate another process.
        q=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
        assert not q or q=='[Not Supported]',f'GPU occupied: {q}'
        assert resource()['gpu_temp']<=80
    env=os.environ.copy();t=time.time()
    limit=min(deadline-B['report_reserve_s'],t+(B['gpu_seconds']-s['gpu_seconds'])) if gpu else deadline
    env['W8_TRAIN_STOP_EPOCH']=str(limit-20)
    cap=max(1,int(limit-t));cap=min(cap,timeout) if timeout else cap
    with open(O/'logs'/log,'a') as out:
        out.write(f'\n=== {now()} {args} ===\n');out.flush()
        try:
            p=subprocess.run([sys.executable,'-u',str(HERE/args[0]),*map(str,args[1:])],stdout=out,stderr=subprocess.STDOUT,env=env,timeout=cap)
            code=p.returncode
        except subprocess.TimeoutExpired:code=124
    elapsed=time.time()-t
    if gpu:s['gpu_seconds']+=elapsed
    status(s['phase'],s['active'])
    if code:raise RuntimeError(f'{args} exited {code}; see logs/{log}')
    return elapsed
def publish(tag,analysis=True):
    status('analysis',tag)
    if analysis:invoke(['w9_analysis.py'],f'analysis_{tag}.log',timeout=600)
    result=j(O/'results.json') if (O/'results.json').exists() else None
    status('milestone_ready',tag);render(s,result);pack(tag,s)
def expected(arm):
    default=B['estimate_seconds_per_fold'][arm]
    observed=[v for k,v in s['runtime_seconds'].items() if k.startswith(arm+'_')]
    return max(default,max(observed,default=0))*B['reserve_factor']
def can_start(arm,seed):
    remaining=sum(name(arm,seed,f) not in s['completed_runs'] for f in (1,2,3,4))
    est=remaining*expected(arm)
    return est<=B['gpu_seconds']-s['gpu_seconds'] and est<=deadline-time.time()-B['report_reserve_s']
try:
    status('awaiting_input_audit')
    audit_limit=min(deadline-900,time.time()+900)
    while not (O/'qualification/input_audit.json').exists():
        if time.time()>audit_limit:raise RuntimeError('Input audit timed out; no training started')
        unit=subprocess.check_output(['systemctl','--user','show','an2dl-x58-wave9-audit','-p','ActiveState','-p','Result'],text=True)
        if 'ActiveState=failed' in unit or ('ActiveState=inactive' in unit and 'Result=success' not in unit):raise RuntimeError('Input audit failed; see logs/audit.log')
        time.sleep(10)
    assert j(O/'qualification/input_audit.json')['status']=='PASS'
    status('qualification')
    if not (O/'qualification/equivariance.json').exists():invoke(['test_gcnn.py'],'qualification.log',gpu=True,timeout=600)
    q=j(O/'qualification/equivariance.json')
    for arch in ('resgc4','resgc4_max'):
        z=q[arch];assert z['parameters']==602074 and z['feature_equivariance_max_abs_fp64']<1e-9 and z['output_rotation_max_abs_fp64']<1e-9 and z['all_gradients_finite_nonzero']
    for arch,z in q['gpu'].items():assert z['gpu_rotation_prob_max_abs']<1e-5 and z['gpu_repeat_inference_max_abs']<1e-5
    status('qualified');publish('00_preflight')
    for arm,seed in QUEUE:
        tag=arm+str(seed)
        if tag in s['completed_sets']:continue
        if arm in ('C','E') and not all(k in s['completed_sets'] for k in ('D42','D44','A42','A44')):
            s['skipped'].append(dict(set=tag,reason='primary sets incomplete'));status('budget_check');continue
        if arm=='E' and not all(k in s['completed_sets'] for k in ('C42','C44')):
            s['skipped'].append(dict(set=tag,reason='C fresh confirmation incomplete'));status('budget_check');continue
        if not can_start(arm,seed):
            s['skipped'].append(dict(set=tag,reason='complete fold set exceeds conservative remaining GPU or wall budget',estimated_seconds=4*expected(arm)))
            status('budget_check')
            # Preserve priority; do not fill remaining budget with lower-priority partial runs.
            for a,b in QUEUE[QUEUE.index((arm,seed))+1:]:
                if a+str(b) not in s['completed_sets']:s['skipped'].append(dict(set=a+str(b),reason='higher-priority set could not be completed'))
            break
        for f in (1,2,3,4):
            n=name(arm,seed,f)
            if n in s['completed_runs']:validate(arm,seed,f);continue
            status('training',dict(arm=arm,seed=seed,fold=f,run=n))
            t=invoke(['w9.py','fit',arm,seed,f],n+'_fit.log',gpu=True)
            status('benchmark',dict(arm=arm,seed=seed,fold=f,run=n))
            t+=invoke(['w9.py','bench',arm,seed,f],n+'_bench.log',gpu=True)
            validate(arm,seed,f);s['runtime_seconds'][f'{arm}_{seed}_{f}']=t;s['completed_runs'].append(n)
            status('fold_complete',n)
        s['completed_sets'].append(tag);status('set_complete',tag);publish('set_'+tag)
    status('finished')
except BaseException as e:
    s['errors'].append(dict(utc=now(),error=repr(e),traceback=traceback.format_exc()));status('failed',s.get('active'));print(traceback.format_exc(),flush=True)
finally:
    phase=s['phase']
    try:
        if (O/'qualification/input_audit.json').exists() and time.time()<deadline-120:
            invoke(['w9_analysis.py'],'analysis_final.log',timeout=max(30,min(600,int(deadline-time.time()-90))))
    except Exception as e:s['errors'].append(dict(utc=now(),error=repr(e),stage='final_analysis'));phase='failed'
    status(phase)
    result=j(O/'results.json') if (O/'results.json').exists() else None
    render(s,result);pack('final',s)
    # Append only to the new run's research log; historical project log remains untouched.
    (O/'reports'/'completion.md').write_text(f'Final state {phase} at {now()}; completed sets {s["completed_sets"]}.\n')
    print('WAVE9 FINAL',phase,s['completed_sets'],flush=True)
