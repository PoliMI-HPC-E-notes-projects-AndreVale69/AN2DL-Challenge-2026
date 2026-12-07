"""Persistent one-GPU sequential campaign. No deadline or GPU-hour cap."""
from w10_core import *
import fcntl,traceback
S=O/'status.json';R=O/'EXPERIMENT_REGISTRY.json'
lock=(O/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
s=j(S) if S.exists() else dict(start_utc=now(),phase='initialising',active=None,completed_sets=[],completed_runs=[],errors=[],gpu_seconds=0.,no_deadline=True)
reg=j(R) if R.exists() else {**{a+str(seed):{'phase':1,'status':'verified_reuse','source':'Wave9','folds':[1,2,3,4]} for a in ('A','D') for seed in (42,44)},**{a+str(seed):{'phase':1,'status':'queued','folds':[]} for a,seed in P['factorial']['order']},**{v['id']:{**v,'status':'queued'} for v in P['architecture_queue']}}
def state(phase,active=None):
    s.update(phase=phase,active=active,updated_utc=now());write(S,s);write(R,reg)
def invoke(script,args,tag,gpu=False):
    if gpu:
        # Wait rather than compete with unrelated users. Thermal/disk checks also within original trainer.
        while True:
            r=resource()
            if r['free_gib']<P['qualification']['free_disk_gib_min']:raise RuntimeError('Storage reserve reached; explicit operator intervention needed')
            q=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
            if not q and r['gpu_temp']<=80:break
            state('waiting_for_gpu',tag);time.sleep(60)
    env=os.environ.copy();env.pop('W8_TRAIN_STOP_EPOCH',None)
    t=time.monotonic()
    with (O/'logs'/f'{tag}.log').open('a') as out:
        out.write(f'\n=== {now()} {script} {args} ===\n');out.flush()
        z=subprocess.run([sys.executable,'-u',str(HERE/script),*map(str,args)],env=env,stdout=out,stderr=subprocess.STDOUT)
    elapsed=time.monotonic()-t
    if gpu:s['gpu_seconds']+=elapsed
    if z.returncode:raise RuntimeError(f'{script} {args}: exit={z.returncode}; logs/{tag}.log')
    return elapsed
def milestone(tag):
    # All published files are static at the milestone. Dedicated report script also builds SHA manifest.
    state('milestone',tag)
    invoke('w10_report.py',[tag],f'milestone_{tag}')
def fit_set(arm,seed):
    tag=arm+str(seed)
    for f in FOLDS:
        n=name(arm,seed,f)
        if f in reg[tag]['folds']:
            validate(arm,seed,f);continue
        reg[tag]['status']='running';state('training',dict(arm=arm,seed=seed,fold=f,run=n))
        # Retry once from valid atomic epoch checkpoint, never delete or reset weights.
        for attempt in (1,2):
            try:
                invoke('w10_core.py',['fit',arm,seed,f],n+'_fit',True)
                state('benchmark',dict(arm=arm,seed=seed,fold=f,run=n))
                invoke('w10_core.py',['bench',arm,seed,f],n+'_bench',True)
                validate(arm,seed,f);break
            except Exception as e:
                s['errors'].append({'utc':now(),'run':n,'attempt':attempt,'error':repr(e)})
                state('retry_or_stop',n)
                if attempt==2:raise
                time.sleep(30)
        reg[tag]['folds'].append(f);s['completed_runs'].append(n);state('fold_complete',n)
    reg[tag]['status']='complete'
    if tag not in s['completed_sets']:s['completed_sets'].append(tag)
    state('set_complete',tag)
def main():
    state('audit')
    if not (O/'qualification/factorial_audit.json').exists():invoke('w10_core.py',['audit'],'audit')
    assert j(O/'qualification/factorial_audit.json')['status']=='PASS'
    # Exact original C4 residual / Shared C4 GPU qualification from the identical copied code.
    if not (O/'qualification/equivariance.json').exists():
        state('qualification');invoke('test_gcnn.py',[],'qualification',True)
    q=j(O/'qualification/equivariance.json')
    assert all(z['gpu_rotation_prob_max_abs']<1e-5 for z in q['gpu'].values())
    for arm,seed in P['factorial']['order']:
        tag=arm+str(seed);fit_set(arm,seed);milestone('set_'+tag)
    state('factorial_complete')
    milestone('factorial')
    # Advanced stage is a separate worker; its code and frozen contract must be present.
    assert (HERE/'w10_advanced.py').exists(),'Advanced implementation missing; factorial evidence preserved'
    state('advanced')
    # Release the controller file lock only on process exit. Advanced subprocess uses the same single sequential lane.
    invoke('w10_advanced.py',[],'advanced_controller')
    s.update(j(S));reg.update(j(R));state('finished');milestone('final')
if __name__=='__main__':
    try:main()
    except BaseException as e:
        s['errors'].append({'utc':now(),'error':repr(e),'traceback':traceback.format_exc()});state('blocked',s.get('active'))
        print(traceback.format_exc(),flush=True);raise
