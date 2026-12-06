"""Sequential family-view extension; invoked only by the architecture controller."""
from family_train import *
import traceback
from family_analysis import analyze,report,completed
S=FV/'status.json';R=FV/'registry.json'
s=j(S) if S.exists() else dict(phase='queued_after_architecture_confirmation',start_utc=now(),active=None,completed_runs=[],errors=[],no_deadline=True)
reg=j(R) if R.exists() else {}
def state(phase,active=None):
    s.update(phase=phase,active=active,updated_utc=now());write(S,s);write(R,reg)
def child(op,*args):
    subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('family_train.py')),op,*map(str,args)],check=True)
def run(arm,fr,seed,f):
    d=runpath(arm,fr,seed,f);k=d.name
    if (d/'benchmark.json').exists():
        reg[k]={'status':'complete'}
        if k not in s['completed_runs']:s['completed_runs'].append(k)
        state('training');return
    if (d/'collapse_rejected.json').exists():
        reg[k]={'status':'collapse_rejected'};state('training');return
    state('training',dict(arm=arm,fraction=fr,seed=seed,fold=f,run=k))
    reg[k]={'status':'running'};write(R,reg)
    for attempt in range(2):
        try:
            child('fit',arm,fr,seed,f)
            if (d/'collapse_rejected.json').exists():
                reg[k]={'status':'collapse_rejected'};state('training');return
            child('bench',arm,fr,seed,f)
            reg[k]={'status':'complete'};s['completed_runs'].append(k);state('training');return
        except Exception as e:
            s['errors'].append(dict(run=k,attempt=attempt+1,error=repr(e),utc=now()));write(S,s)
            if attempt==0:time.sleep(30)
    reg[k]={'status':'technical_blocked'};state('training');print('FAMILY TECHNICAL BLOCK',k,flush=True)
def run_set(fr,seed,arms=CORE):
    for arm in arms:
        for f in FOLDS:run(arm,fr,seed,f)
    state('analysis',dict(fraction=fr,seed=seed))
    z=analyze(fr);report()
    tag='family_p'+fraction_id(fr)+'_seed'+str(seed)+('_overlay' if arms==('ssl_overlay',) else '')
    subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('w10_report.py')),tag],check=True)
    return z
def main():
    check_audit();q=j(FV/'qualification/cpu_smoke.json');assert q['status']=='PASS' and q['source_sha256']==codehash()
    state('gpu_qualification')
    if not (FV/'qualification/gpu_smoke.json').exists():child('gpu_qualify')
    assert j(FV/'qualification/gpu_smoke.json')['status']=='PASS'
    # Full matched sets mandatory; overlay separate and never treated as supervised labels.
    for seed in (42,44):run_set(1.,seed)
    run_set(1.,42,('ssl_overlay',))
    for fr in (.5,.25):
        z=run_set(fr,42)
        relevant=[v for k,v in z['practical_gates'].items() if k.endswith('_42') and 'ssl_overlay' not in k]
        missing=[a for a in CORE if not completed(a,fr,42)]
        if missing:
            reg[f'fraction_{fraction_id(fr)}_replication']={'status':'technical_or_collapse_blocked','missing':missing}
        elif any(g['practical_gain'] for g in relevant):run_set(fr,44)
        else:reg[f'fraction_{fraction_id(fr)}_replication']={'status':'conditional_skipped','reason':'no preregistered practical pooled gain'}
        state('analysis');report()
    incomplete=[k for k,v in reg.items() if v['status'] in ('technical_blocked','technical_or_collapse_blocked')]
    state('finished_with_blockers' if incomplete else 'finished');report()
    print('FAMILY STUDY FINISHED',s['phase'],flush=True)
    if incomplete:raise RuntimeError('Family study retained technical blockers: '+repr(incomplete))
if __name__=='__main__':
    try:main()
    except BaseException as e:
        s['errors'].append(dict(error=repr(e),traceback=traceback.format_exc(),utc=now()));state('finished_with_blockers' if s['phase']=='finished_with_blockers' else 'blocked',s.get('active'));report();raise
