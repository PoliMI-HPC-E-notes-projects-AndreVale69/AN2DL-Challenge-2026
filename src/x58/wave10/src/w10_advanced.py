"""Resumable sequential research queue after the exact factorial. No deadline.
Each technical failure is distinguished from a scientific rejection; dependent
branches stop when their frozen prerequisite fails. Never launches final fitting.
"""
from w10_core import *
import traceback
S=O/'status.json';R=O/'EXPERIMENT_REGISTRY.json'
s=j(S);reg=j(R);add=j(O/'configs/architecture_addendum.json')
queue=list(P['architecture_queue'])
for extra in add['extra_arms']:
    # Stable insertion after the corresponding phase.
    ix=max(i for i,v in enumerate(queue) if v['phase']==extra['phase'])+1
    queue.insert(ix,extra)
for v in queue:reg.setdefault(v['id'],{**v,'status':'queued','completed_folds':{}})
def state(phase,active=None):
    s.update(phase=phase,active=active,updated_utc=now(),no_deadline=True);write(S,s);write(R,reg)
def error(stage,e):
    s.setdefault('errors',[]).append(dict(utc=now(),stage=stage,error=repr(e),classification='technical_failure',traceback=traceback.format_exc()))
def invoke(script,args,tag,gpu=False):
    if gpu:
        while True:
            r=resource()
            if r['free_gib']<P['qualification']['free_disk_gib_min']:raise RuntimeError('Storage reserve reached')
            q=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
            if (not q or q=='[Not Supported]') and r['gpu_temp']<=80:break
            time.sleep(60)
    env=os.environ.copy();env.pop('W8_TRAIN_STOP_EPOCH',None)
    t=time.monotonic()
    with (O/'logs'/f'{tag}.log').open('a') as f:
        f.write(f'\n=== {now()} {script} {args} ===\n');f.flush()
        try:p=subprocess.run([sys.executable,'-u',str(HERE/script),*map(str,args)],stdout=f,stderr=subprocess.STDOUT,env=env)
        finally:
            if gpu:s['gpu_seconds']+=time.monotonic()-t
    if p.returncode:raise RuntimeError(f'{script} {args} exit={p.returncode}; logs/{tag}.log')
def milestone(tag):
    state('milestone',tag);invoke('w10_report.py',[tag],'milestone_'+tag)
def checked(script,args,tag,gpu=False):
    for attempt in (1,2):
        try:invoke(script,args,tag,gpu);return
        except Exception as e:
            error(tag,e);state('retry_or_stop',tag)
            # A disk guard stops the entire campaign; it is not a model defect.
            if 'Storage reserve reached' in str(e) or resource()['free_gib']<P['qualification']['free_disk_gib_min']:raise
            if attempt==2:raise
            time.sleep(15)
def folds(v,seed,fs):
    id=v['id'];arch=v['arch'];r=reg[id];done=r.setdefault('completed_folds',{}).setdefault(str(seed),[])
    for f in fs:
        n=f'{arch}_N2_seed{seed}_fold{f}'
        if f not in done:
            r['status']='training';state('training',dict(phase=v['phase'],candidate=id,arch=arch,seed=seed,fold=f,run=n))
            if (O/'runs'/n/'metadata.json').exists() and (O/'metrics'/n/'benchmark.json').exists():
                checked('w10_variant.py',['validate',arch,seed,f],n+'_recovered_validation')
            else:
                checked('w10_variant.py',['fit',arch,seed,f],n+'_fit',True)
                state('benchmark',dict(candidate=id,seed=seed,fold=f,run=n))
                checked('w10_variant.py',['bench',arch,seed,f],n+'_bench',True)
        # Geometric diagnostics are mandatory for every screened candidate, not a new augmentation search.
        state('geometry',dict(candidate=id,seed=seed,fold=f))
        checked('w10_geom.py',[arch,seed,f],n+'_geometry',True)
        if f not in done:done.append(f)
        if n not in s['completed_runs']:s['completed_runs'].append(n)
        state('fold_complete',n)
def screen(v,seed,fs):
    arch=v['arch'];state('screen_analysis',dict(candidate=v['id'],seed=seed,folds=list(fs)))
    checked('w10_analysis.py',['screen',arch,seed,','.join(map(str,fs))],f'{v["id"]}_screen_{seed}_{"".join(map(str,fs))}')
    if (O/'qualification/d2_full_reference.json').exists():
        try:checked('w10_d2full.py',[arch,seed,','.join(map(str,fs))],f'{v["id"]}_d2full_{seed}_{"".join(map(str,fs))}')
        except Exception as e:error('supplementary_D2_full_'+arch,e);state('screen_analysis',arch)
    return j(O/'metrics/decisions'/arch/f'seed{seed}_folds{"".join(map(str,fs))}.json')
def terminal(v,status,reason,**extra):
    r=reg[v['id']];r.update(status=status,reason=reason,**extra);state('decision',v['id']);milestone(('recovered_decision_' if r.get('recovered_from') else 'decision_')+v['id'])
def qualified_parent(id):
    # Full seed42 confirmation and replicated seed44 evidence, not an exploratory two-fold screen.
    r=reg.get(id,{});return r.get('status')=='promoted' or (r.get('status')=='confirmed_not_promoted' and r.get('seed44_confirmation',{}).get('passed',False))
def run_one(v):
    id,arch=v['id'],v['arch'];r=reg[id]
    terminal_states=('promoted','confirmed_not_promoted','screen_rejected','confirmation_rejected','qualification_rejected','conditional_skipped','technical_blocked')
    if r['status'] in terminal_states:return
    if r['status']=='dependency_blocked':r['status']='queued'
    req=v.get('requires_any',[])
    if req and not any(qualified_parent(p) for p in req):
        if any(reg.get(p,{}).get('status') in ('technical_blocked','dependency_blocked','queued','training','qualification') for p in req):
            terminal(v,'dependency_blocked','Prerequisite evidence incomplete because of technical failure',parents=req);return
        terminal(v,'conditional_skipped','No preregistered parent completed confirmation',parents=req);return
    if v['phase']==3 and not reg.get('morphology_diagnostics',{}).get('status')=='complete':
        terminal(v,'technical_blocked','Frozen-feature diagnostic stage incomplete');return
    if v['phase']==4 and not reg.get('group_correctness',{}).get('status')=='complete':
        terminal(v,'technical_blocked','Generic group-law/gradient qualification incomplete');return
    try:
        r['status']='qualification';state('qualification',dict(candidate=id,arch=arch))
        q=O/'qualification'/f'{arch}.json'
        if not q.exists() or j(q).get('status') not in ('passed','rejected'):
            checked('w10_qual.py',[arch],id+'_qualification',True)
        a=j(q)
        if a['status']!='passed':
            terminal(v,'qualification_rejected',a.get('reason','Frozen correctness, capacity or tiny-fit gate failed'));return
        folds(v,42,(1,2));a=screen(v,42,(1,2))
        r['screen']=dict(checks=a['checks'],gains=a['gains'],speed_ratio=a['speed_ratio'],passed=a['pass_screen'])
        if not a['pass_screen']:
            terminal(v,'screen_rejected','Matched two-fold screening failed');return
        folds(v,42,(3,4));a=screen(v,42,FOLDS)
        r['seed42_confirmation']=dict(checks=a['checks'],gains=a['gains'],passed=a['pass_screen'])
        if not a['pass_screen']:
            terminal(v,'confirmation_rejected','Full seed42 gate failed after additional folds');return
        folds(v,44,FOLDS);a=screen(v,44,FOLDS)
        r['seed44_confirmation']=dict(checks=a['checks'],gains=a['gains'],passed=a['pass_screen'])
        # Both full seed sets are retained regardless of the second result; evaluate all absolute guards.
        state('promotion_analysis',id)
        checked('w10_analysis.py',['promote',arch],id+'_promotion')
        if (O/'qualification/d2_full_reference.json').exists():
            try:checked('w10_d2full.py',[arch,'mean','1,2,3,4'],id+'_d2full_mean')
            except Exception as e:error('supplementary_D2_full_'+arch,e);state('promotion_analysis',id)
        p=j(O/'metrics/decisions'/arch/'promotion.json')
        ok=bool(p['pass'] and a['pass_screen'])
        terminal(v,'promoted' if ok else 'confirmed_not_promoted','All prospective guards passed; separate authorization only' if ok else 'Full evidence retained; one or more reliability/promotion guards failed',promotion_failed=p['failed'],promotion_passed=ok)
    except Exception as e:
        error(id,e)
        if resource()['free_gib']<P['qualification']['free_disk_gib_min']:raise
        terminal(v,'technical_blocked',str(e))
def independent_stage(key,script,args,gpu=False):
    if reg.get(key,{}).get('status')=='complete':return True
    reg[key]={'phase':'diagnostic','status':'running'};state(key)
    try:
        checked(script,args,key,gpu);reg[key]['status']='complete';state(key+'_complete');milestone(key);return True
    except Exception as e:
        error(key,e);reg[key].update(status='technical_blocked',reason=str(e));state(key+'_blocked');milestone(key+'_blocked');return False
def recovery_gate():
    audit=j(O/'recovery/20261129/checkpoint_audit.json');assert audit['status']=='PASS'
    paused=audit['paused'];n=paused['run'];arch='resgc4_multiorient'
    # Resume the interrupted fit to 80, then run its real benchmark and geometry.
    state('recovery_acceptance_fit',dict(arch=arch,seed=42,fold=1,run=n))
    checked('w10_variant.py',['fit',arch,42,1],n+'_recovery_fit',True)
    state('recovery_acceptance_benchmark',dict(arch=arch,seed=42,fold=1,run=n))
    if not (O/'metrics'/n/'benchmark.json').exists():checked('w10_variant.py',['bench',arch,42,1],n+'_recovery_bench',True)
    checked('w10_variant.py',['validate',arch,42,1],n+'_recovery_validation')
    checked('w10_geom.py',[arch,42,1],n+'_recovery_geometry',True)
    reg['multiorient'].setdefault('completed_folds',{}).setdefault('42',[])
    if 1 not in reg['multiorient']['completed_folds']['42']:reg['multiorient']['completed_folds']['42'].append(1)
    if n not in s['completed_runs']:s['completed_runs'].append(n)
    # Recover existing fits first, no fit/bench subprocess for these 14.
    ids=list(audit['completed'])
    order=[i for i in ('orientation','channelattn','groupmax','asym') if i in ids]+[i for i in ids if i not in ('orientation','channelattn','groupmax','asym')]
    completed=[];failed={}
    for i in order:
        q=audit['completed'][i];arch=q['arch'];n=f'{arch}_N2_seed42_fold1'
        state('recovering_geometry',dict(candidate=i,arch=arch,seed=42,fold=1,run=n))
        try:
            checked('w10_variant.py',['validate',arch,42,1],n+'_recovered_validation')
            assert sha(O/'runs'/n/'last.pt')==q['checkpoint_sha256']
            checked('w10_geom.py',[arch,42,1],n+'_recovery_geometry',True)
            fs=reg[i].setdefault('completed_folds',{}).setdefault('42',[])
            if 1 not in fs:fs.append(1)
            if n not in s['completed_runs']:s['completed_runs'].append(n)
            reg[i]['status']='queued';reg[i]['geometry_recovered']=True;completed.append(i)
        except Exception as e:
            error('recovery_geometry_'+i,e);reg[i].update(status='technical_blocked',reason=str(e));failed[i]=str(e)
        state('recovery_geometry_complete',i)
    write(O/'recovery/20261129/acceptance.json',dict(status='PASS' if not failed else 'PASS_WITH_INDEPENDENT_TECHNICAL_BLOCKERS',resumed_run=paused['run'],resumed_from_epoch=paused['epoch'],recovered=completed,technical_blockers=failed,utc=now()))
    milestone('recovery_acceptance')
def main():
    assert sha(O/'configs/protocol.json')==(O/'configs/protocol.sha256').read_text().split()[0]
    assert all(reg[k]['status']=='complete' for k in ('C42','C44','B42','B44'))
    assert j(O/'metrics/factorial.json')['complete']
    if (O/'recovery/20261129/checkpoint_audit.json').exists() and not (O/'recovery/20261129/acceptance.json').exists():
        recovery_gate()
    # Fully matched factorial arms can be assessed under the new Wave10 guards too.
    # C remains a clean comparator even if it fails the robustness/reliability gate.
    for arm in ('B','C'):
        dest=O/'metrics/decisions'/arm;dest.mkdir(parents=True,exist_ok=True)
        independent_stage('factorial_promotion_'+arm,'w10_analysis.py',['promote',arm])
    independent_stage('group_correctness','w10_qual.py',['group'])
    independent_stage('ordinary_cnn_benchmark','w10_qual.py',['ordinary'],True)
    independent_stage('morphology_diagnostics','w10_diag.py',[],True)
    # D is the fixed, already verified architecture/normalisation anchor.
    # Keep individual interventions matched; no dynamic width/depth tuning on held-out metrics.
    priority=['multiorient','orientation','channelattn','groupmax','asym']
    byid={v['id']:v for v in queue}
    for id in priority:run_one(byid[id])
    for v in queue:
        if v['id'] not in priority:run_one(v)
    # User-authorized Wave10 extension, strictly after architecture confirmation.
    independent_stage('family_view_study','family_controller.py',[],True)
    # Inference-only work for full seed sets: include the D reference and all confirmed candidates,
    # even if their absolute promotion gate failed. No claims from partial screens.
    candidates=['D']+[v['arch'] for v in queue if reg[v['id']]['status'] in ('promoted','confirmed_not_promoted')]
    for arm in candidates:
        key='TTA_'+arm
        if reg.get(key,{}).get('status')=='complete':continue
        reg[key]={'phase':9,'status':'running'}
        try:
            for seed in (42,44):
                for f in FOLDS:
                    state('tta',dict(arm=arm,seed=seed,fold=f))
                    checked('w10_geom.py',[arm,seed,f,'full'],f'tta_{arm}_{seed}_{f}',True)
            checked('w10_geom.py',['aggregate',arm],f'tta_{arm}_aggregate')
            reg[key]['status']='complete';state('tta_complete',arm);milestone(key)
        except Exception as e:
            error(key,e);reg[key].update(status='technical_blocked',reason=str(e));state('tta_blocked',arm);milestone(key+'_blocked')
    state('advanced_finished');print('WAVE10 ADVANCED QUEUE COMPLETE',flush=True)
if __name__=='__main__':main()
