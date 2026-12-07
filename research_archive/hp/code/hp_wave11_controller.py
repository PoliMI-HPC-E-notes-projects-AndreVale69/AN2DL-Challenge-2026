"""Wave11 autonomous, budgeted, development-only campaign."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='4'
import sys,time,json,hashlib,shutil,fcntl,traceback,subprocess,argparse
from pathlib import Path
import numpy as np,pandas as pd,torch
from hp_wave11_data import R,E,j,dump,audit,all_d2,model_oof
from hp_wave11_train import guard,cool,runpath,qualify_cpu
from hp_wave5_audit import W5,STRICT,load_strict,cache_info
from hp_wave10_spatial import prior_prob,prob_write
from hp_wave9_spatial import external
from hp_wave5_train import enrich
from hp_wave6_analysis import draws,boot,ci,rescue
from hp_wave6_audit import checked
from hp_wave3 import COLS,PC,score
from hp_foundation import ROOT,sha
from hp_runtime_safety import classify
P=R/'protocol.json';REG=R/'EXPERIMENT_REGISTRY.json';STATUS=R/'status.json';AMEND=R/'protocol_amendment_01.json'
SRC=['hp_wave11_data.py','hp_wave11_train.py','hp_wave11_spatial.py','hp_wave11_controller.py']
G=dict(primary_gain=.003,standalone_gain=.005,standalone_drop=.005,secondary_drop=.005,macro_drop=.01,focus_f1_drop=.08,recall_drop=.10,nll_increase=.10,mixed_drop=.01,blur_drop=.015,permutation_drop=.015,class0_gain=.05)
OBJ={'D1':'CE .75 + .25 T=2 KL to verified outer-fold ResGC4 N2 seed43 in-sample teacher, no outer validation groups','D2':'same CE/KL to equal outer ResGC4 and genuine nested OOF generic DINOv2/DINOv3 probability mixture','B1':'class-normalized bounded 0.8–1.2 training weights from inner grouped OOF difficulty','B4':'class-normalized 0.8–1.2 weights on inner probe disagreement','B2':'class-preserving replacement samples, bounded 0.8–1.2 difficulty probabilities; exact class counts and exposures','B3':'four-epoch mild easy-to-hard within-epoch ordering with fixed jitter; same samples and exposures','C1':'generalized CE q=.5, stable log probability implementation','C2':'CE + .1 reverse CE with clipped label probability .01','C3':'bounded focal CE * (.25+.75*(1-p_true)^2)','C4':'inverse-sqrt train class frequency weights clipped [.8,1.25] then normalized to mean one','D3':'D1 alpha .25 scaled by teacher max probability','D5':'D1 alpha .25 on focus classes 0/6/7, .0625 elsewhere','C5':'not repeated: Astra three-way conditional CE on 0/6/7 failed matched gate; pairwise variant not justified absent new mechanism','D4':'deferred unless successful clean distillation but fragile; would require transformed teacher training targets and matched student transform budget'}
AMEND_SRC=SRC+['hp_runtime_safety.py']
AMENDMENT=dict(id='HP-W11-amendment-01',reason='Resume after overnight stops (C2 thermal stop at epoch 15/20; scarcity reuse schema KeyError). Execution-only amendment.',changes=['wall-clock deadline and hours budget removed (room() always true); scientific gates unchanged','thermal: unchanged 90C hard limit now enforced after every optimiser step / eval batch by an adaptive governor (duty-cycle pauses above 84C, forced cooling at 88C, suspension until <=80C at >=90C, abort after repeated events); an epoch is no longer discarded for touching 90C because its computation is temperature independent, but GPU work stops immediately','resume accepts checkpoints whose config differs only by the frozen original train-source digest','child failures classified; non-scientific failures (thermal/disk/OOM/interrupt/unknown) stop the controller for supervised bounded retry instead of silently skipping an arm','budget cap of one non-spatial confirmation removed: every arm passing the unchanged fold-2 robust screen proceeds to the unchanged independent confirmation','resume mode skips arms whose registry state is already terminal; completed fits, analyses and milestones reused'],unchanged=['gates','objectives','primary/secondary ensembles','screen and confirmation rules','bootstrap','training recipe','data populations','fold0 sealed','no final fit/test/upload'])
def room(seconds):
    """Amendment 01: no artificial wall-clock budget. Physical safety stops remain in guard()."""
    return True
def seal_amendment():
    p=j(P);h={n:sha(ROOT/'src'/n) for n in AMEND_SRC};a=dict(AMENDMENT,predecessor_sources=p['sources'],sources=h,gates=p['gates'],strict_sha256=sha(STRICT),protocol_sha256=sha(P),sealed_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    assert p['gates']==G
    if AMEND.exists():
        b=j(AMEND);assert b['sources']==h,'provenance: amended sources changed after sealing; create a new numbered amendment';return b
    dump(AMEND,a);(R/'PROTOCOL_AMENDMENT_01.md').write_text('# Wave 11 protocol amendment 01\n\n'+json.dumps(a,indent=2)+'\n');return a
def protocol_amended():
    p=j(P);a=j(AMEND);h={n:sha(ROOT/'src'/n) for n in AMEND_SRC}
    assert p['strict_sha256']==sha(STRICT) and a['strict_sha256']==sha(STRICT) and a['protocol_sha256']==sha(P),'provenance: strict/protocol digest'
    assert a['predecessor_sources']==p['sources'],'provenance: amendment predecessor'
    assert a['sources']==h,'provenance: sources differ from sealed amendment'
    assert a['gates']==p['gates']==G,'provenance: gates changed';return p
def status(stage,**kw):dump(STATUS,dict(stage=stage,at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**kw))
def reg(name,state,**kw):
    d=j(REG) if REG.exists() else {};d[name]=dict(state=state,at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**kw);dump(REG,d)
def protocol(hours):
    h={n:sha(ROOT/'src'/n) for n in SRC}
    if P.exists():p=j(P);assert p['sources']==h and p['strict_sha256']==sha(STRICT);return p
    assert 0<hours<=12;path,meta,ids,arr=cache_info(6);assert sha(path/'prefix.npy')==meta['prefix_sha256']
    p=dict(id='HP-W11-data-centric-v1',sources=h,strict_sha256=sha(STRICT),prefix_sha256=meta['prefix_sha256'],audit_sha256=sha(R/'audit.json'),hours=hours,deadline_epoch=time.time()+3600*hours,min_free_bytes=6*2**30,thermal_stop_c=90,cooldown_c=84,screen_fold=2,confirmation_order=[1,3,4],objectives=OBJ,primary_queue=['D1','D2','B1','C1','C2','C3','C4','B4'],conditional_queue={'D3,D5':'D1 or D2 clean screen passes; at most confidence-aware D3 then targeted D5 if time','B2,B3':'B1/B4 passes; preserve exposures; no more than two additional screens','E0,E1,E2,E3':'full 256 token RAM-only screen after core objectives; confirmation only if gate passes','combined':'only two independently confirmed interventions; no combinations of rejected arms'},reference='strict Wave5 HP6 seed42 fixed20, 224 C4, hard CE; exact fold-specific archived probabilities and checkpoints',primary='fixed 0.5 HP + 0.25 ResGC4 N2 seed43 + 0.25 Dell D2; replace HP only',secondary=['equal HP/ResGC4 N2','equal HP/Shared C4','0.9 reference triple + 0.1 new candidate, diagnostic only'],gates=G,screen='fold2: primary delta>=.003 OR standalone >=+.005 and primary>=0 OR class0 F1 gain>=.05 and standalone>=-.005 and primary>=0; other guards mandatory. Paired group bootstrap. Robustness on initial passing candidates, then independent fold1 positive primary gain (or positive standalone when primary neutral) and combined gate; remaining 3,4 if budget. Pooled gate plus >=2 of independent folds primary nonnegative, no claim of independent unseen test. At most one full training confirmation and one spatial confirmation if budget.',corruption=['mixture_A','blur_1.5','perm_RBG'],bootstrap=dict(unit='safety group stratified by fold',reps=2000,seed=20261127),training=dict(seed=42,epochs=20,batch=32,micro=16,backbone_lr=3e-5,head_lr=.001,wd=.01,warmup=2,clip=1.,geometry='matched Wave5 random C4',precision='FP32'),retention='all historical artifacts preserved. For new fits only one current atomic resume (includes optimizer); at epoch20 replace transient resume with compact final checkpoint, retaining history and predictions. No new disk patch cache. At least 6 GiB free plus temporary-write headroom. Prefer full confirmation to more screens.',data='A0 strict only. No newly approved labels, A1–A3 not executed. Blinded sheets for review but no automatic relabeling.',teacher='Outer checkpoint training exactly strict complement; verify held-out replay then infer training rows. ResGC4 targets are in-sample, not inner OOF; no outer leakage. Genuine inner grouped OOF generic probes supply difficulty and second ensemble component. No historical pooled OOF teacher targets; D2 used only for matched evaluation.',decision='fixed T=1.5 probability temperature, conservative train prior exponent -.15, conditional 0/6/7 redistribution, prespecified diagnostics only; learned logit corrections deferred without independent nested HP6 predictions; no learned weights/calibration or validation tuning.',scope='development only, no fold0 scoring, no competition inference/final fit/upload/commit/push; archived rules prohibit external data and astronomy-specific models; all teacher data approved. S3 .8371 team-reported context only.')
    dump(P,p);(R/'PROTOCOL.md').write_text('# Frozen Wave 11 protocol\n\n'+json.dumps(p,indent=2)+'\n')
    (R/'DISTILLATION.md').write_text('# Distillation protocol\n\n'+p['teacher']+'\n\nT=2, alpha=.25. Teacher probabilities temperature-scaled using normalized p^(1/T); KL multiplied by T^2. D1 uses ResGC4 only, D2 averages ResGC4 with nested generic DINOv2/DINOv3 probes. D3 confidence weighting and D5 focus-boundary weighting conditional. Native ResGC4 checkpoints and source verified; D2 is an evaluation reference, not a training teacher because no independently generated inner D2 targets. Old Wave4 teacher memberships are not strict-compatible. Never reuse pooled OOF rows as targets for outer training.\n')
    return p
def candidate_prob(n,d,c='identity'):
    parts=[]
    for f in sorted(d.fold.unique()):
        v=d[d.fold.eq(f)].reset_index(drop=True);q=v[COLS].copy();p=runpath(n,f)/('probabilities.csv' if c=='identity' else c+'.csv');q[PC]=checked(p,v);parts.append(q)
    return pd.concat(parts).set_index('id').loc[d.id,PC].to_numpy(np.float32)
def evaluation(d,a,b,cond='identity'):
    w=draws(d);ma=enrich(score(d,a));mb=enrich(score(d,b));wa,fa=boot(d,a,w);wb,fb=boot(d,b,w);res=dict(base=ma,candidate=mb,delta=mb['weighted_f1']-ma['weighted_f1'],ci95=ci(wb-wa),class_f1_delta_ci95=np.quantile(fb-fa,[.025,.975],axis=0).T.tolist(),**rescue(d,a,b))
    y=d.label.to_numpy();res['prediction_counts']={'base':np.bincount(a.argmax(1),minlength=10).tolist(),'candidate':np.bincount(b.argmax(1),minlength=10).tolist()};res['focus_confusions']={str(i)+'_to_'+str(k):[int(((y==i)&(a.argmax(1)==k)).sum()),int(((y==i)&(b.argmax(1)==k)).sum())] for i,k in [(0,7),(7,0),(6,7),(7,6)]}
    x=external(d,cond,'resgc4_N2');s=external(d,cond,'shared');de=all_d2(d,cond);t=.5*a+.25*x+.25*de
    mixes={'primary':(t,.5*b+.25*x+.25*de),'equal_res':(.5*(a+x),.5*(b+x)),'equal_shared':(.5*(a+s),.5*(b+s)),'add_10':(t,.9*t+.1*b)}
    res['ensembles']={}
    for key,(u,v) in mixes.items():
        mu=enrich(score(d,u));mv=enrich(score(d,v));wu,_=boot(d,u,w);wv,_=boot(d,v,w)
        res['ensembles'][key]=dict(base=mu,candidate=mv,delta=mv['weighted_f1']-mu['weighted_f1'],ci95=ci(wv-wu),fold_delta={str(f):score(d[d.fold.eq(f)],v[d.fold.eq(f)])['weighted_f1']-score(d[d.fold.eq(f)],u[d.fold.eq(f)])['weighted_f1'] for f in sorted(d.fold.unique())},**rescue(d,u,v))
    def corr(p,q):
        u=(p.argmax(1)!=y).astype(float);v=(q.argmax(1)!=y).astype(float);return float(np.corrcoef(u,v)[0,1]) if u.std()>0 and v.std()>0 else None
    res['error_correlation']={k:{'base':corr(a,v),'candidate':corr(b,v)} for k,v in [('resgc4',x),('shared',s),('d2',de)]}
    return res
def compare(n,folds,robust=False):
    d=load_strict();d=d[d.fold.isin(folds)].reset_index(drop=True);a=prior_prob(d,'identity');b=candidate_prob(n,d);z=evaluation(d,a,b);ma=z['base'];mb=z['candidate'];e=z['ensembles']['primary'];r=e['base'];s=e['candidate'];g=G
    gain=e['delta']>=g['primary_gain'] or (z['delta']>=g['standalone_gain'] and e['delta']>=0) or (mb['per_class']['0']['f1-score']-ma['per_class']['0']['f1-score']>=g['class0_gain'] and z['delta']>=-g['standalone_drop'] and e['delta']>=0)
    criteria=dict(gain=gain,standalone=z['delta']>=-g['standalone_drop'],macro=mb['macro_f1']-ma['macro_f1']>=-g['macro_drop'] and s['macro_f1']-r['macro_f1']>=-g['macro_drop'],focus=all(mb['per_class'][str(k)]['f1-score']-ma['per_class'][str(k)]['f1-score']>=-g['focus_f1_drop'] for k in (0,6,7)),minority=all(mb['per_class'][str(k)]['recall']-ma['per_class'][str(k)]['recall']>=-g['recall_drop'] for k in range(10) if ma['per_class'][str(k)]['support']>=15),nll=mb['nll']-ma['nll']<=g['nll_increase'],secondary=all(z['ensembles'][k]['delta']>=-g['secondary_drop'] for k in ('equal_res','equal_shared')))
    conds={}
    if robust:
        for c in j(P)['corruption']:conds[c]=evaluation(d,prior_prob(d,c),candidate_prob(n,d,c),c)
        criteria.update(mixed=conds['mixture_A']['ensembles']['primary']['delta']>=-g['mixed_drop'],blur=conds['blur_1.5']['delta']>=-g['blur_drop'],permutation=conds['perm_RBG']['delta']>=-g['permutation_drop'])
    if len(folds)==4:criteria['confirmation']=sum(e['fold_delta'][str(f)]>=0 for f in (1,3,4))>=2
    out=R/'analysis'/f'{n}_{"-".join(map(str,folds))}{"_robust" if robust else ""}';out.mkdir(parents=True,exist_ok=True);prob_write(out/'probabilities.csv',d,b)
    result=dict(candidate=n,folds=folds,complete_oof=len(folds)==4,robust_complete=robust,clean=z,conditions=conds,criteria={k:bool(v) for k,v in criteria.items()},passed=bool(all(criteria.values())))
    dump(out/'analysis.json',result);print('COMPARE',n,folds,'standalone',z['delta'],'primary',e['delta'],'pass',result['passed'],flush=True);return result
def decision_diagnostics():
    d=load_strict();a=prior_prob(d,'identity');out=R/'decision';out.mkdir(exist_ok=True);results={}
    for n in ['T1.5','prior015','focus_prior015']:
        b=np.zeros_like(a)
        for f in (1,2,3,4):
            t=d[d.fold.ne(f)];mask=d.fold.eq(f).to_numpy();p=a[mask];freq=np.bincount(t.label,minlength=10).astype(float)+1;freq/=freq.sum()
            if n=='T1.5':q=np.power(np.clip(p,1e-12,1),1/1.5);q/=q.sum(1,keepdims=True)
            elif n=='prior015':q=p*freq[None,:]**(-.15);q/=q.sum(1,keepdims=True)
            else:
                q=p.copy();ix=[0,6,7];mass=p[:,ix].sum(1,keepdims=True);s=p[:,ix]*freq[ix]**(-.15);q[:,ix]=mass*s/np.maximum(s.sum(1,keepdims=True),1e-12)
            b[mask]=q
        assert np.allclose(b.sum(1),1,atol=1e-5);prob_write(out/f'{n}.csv',d,b);results[n]=evaluation(d,a,b)
    dump(out/'results.json',dict(results=results,scope='pre-fixed parameter-free sensitivity diagnostics using outer train priors only; not fitted HP6 decision parameters, not promoted. True nested HP6 logits unavailable. No selection or tuning on pooled validation.'))
def publish(tag,paths):
    p=R/'milestones'/f'{tag}.json'
    if p.exists():return
    names=set()
    for x in paths:
        x=Path(x)
        if x.is_dir():names.update(str(y.relative_to(R)) for y in x.rglob('*') if y.is_file() and y.name not in ('last.pt',))
        elif x.exists():
            if x.name in ('REPORT.md','summary.csv','results.json','EXPERIMENT_REGISTRY.json','hardware_benchmarks.csv'):
                q=R/'snapshots'/tag/x.name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(x,q);names.add(str(q.relative_to(R)))
            else:names.add(str(x.relative_to(R)))
    dump(p,dict(tag=tag,strict_sha256=sha(STRICT),files={n:sha(R/n) for n in sorted(names)}));print('MILESTONE',tag,len(names),flush=True)
def child(tag,script,*args):
    p=R/'logs'/f'{tag}_{time.time_ns()}.log';p.parent.mkdir(exist_ok=True);reg(tag,'running',command=[script,*args],log=str(p.relative_to(R)));status('running',task=tag,args=list(args))
    with p.open('x') as f:x=subprocess.run([sys.executable,'-u',str(ROOT/'src'/script),*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if x.returncode:
        t=p.read_text()[-4000:];cls=classify(t,x.returncode);reg(tag,'failed',exit_code=x.returncode,failure_class=cls,log=str(p.relative_to(R)),tail=t);print('FAIL',tag,cls,t[-1600:],flush=True)
        # Amendment 01: only reproducible scientific/provenance failures keep the original
        # "record and continue" semantics; every runtime failure stops for supervised retry.
        if 'BUDGET_STOP' in t or cls!='SCIENTIFIC':raise RuntimeError(f'BUDGET_STOP: {tag} class={cls}')
        return False
    reg(tag,'complete',log=str(p.relative_to(R)));return True
def bench(n,f):
    return child(f'bench_{n}_{f}','hp_wave11_spatial.py' if n.startswith('E') else 'hp_wave11_train.py','bench',n,str(f))
def fit(n,f):
    if (runpath(n,f)/'metrics.json').exists():return True
    return child(f'fit_{n}_{f}','hp_wave11_spatial.py','fit',str(f),n) if n.startswith('E') else child(f'fit_{n}_{f}','hp_wave11_train.py','fit',n,str(f))
def report(final=False,error=None):
    rows=[];costs=[]
    for p in sorted(R.glob('analysis/*/analysis.json')):
        a=j(p);c=a['clean'];e=c['ensembles']['primary'];rows.append(dict(candidate=a['candidate'],folds=a['folds'],complete_oof=a['complete_oof'],robust_complete=a['robust_complete'],clean=c['candidate']['weighted_f1'],macro=c['candidate']['macro_f1'],nll=c['candidate']['nll'],class0=c['candidate']['per_class']['0']['f1-score'],class6=c['candidate']['per_class']['6']['f1-score'],class7=c['candidate']['per_class']['7']['f1-score'],standalone_delta=c['delta'],primary=e['candidate']['weighted_f1'],primary_delta=e['delta'],primary_ci95=e['ci95'],passed=a['passed'],failed=[k for k,v in a['criteria'].items() if not v]))
    for p in sorted(R.glob('train/*/*/metrics.json')):
        a=j(p);costs.append(dict(run=str(p.parent.relative_to(R)),seconds=a['seconds'],exposures=a['exposures'],updates=a['updates'],peak_reserved=a['peak_reserved'],peak_temp=a['peak_temp']))
    pd.DataFrame(rows).to_csv(R/'summary.csv',index=False);pd.DataFrame(costs).to_csv(R/'hardware_benchmarks.csv',index=False);prom=[a for a in rows if a['complete_oof'] and a['robust_complete'] and a['passed']]
    dump(R/'results.json',dict(final=final,error=error,rows=rows,promoted=prom,reference=j(R/'audit.json')['reference_scores']))
    a=j(R/'audit.json');text=['# HP Wave 11 — data-centric learning and robust objectives',f'State: {"bounded programme finished" if final else "in progress"}; blocker: {error or "none"}','## Data audit',json.dumps({k:a[k] for k in ['archive_n','approved_final_metadata','new_approved','review_candidates','disagreement_counts','high_confidence_hp6_errors','reference_scores']},indent=2),'No approved independent recovery; A1–A3 unavailable. Seven borderline and 18 previously identified strict cases plus 56 diagnostic cases are in blinded review sheets. Archive label metadata only for fold0; no locked pixels or scores. OOF disagreement is not a label verdict.','## Teachers and nested difficulty','Original ResGC4 checkpoints checked against exact outer fold memberships; own-validation replay is a mandatory qualification before in-sample student training targets are produced. Not nested ResGC4; true nested grouped generic probes for difficulty and hetero KD. Dell D2 used only as fixed comparison. CE plus conservative T=2 KL; no test pseudo labels. C5 previously rejected targeted conditional CE not repeated.','## Results',pd.DataFrame(rows).to_string(index=False) if rows else 'No completed candidate yet.','## Costs',pd.DataFrame(costs).to_string(index=False) if costs else 'No completed fit.','## Registry',json.dumps(j(REG) if REG.exists() else {},indent=2),'## Conclusions',f'Promoted complete strict OOF and robust candidates: {[x["candidate"] for x in prom]}. Preserve HP6 if no promotion. No claim of a performance ceiling from negative single-fold screens. Label ambiguity requires independent human review. Fixed decision diagnostics are sensitivity checks, not learned calibrated decision rules. Full patch attention uses 256 tokens in RAM only, and backbone adaptation conditional on a positive gate. No final fitting authorized.','## Reproduction','uv run --locked --no-sync python -u src/hp_wave11_controller.py --hours 12. Source snapshots, protocol, checkpoints, membership, hashes and per-fold histories retained. Resume deadline remains original frozen timestamp.']
    (R/'REPORT.md').write_text('\n\n'.join(text)+'\n')
def screen(n,f=2):
    if not n.startswith('E'):
        if not child('qual_'+n,'hp_wave11_train.py','qual',n,str(f)):return None
        q=j(R/'qualification'/n/f'fold{f}'/'metrics.json')
        if not q['qualified']:reg('screen_'+n,'skipped_qualification_or_budget',qualification=q);return None
    if not fit(n,f):return None
    a=compare(n,[f]);reg('screen_'+n,'clean_pass' if a['passed'] else 'screen_rejected',criteria=a['criteria']);report();publish('screen_'+n,[runpath(n,f),R/'analysis'/f'{n}_{f}',R/'REPORT.md',R/'summary.csv',REG])
    if not a['passed']:return None
    if not bench(n,f):return None
    a=compare(n,[f],True);reg('screen_'+n,'robust_pass' if a['passed'] else 'robust_rejected',criteria=a['criteria']);report();publish('robust_'+n,[runpath(n,f),R/'analysis'/f'{n}_{f}_robust',R/'REPORT.md',REG]);return a if a['passed'] else None
def confirm(n):
    fs=[2];cost=j(runpath(n,2)/'metrics.json')['seconds']+900+(400 if n.startswith('E') else 0)
    for f in (1,3,4):
        if not room(cost):reg('confirm_'+n,'incomplete_budget',folds=fs);return False
        if not fit(n,f) or not bench(n,f):reg('confirm_'+n,'incomplete_failure',folds=fs);return False
        fs.append(f);a=compare(n,sorted(fs),True);report();publish(f'confirm_{n}_{f}',[runpath(n,f),R/'analysis'/f'{n}_{"-".join(map(str,sorted(fs)))}_robust',R/'REPORT.md'])
        if f==1:
            single=compare(n,[1],True);e=single['clean']['ensembles']['primary']['delta']
            if not a['passed'] or (e<0 and single['clean']['delta']<=0):reg('confirm_'+n,'independent_fold_rejected',criteria=a['criteria'],fold1_primary_delta=e);return False
    a=compare(n,[1,2,3,4],True);reg('confirm_'+n,'confirmed' if a['passed'] else 'confirmation_rejected',criteria=a['criteria']);report();publish('oof_'+n,[R/'analysis'/f'{n}_1-2-3-4_robust',R/'REPORT.md',R/'results.json']);return a['passed']
def controller(hours):
    with (R/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);error=None
        try:
            status('audit')
            if not (R/'audit.json').exists():audit()
            protocol(hours);qualify_cpu()
            for n in SRC:shutil.copyfile(ROOT/'src'/n,R/n)
            shutil.copyfile(STRICT,R/'strict_development.csv');(R/'reproduce.md').write_text('uv run --locked --no-sync python -u src/hp_wave11_controller.py --hours 12\nResume existing strict protocol; reconstruct fresh runs in separate root. No external data/final/test.\n')
            reg('A1_A2_A3','not_executed',reason='no additional independently approved labels');reg('C5','not_executed',reason=OBJ['C5']);reg('D4','deferred',reason=OBJ['D4']);reg('D2_native_teacher','not_executed',reason='no nested D2 training targets; archived D2 used only for evaluation')
            decision_diagnostics();report();publish('00_audit_protocol',[P,R/'PROTOCOL.md',R/'DATA_RECOVERY.md',R/'LABEL_AMBIGUITY.md',R/'DISTILLATION.md',R/'audit.json',R/'archive_eligibility.csv',R/'excluded_by_class.csv',R/'development_exclusions_by_class.csv',R/'review_candidates.csv',R/'review',R/'disagreement_by_class.csv',R/'oof_disagreements_diagnostic_only.csv',R/'strict_development.csv',R/'qualification/loss_unit.json',R/'decision',R/'reproduce.md',*[R/n for n in SRC],*[R/f'A0_fold{f}.csv' for f in (1,2,3,4)]])
            # Explicit teacher preparation; a failed teacher does not block robust loss.
            teacher_ok=child('teacher_fold2','hp_wave11_train.py','teacher','D1','2')
            if teacher_ok:publish('01_teacher',[R/'teachers/fold2',R/'DISTILLATION.md'])
            passing=[]
            # Run spatial cheap screen early after the first KD and weighting arms; ensure
            # remaining architectural hypothesis is addressed within the budget.
            queue=['D1','D2','B1','C1','C2','C3','C4','B4']
            for n in queue:
                if n.startswith('D') and not teacher_ok:reg('screen_'+n,'skipped_teacher_provenance');continue
                if not room(3300):reg('screen_'+n,'skipped_budget');continue
                try:
                    a=screen(n)
                    if a:passing.append(a)
                except RuntimeError as e:
                    if 'BUDGET_STOP' in str(e):raise
                    reg('screen_'+n,'analysis_failure',error=repr(e))
                except Exception as e:reg('screen_'+n,'analysis_failure',error=repr(e))
                # Prioritize immediate independent confirmation of best passing arm over many screens.
                if passing and not any(k.startswith('confirm_') for k in j(REG)):
                    best=max(passing,key=lambda x:x['clean']['ensembles']['primary']['delta']);confirm(best['candidate'])
                # At midpoint, full-token cheap screen on fresh fold2, no new disk token bank.
                if n=='B1' and room(1800):
                    if child('full_patch_screen','hp_wave11_spatial.py','fit','2','E0','E1','E2','E3'):
                        for sp in ('E0','E1','E2','E3'):
                            a=compare(sp,[2]);reg('screen_'+sp,'clean_pass' if a['passed'] else 'screen_rejected',criteria=a['criteria'])
                            if sp!='E0' and a['passed'] and bench(sp,2):
                                a=compare(sp,[2],True)
                                if a['passed']:passing.append(a)
                        report();publish('02_full_patch_screen',[R/'spatial/fold2',*[runpath(sp,2) for sp in ('E0','E1','E2','E3')],R/'analysis',R/'REPORT.md'])
            # Conditional methods never run on unsupported hypothesis.
            passnames={a['candidate'] for a in passing}
            cond=(['D3','D5'] if passnames&{'D1','D2'} else [])+(['B2','B3'] if passnames&{'B1','B4'} else [])
            for n in cond:
                if not room(3300):reg('screen_'+n,'skipped_budget');continue
                a=screen(n)
                if a:passing.append(a)
            for n in ('D3','D5','B2','B3'):
                if n not in cond:reg('screen_'+n,'not_executed',reason='parent intervention did not pass')
            for a in sorted(passing,key=lambda x:x['clean']['ensembles']['primary']['delta'],reverse=True):
                n=a['candidate'];registry=j(REG)
                if 'confirm_'+n in registry:continue
                # At most one further confirmation per architecture family, not an arbitrary search.
                if any(k.startswith('confirm_') and (k.split('_',1)[1].startswith('E')==n.startswith('E')) for k in registry):continue
                if room(3600):confirm(n)
            reg('combined','deferred',reason='no automatic combination unless at least two independent confirmed interventions; distinct follow-up protocol required')
            reg('spatial_adaptation','deferred',reason='only consider if frozen full-token candidate independently confirmed; no repeated Wave10 adaptation search')
        except Exception as e:
            error=repr(e);traceback.print_exc();dump(R/'failure.json',dict(error=error,traceback=traceback.format_exc()))
        report(True,error)
        paths=[p for p in R.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS','status.json','controller.lock','last.pt') and 'external' not in p.relative_to(R).parts and 'logs' not in p.relative_to(R).parts]
        (R/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(R)}\n' for p in sorted(paths)))
        publish('99_final',[R/'REPORT.md',R/'summary.csv',R/'hardware_benchmarks.csv',R/'results.json',REG,R/'SHA256SUMS',R/'failure.json',R/'analysis'])
        status('complete' if error is None else 'bounded_stop',error=error);print('WAVE11 FINISHED',error,flush=True)
TERMINAL_SCREEN={'screen_rejected','robust_rejected','skipped_qualification_or_budget','analysis_failure','not_executed'}
def resume_controller():
    """Amendment-01 continuation of the frozen queue. Completed evidence is reused."""
    with (R/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);error=None
        try:
            status('resume_audit');protocol_amended();qualify_cpu();assert (R/'audit.json').exists()
            q=R/'amendment_01_sources';q.mkdir(exist_ok=True)
            for n in AMEND_SRC:shutil.copyfile(ROOT/'src'/n,q/n)
            (R/'reproduce.md').write_text('Original: uv run --locked --no-sync python -u src/hp_wave11_controller.py --hours 12 (frozen sources in this folder).\nAmendment 01 continuation: uv run --locked --no-sync python -u src/hp_wave11_controller.py --resume (sources in amendment_01_sources/, sealed in protocol_amendment_01.json); normally launched by src/hp_campaign_supervisor.py.\nNo external data/final/test.\n')
            publish('amendment_01',[AMEND,R/'PROTOCOL_AMENDMENT_01.md',q,R/'reproduce.md'])
            passing=[]
            def screened(n):
                r=j(REG).get('screen_'+n,{}).get('state')
                if r=='robust_pass':passing.append(j(R/'analysis'/f'{n}_2_robust'/'analysis.json'));return True
                return r in TERMINAL_SCREEN
            for n in ['D1','D2','B1','C1','C2','C3','C4','B4']:
                if screened(n):continue
                try:
                    a=screen(n)
                    if a:passing.append(a)
                except RuntimeError as e:
                    if 'BUDGET_STOP' in str(e):raise
                    reg('screen_'+n,'analysis_failure',error=repr(e))
                except AssertionError as e:reg('screen_'+n,'analysis_failure',error=repr(e))
            names={a['candidate'] for a in passing}
            cond=(['D3','D5'] if names&{'D1','D2'} else [])+(['B2','B3'] if names&{'B1','B4'} else [])
            for n in cond:
                if screened(n):continue
                a=screen(n)
                if a:passing.append(a)
            for n in ('D3','D5','B2','B3'):
                if n not in cond:reg('screen_'+n,'not_executed',reason='parent intervention did not pass the unchanged fold-2 gate')
            for a in sorted(passing,key=lambda x:x['clean']['ensembles']['primary']['delta'],reverse=True):
                n=a['candidate'];s0=j(REG).get('confirm_'+n,{}).get('state')
                if s0 in ('confirmed','confirmation_rejected','independent_fold_rejected'):continue
                confirm(n)
            conf=[k[8:] for k,v in j(REG).items() if k.startswith('confirm_') and v['state']=='confirmed']
            reg('combined','deferred',reason='requires >=2 independently confirmed interventions and a distinct follow-up protocol',confirmed=conf)
            reg('spatial_adaptation','deferred',reason='only consider if frozen full-token candidate independently confirmed; no repeated Wave10 adaptation search')
            reg('GCE_C1','retained_comparator',reason='C1 failed the unchanged confirmation gate (pooled OOF standalone .817770, triple .833869); retained as scarcity-study comparator, not promoted')
        except Exception as e:
            error=repr(e);traceback.print_exc();dump(R/'failure.json',dict(error=error,traceback=traceback.format_exc(),amendment='01'))
        report(error is None,error)
        paths=[p for p in R.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS','status.json','controller.lock','last.pt') and not p.name.endswith('.tmp') and 'external' not in p.relative_to(R).parts and 'logs' not in p.relative_to(R).parts]
        (R/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(R)}\n' for p in sorted(paths)))
        if error is None:publish('99_final_amendment01',[R/'REPORT.md',R/'summary.csv',R/'hardware_benchmarks.csv',R/'results.json',REG,R/'SHA256SUMS',R/'analysis'])
        status('complete' if error is None else 'bounded_stop',error=error,amendment='01');print('WAVE11 FINISHED',error,flush=True)
        return error
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--hours',type=float,default=12);ap.add_argument('--resume',action='store_true');ap.add_argument('--seal-amendment',action='store_true');a=ap.parse_args();torch.set_num_threads(4)
    if a.seal_amendment:print(json.dumps(seal_amendment()['sources'],indent=1))
    elif a.resume:sys.exit(0 if resume_controller() is None else 75)
    else:controller(a.hours)
