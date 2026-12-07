"""Bounded restartable Wave9 queue; development only. All outputs off Git."""
import csv,fcntl,json,math,os,platform,shutil,subprocess,sys,time,traceback
from pathlib import Path
from datetime import datetime
import numpy as np,pandas as pd
from engine import (O,ROOT,C,PROTO,CONDS,ALL,PC,COLS,strict,read,atomic,sha,require,metrics,summarize,source_hashes)
START=time.time();DEADLINE=datetime.fromisoformat(C['deadline']).timestamp()
REG=O/'experiment_registry.json';DEC=O/'decision_log.jsonl'
def event(stage,**kw):
 r=dict(time=datetime.now().astimezone().isoformat(),stage=stage,**kw)
 with DEC.open('a') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
 print(r,flush=True)
def status(stage,**kw):
 atomic(O/'status.json',dict(stage=stage,updated=datetime.now().astimezone().isoformat(),deadline=C['deadline'],**kw))
def getreg():return read(REG) if REG.exists() else {}
def record(name,**kw):
 r=getreg();r[name]=dict(r.get(name,{}),**kw);atomic(REG,r)
def valid(name):
 p=O/'runs'/name
 if not (p/'completion.json').is_file():return False
 r=read(p/'completion.json');c=read(p/'config.json');return r['status']=='complete' and c['strict_sha256']==C['strict_sha256'] and c['protocol_sha256']==sha(PROTO) and c['source_hashes']==source_hashes() and (O/'cache/complete.json').exists() and c['cache_metadata_sha256']==sha(O/'cache/complete.json') and all(sha(p/f)==h for f,h in r['files'].items())
def remaining():return DEADLINE-time.time()-C['reserve_seconds']
def execute(name,args,max_seconds):
 if remaining()<60:
  record(name,status='skipped',reason='deadline reserve');return False
 log=O/'logs'/f'{name}-{time.time_ns()}.log'
 status('running',experiment=name,log=str(log.relative_to(O)))
 record(name,status='running',started=datetime.now().astimezone().isoformat(),log=str(log.relative_to(O)),command=args)
 t=time.time()
 try:
  with log.open('w') as f:
   r=subprocess.run([sys.executable,str(Path(__file__).with_name('engine.py')),*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=max(1,min(max_seconds,remaining())))
  code=r.returncode
 except subprocess.TimeoutExpired:code=124
 except Exception:code=125;event('launch_error',experiment=name,traceback=traceback.format_exc())
 record(name,status='complete' if code==0 else 'failed',exit_code=code,seconds=time.time()-t,log=str(log.relative_to(O)))
 event('execution',experiment=name,exit_code=code,seconds=time.time()-t)
 return code==0
def run(arm,fold,seed):
 name=f'{arm}_fold{fold}_seed{seed}'
 if valid(name):
  record(name,status='complete',reused=True);return True
 p=O/'runs'/name
 if (p/'completion.json').exists():
  record(name,status='failed',reason='invalid completed artifact; never overwrite');return False
 for attempt in range(2):
  if execute(name,['train','--arm',arm,'--fold',str(fold),'--seed',str(seed)],C['max_run_seconds']):
   if valid(name):return True
   record(name,status='failed',reason='missing/invalid completion manifest')
  if remaining()<C['max_run_seconds'] or attempt==1:break
  event('bounded_retry',experiment=name,reason='resume last atomic epoch if present')
 return False
def pair(a,b,fold,seed):return run(a,fold,seed) and run(b,fold,seed)
def pooled(arm,folds,seed):
 d,_=strict();d=d[d.fold.isin(folds)].reset_index(drop=True);ps={}
 for k in ALL:
  parts=[]
  for f in folds:
   name=f'{arm}_fold{f}_seed{seed}';require(valid(name),'invalid run '+name)
   p=O/'runs'/name;x=pd.read_csv(p/f'{k}.csv');v=d[d.fold==f]
   require(x[COLS].reset_index(drop=True).equals(v[COLS].reset_index(drop=True)),'row contract')
   parts.append(x)
  x=pd.concat(parts).set_index('id').loc[d.id].reset_index()
  require(x[COLS].equals(d[COLS]),'pool rows');ps[k]=x[PC].to_numpy()
 return d,ps
def boot(d,a,b):
 # Paired fold-stratified multinomial source-family resampling. Confusion matrices
 # are sufficient statistics for weighted and explicit ten-class macro F1.
 y=d.label.to_numpy();reps=C['bootstrap']['reps'];rng=np.random.default_rng(C['bootstrap']['seed']);v=np.zeros((2,reps,10,10),np.float64)
 for f in sorted(d.fold.unique()):
  ii=np.flatnonzero(d.fold.to_numpy()==f);g=pd.factorize(d.group.iloc[ii])[0];n=g.max()+1
  draw=rng.multinomial(n,np.full(n,1/n),size=reps).astype(np.float32)
  for j,p in enumerate((a,b)):
   z=np.zeros((n,100),np.float32);np.add.at(z,(g,y[ii]*10+p[ii].argmax(1)),1);v[j]+=(draw@z).reshape(reps,10,10)
 tp=np.diagonal(v,axis1=2,axis2=3);su=v.sum(3);den=su+v.sum(2)
 ff=np.divide(2*tp,den,out=np.zeros_like(tp),where=den>0);w=(ff*su).sum(2)/su.sum(2);m=ff.mean(2)
 return dict(weighted_ci95=np.quantile(w[1]-w[0],[.025,.975]).tolist(),macro_ci95=np.quantile(m[1]-m[0],[.025,.975]).tolist())
def comparison_inputs(a,b,folds,seed):
 names=[f'{arm}_fold{f}_seed{seed}' for arm in (a,b) for f in folds]
 require(all(valid(n) for n in names),'invalid comparison inputs')
 return dict(protocol_sha256=sha(PROTO),cache_metadata_sha256=sha(O/'cache/complete.json'),runs={n:sha(O/'runs'/n/'completion.json') for n in names})
def comparison_valid(q):
 try:return q['inputs']==comparison_inputs(q['baseline'],q['candidate'],q['folds'],q['seed'])
 except Exception:return False
def compare(a,b,folds,seed,tag,gate):
 inputs=comparison_inputs(a,b,folds,seed);dest=O/'metrics'/f'{tag}.json'
 if dest.exists():
  old=read(dest)
  if comparison_valid(old) and old['gate']==gate:return old['passed']
  dest.rename(dest.with_name(dest.stem+f'.invalid-{time.time_ns()}.json'))
 d,p=pooled(a,folds,seed);_,q=pooled(b,folds,seed);ma=summarize(d,p);mb=summarize(d,q)
 dc=mb['clean_d4']['weighted_f1']-ma['clean_d4']['weighted_f1'];dm=mb['clean_d4']['macro_f1']-ma['clean_d4']['macro_f1'];dr=mb['mixture_A']['weighted_f1']-ma['mixture_A']['weighted_f1']
 recalls=np.array(mb['clean_d4']['recall'])-np.array(ma['clean_d4']['recall']);support=np.array(ma['clean_d4']['support']);minor=(support<np.median(support))&(support>=gate['minority_min_support'])
 per=[]
 for f in folds:
  i=d.fold.eq(f).to_numpy();per.append(dict(fold=f,baseline_clean=metrics(d.label[i],p['clean_d4'][i])['weighted_f1'],candidate_clean=metrics(d.label[i],q['clean_d4'][i])['weighted_f1'],mixed_delta=metrics(d.label[i],q['mixture_A'][i])['weighted_f1']-metrics(d.label[i],p['mixture_A'][i])['weighted_f1']))
 passed=bool(dr>=gate['mixed_gain'] and dc>=-gate['clean_drop'] and dm>=-gate['macro_drop'] and (recalls[minor]>=-gate['minority_recall_drop']).all() and sum(r['mixed_delta']>0 for r in per)>=gate.get('positive_mixed_folds',1))
 result=dict(inputs=inputs,baseline=a,candidate=b,seed=seed,folds=folds,n=len(d),groups=int(d.group.nunique()),baseline_metrics=ma,candidate_metrics=mb,clean_delta=dc,macro_delta=dm,mixed_delta=dr,clean_ci=boot(d,p['clean_d4'],q['clean_d4']),mixed_ci=boot(d,p['mixture_A'],q['mixture_A']),per_fold=per,recall_delta=recalls.tolist(),minority_guard_classes=np.flatnonzero(minor).tolist(),gate=gate,passed=passed,interpretation='nominal conditional paired group intervals; screen not proof of equivalence')
 atomic(O/'metrics'/f'{tag}.json',result)
 for name,ps in ((a,p),(b,q)):
  out=O/'predictions'/f'{tag}_{name}';out.mkdir(exist_ok=True)
  for k,pr in ps.items():
   x=d[COLS].copy();x[PC]=pr;x.to_csv(out/f'{k}.csv',index=False)
 event('decision',comparison=tag,passed=passed,clean_delta=dc,macro_delta=dm,mixed_delta=dr,mixed_ci=result['mixed_ci']['weighted_ci95'])
 return passed
def bundle(p):
 m=read(p/'transfer_manifest.json');r=read(p/'receipt.json')
 require(len(m)==r['verified_files'],'receipt count')
 for f,h in m.items():require(sha(p/f)==h,'transfer '+f)
 return m
def align_membership(path,d,x58=False):
 a=pd.read_csv(path).sort_values('id').reset_index(drop=True)
 if x58:require('safety_guard' in a,'X58 safety groups');a['group']=a.safety_guard
 require(a[COLS].equals(d[COLS].reset_index(drop=True)),'membership mismatch '+str(path))
def compatible():
 # Only completed received artifacts. No live polling or historical filtered OOF.
 d,_=strict();main=ROOT.with_name(ROOT.name.removesuffix('-dell-modern-cnn-hybrid'))
 hp=main/'outputs/runs/hp';x58=main/'outputs/runs/x58';r={'scope':'strict compatible, no historical restricted predictions','strict_sha256':C['strict_sha256'],'members':{},'limitations':[]}
 for member,root,pattern in [('hp',hp,'received_wave5*'),('x58',x58,'received_wave4*')]:
  parts={}
  for b in sorted(root.glob(pattern)):
   if not (b/'receipt.json').is_file() or not (b/'transfer_manifest.json').is_file():continue
   configs=[]
   for p in b.rglob('config.json'):
    try:c=read(p)
    except Exception:continue
    if member=='hp' and c.get('experiment')=='hp4_control' and c.get('strict_manifest_sha256')==C['strict_sha256'] and c.get('no_validation_selection') and c.get('seed')==42 and c.get('epochs')==20:configs.append((p,c))
    if member=='x58' and c.get('id','').startswith('baseline_seed43_fold') and c.get('seed')==43 and c.get('epochs')==80 and c.get('checkpoint_selection')=='fixed epoch80':configs.append((p,c))
   if not configs:continue
   try:
    mf=bundle(b)
    if member=='x58':
     sm=b/'strict_manifest.csv';require(sm.is_file(),'missing strict manifest');align_membership(sm,d,True)
    for p,c in configs:
     f=int(c.get('fold',c.get('validation_fold')));tr=d[d.fold!=f].reset_index(drop=True);va=d[d.fold==f].reset_index(drop=True)
     q=p.parent
     align_membership(q/'training_membership.csv',tr,member=='x58');align_membership(q/'evaluation_membership.csv',va,member=='x58')
     if member=='hp':
      cp=q/'final.pt';met=read(q/'metrics.json');pr=q/'probabilities.csv'
     else:
      cp=q/'last.pt';met=read(q/'metadata.json');pr=q/'ordinary.csv'
     require(sha(cp)==met['checkpoint_sha256'],'checkpoint hash')
     a=pd.read_csv(pr).sort_values('id').reset_index(drop=True)
     if member=='x58':a['group']=a.safety_guard
     require(a[COLS].equals(va[COLS]) and list(c.get('class_order',list(range(10))))==list(range(10)),'probability scope')
     require([k for k in a.columns if k in PC]==PC,'class column order');metrics(va.label,a[PC].to_numpy())
     parts[f]=(a[COLS+PC],dict(bundle=b.name,config_sha256=sha(p),checkpoint_sha256=sha(cp),probabilities_sha256=sha(pr)))
   except Exception as e:r['limitations'].append(f'{member}/{b.name}: {e}')
  r['members'][member]={str(f):p[1] for f,p in parts.items()}
  if member=='hp':hp_parts=parts
  else:x_parts=parts
 # A fold-specific diagnostic is allowed, clearly not pooled OOF.
 common=sorted(set(hp_parts)&set(x_parts));rows=[];pooled_members=[]
 for f in common:
  if not valid(f'none_fold{f}_seed42') or not valid(f'perm_fold{f}_seed42'):continue
  dd,base=pooled('none',[f],42);_,perm=pooled('perm',[f],42);h=hp_parts[f][0][PC].to_numpy();x=x_parts[f][0][PC].to_numpy();y=dd.label.to_numpy()
  pooled_members.append((dd,h,x,base['clean_d4'],perm['clean_d4']))
  for name,p in [('hp',h),('x58',x),('hp_x58',.5*h+.5*x),('triple_base',.5*h+.25*x+.25*base['clean_d4']),('triple_perm',.5*h+.25*x+.25*perm['clean_d4']),('established_base',.6*h+.2*x+.2*base['clean_d4']),('established_perm',.6*h+.2*x+.2*perm['clean_d4'])]:
   q=p.argmax(1);hpbad=h.argmax(1)!=y;xbad=x.argmax(1)!=y;bad=q!=y
   rows.append(dict(fold=f,name=name,metrics=metrics(y,p),hp_errors_corrected=int(sum(hpbad&~bad)),hp_correct_harmed=int(sum(~hpbad&bad)),x58_errors_corrected=int(sum(xbad&~bad)),shared_errors=int(sum(hpbad&xbad&bad)),hp_error_correlation=float(np.corrcoef(hpbad,bad)[0,1]) if np.std(hpbad)*np.std(bad)>0 else None,x58_error_correlation=float(np.corrcoef(xbad,bad)[0,1]) if np.std(xbad)*np.std(bad)>0 else None))
  r.setdefault('paired',{})[str(f)]=boot(dd,.5*h+.25*x+.25*base['clean_d4'],.5*h+.25*x+.25*perm['clean_d4'])
 r['fold_diagnostics']=rows
 if len(pooled_members)==4:
  frame=pd.concat([v[0] for v in pooled_members],ignore_index=True)
  h,x,base,perm=[np.concatenate([v[j] for v in pooled_members]) for j in (1,2,3,4)]
  r['pooled_diagnostics']={k:metrics(frame.label,p) for k,p in {'hp':h,'x58':x,'hp_x58':.5*h+.5*x,'triple_base':.5*h+.25*x+.25*base,'triple_perm':.5*h+.25*x+.25*perm,'established_base':.6*h+.2*x+.2*base,'established_perm':.6*h+.2*x+.2*perm}.items()}
  r['pooled_paired']=boot(frame,.5*h+.25*x+.25*base,.5*h+.25*x+.25*perm)
 if len(common)<4 or len(pooled_members)<4:r['limitations'].append('complete compatible HP/X58 OOF unavailable; do not claim pooled ensemble')
 r['limitations'].append('corrupted ensembles deferred unless same corruption and view semantics are supplied by each member; never combine clean and corrupted predictions')
 atomic(O/'metrics/integration.json',r);return r
def seed_summary():
 results={}
 for arm in ('none','perm'):
  seeds=[s for s in (42,43,44) if all(valid(f'{a}_fold{f}_seed{s}') for a in ('none','perm') for f in (1,2,3,4))]
  if len(seeds)<2:continue
  d,first=pooled(arm,[1,2,3,4],seeds[0]);ps=[first]+[pooled(arm,[1,2,3,4],s)[1] for s in seeds[1:]]
  scores={str(s):summarize(d,p) for s,p in zip(seeds,ps)};avg={k:np.mean([p[k] for p in ps],axis=0) for k in ALL}
  scores['equal_seed_mean']=summarize(d,avg)
  scores['clean_seed_sd']=float(np.std([scores[str(s)]['clean_d4']['weighted_f1'] for s in seeds],ddof=1))
  scores['agreement']={f'{a}_{b}':float(np.mean(ps[i]['clean_d4'].argmax(1)==ps[j]['clean_d4'].argmax(1))) for i,a in enumerate(seeds) for j,b in enumerate(seeds) if i<j}
  results[arm]=scores
  out=O/'predictions'/f'{arm}_complete_seed_mean';out.mkdir(exist_ok=True)
  for k,p in avg.items():
   a=d[COLS].copy();a[PC]=p;a.to_csv(out/f'{k}.csv',index=False)
 atomic(O/'metrics/seed_summary.json',results)
def report():
 reg=getreg();rows=[]
 for p in sorted((O/'runs').glob('*/completion.json')):
  if not valid(p.parent.name):continue
  c=read(p.parent/'config.json');m=read(p.parent/'metrics.json');r=read(p)
  rows.append(dict(run=p.parent.name,arm=c['arm'],seed=c['seed'],fold=c['fold'],clean=m['clean_d4']['weighted_f1'],macro=m['clean_d4']['macro_f1'],mixed=m['mixture_A']['weighted_f1'],perm_mean=m['permutation_mean_f1'],perm_pooled=m['permutation_pooled']['weighted_f1'],blur=m['blur_1.5']['weighted_f1'],nll=m['clean_d4']['nll'],ece=m['clean_d4']['ece15'],brier=m['clean_d4']['brier'],seconds=r['training_seconds'],peak_xpu_mib=r['peak_xpu_mib'],updates=r['updates'],exposure=r['view_exposure'],checkpoint=str(p.parent/'final.pt')))
 pd.DataFrame(rows).to_csv(O/'metrics/aggregate.csv',index=False);atomic(O/'metrics/aggregate.json',rows)
 dec=[]
 for p in sorted((O/'metrics').glob('*.json')):
  a=read(p)
  if isinstance(a,dict) and 'passed' in a and comparison_valid(a):dec.append(dict(comparison=p.stem,passed=a['passed'],folds=a['folds'],seed=a['seed'],clean=a['clean_delta'],macro=a['macro_delta'],mixed=a['mixed_delta'],clean_ci=a['clean_ci']['weighted_ci95'],mixed_ci=a['mixed_ci']['weighted_ci95'],minority_classes=a['minority_guard_classes'],recall_delta=a['recall_delta'],per_fold=a['per_fold']))
 integ=read(O/'metrics/integration.json') if (O/'metrics/integration.json').exists() else {}
 protected=read(O/'protocols/protected_sha256.json');bad=[p for p,h in protected.items() if not Path(p).is_file() or sha(p)!=h]
 cache_checked=0;cache_bad=[]
 if (O/'cache/complete.json').exists():
  cm=read(O/'cache/complete.json')
  for k,h in cm['conditions'].items():
   if time.time()>DEADLINE-120:cache_bad.append('deadline prevented complete cache rehash');break
   m=O/'cache'/k/'metadata.json'
   if sha(m)!=h or sha(m.parent/'prefix.npy')!=read(m)['sha256']:cache_bad.append(k)
   cache_checked+=1
 atomic(O/'reports/integrity.json',dict(checked=len(protected),mismatches=bad,cache_checked=cache_checked,cache_mismatches=cache_bad))
 bad+=cache_bad
 counts={k:sum(v.get('status')==k for v in reg.values()) for k in ('complete','failed','skipped','running')}
 promoted=not bad and next((r['passed'] for r in dec if r['comparison']=='primary_oof'),False)
 recipe='Propose strict identity EfficientNet with p=.5 uniform nonidentity RGB permutations for team review' if promoted else 'Retain existing Dell recipe; strict evidence has not passed the full promotion gate'
 report_text=f'''# Dell Wave 9 — overnight robustness report

## Executive summary and execution
Elapsed controller time: {(time.time()-START)/3600:.3f} h. Completed training runs: {len(rows)}. Queue counts: {counts}. Training seconds (sum): {sum(r['seconds'] for r in rows):.1f}. No final competition training, test reads, inference canonicalizer, submission, or leaderboard selection.

## Research context and data
Opus found strong synthetic permutation benefits on historical D4-training controls, but no proven clean improvement; broad tone/blur and continuous rotation were not promoted. Astra's verified 2104 eligible sources / 2097 safety groups, 278 embargoed historical development rows, no new verified labels. The strict manifest, source ledger and evidence hashes are under manifests/ and protocols/. The historical original independent Dell used identity input training, frozen prefix, last-stage BF16 AdamW and fixed12 epochs, D4 inference; this programme uses that recipe (new deterministic per-epoch shuffling, matched across arms), not the Opus random-D4 training control. Raw image transforms precede frozen-prefix extraction. Only strict rows enter the new caches; original clean D4 bank reused by verified ID mapping. Corrupted C4 benchmarks and clean D4 are different view policies; identity C4 is the corresponding benchmark reference. Five permutation mean and pooled F1 are separate statistics.

## Qualification and programme
XPU qualification and cache replay records are in qualification.json and cache/*/metadata.json. Fixed protocol: configs/protocol.json. Registry and decision_log.jsonl record all executions and gates. Minority recall guard conditions on supported lower-than-median support classes; rare classes still reported individually. No broad architecture search. Consistency if executed uses JS plus two-view CE versus equal-exposure two-view CE control; compared with primary single-view policy as well. Extra views imply extra computation. Balanced scheduling if executed has six permuted exposures per source and twelve total epochs. Failed attempts remain logged; resumed checkpoint restores optimizer, epoch and RNG.

## Measured training results
```
{pd.DataFrame(rows).drop(columns=['checkpoint'],errors='ignore').to_string(index=False) if rows else 'No completed training results'}
```

## Statistical comparisons and decisions
```json
{json.dumps(dec,indent=2)}
```
Intervals are nominal and conditional on fitted checkpoints, reuse of development and screening. A CI including zero is not proof of equivalence. Negative results and minority recall/confusions preserved per condition in runs/*/metrics.json. Do not extrapolate to public leaderboard.

## Heterogeneous integration
```json
{json.dumps(integ.get('members',{}),indent=2)}
```
Limitations: {integ.get('limitations',['integration unavailable'])}. Fixed recipes only, exact strict memberships and verified completed transfers. No mixing incompatible historical OOF or different corruption conditions. See metrics/integration.json for eligible fold diagnostics.

## Seed robustness, conditional experiments and compute
Seed-specific predictions and measurements are in the aggregate and comparison records. No experiment is implied complete merely because it was queued. Unexecuted stages are documented in registry/decisions. Per-run elapsed, memory, optimizer updates, source and view exposure recorded. Cache FP32 bytes, replay and runtime in metadata. No upgrades or CPU fallback.

## Independent review
AI review is optional; see reviews/ for any invocation and result. Primary deterministic checks are mandatory. Codex CLI availability alone is not proof of model identity or quota.

## Recommendation and next steps
{recipe}. The strict development protocol is not a final-data authorization. Additional HP/X58 compatible strict predictions and corruption matrices are required for complete ensemble validation. No test-dependent fitted preprocessing. Final training/inference requires separate team authorization. The historical .8282 public result is not a selection signal.

## Reproduction and delivery
Run only inside the existing Dell research worktree with locked environment and recorded direct dependencies, source hashes and strict manifests. See reproduce.md. All checkpoints, IDs, predictions and generated caches stay off Git. Existing artifact integrity: {len(protected)} checked, {len(bad)} mismatches. No self-contained academic training notebook is claimed; controller source and logs document actual training.
'''
 (O/'REPORT.md').write_text(report_text)
 pooled_rows=[]
 for p in sorted((O/'metrics').glob('*.json')):
  q=read(p)
  if not isinstance(q,dict) or q.get('folds')!=[1,2,3,4] or 'baseline_metrics' not in q or not comparison_valid(q):continue
  for key,arm in [('baseline_metrics',q['baseline']),('candidate_metrics',q['candidate'])]:
   mm=q[key];pooled_rows.append(dict(comparison=p.stem,arm=arm,seed=q['seed'],clean=mm['clean_d4']['weighted_f1'],macro=mm['clean_d4']['macro_f1'],mixed=mm['mixture_A']['weighted_f1'],ece=mm['clean_d4']['ece15'],scope='complete strict OOF'))
 atomic(O/'metrics/pooled_summary.json',pooled_rows)
 dashboard=dict(pooled_results=pooled_rows,best_fold_results_scope='single fold, not pooled or leaderboard; not model selection',elapsed_seconds=time.time()-START,counts=counts,completed_training_runs=len(rows),training_seconds=sum(r['seconds'] for r in rows),best_clean=max(rows,key=lambda r:r['clean']) if rows else None,best_mixed=max(rows,key=lambda r:r['mixed']) if rows else None,best_macro=max(rows,key=lambda r:r['macro']) if rows else None,decisions=dec,recommendation=recipe,protected_mismatches=bad,remaining_dependencies=integ.get('limitations',[]))
 atomic(O/'reports/dashboard.json',dashboard)
 # Hash all finished metadata/checkpoints/predictions; cache hashes already in each metadata record.
 files={}
 for p in O.rglob('*'):
  if time.time()>DEADLINE-60:event('inventory_deadline',reason='partial inventory; per-run and cache manifests remain authoritative');break
  if p.is_file() and p.name not in ('artifact_sha256.json','controller.lock','status.json') and not p.name.endswith('.tmp') and p.suffix!='.npy' and '__pycache__' not in p.parts:files[str(p.relative_to(O))]=sha(p)
 atomic(O/'reports/artifact_sha256.json',files)
 log=ROOT/'src/RESEARCH_LOG_DELL.md';marker='## Wave 9 — overnight strict robustness (2026-11-26)'
 if marker not in log.read_text():
  with log.open('a') as f:f.write('\n\n'+marker+'\n\n'+json.dumps(dashboard,indent=2)+'\n\nFull report: outputs/runs/dell/wave9_overnight_robustness_20261126/REPORT.md. No final training or inference.\n')
 return counts
def queue():
 require(read(O/'qualification.json')['status']=='passed' and read(O/'qualification.json')['source_hashes']==source_hashes(),'qualification source changed')
 if not (O/'cache/complete.json').exists():
  if not execute('cache',['cache'],C['max_cache_seconds']):
   if remaining()>C['max_cache_seconds']:execute('cache',['cache'],C['max_cache_seconds'])
 require((O/'cache/complete.json').exists(),'cache construction incomplete')
 if not pair('none','perm',4,42):event('stop',reason='primary fold4 technical failure');return
 if not compare('none','perm',[4],42,'primary_screen',C['screen']):
  event('stop',reason='fold4 primary scientific gate failed');return
 for f in (1,2,3):
  if not pair('none','perm',f,42):event('stop',reason='incomplete primary cross-validation');return
 if not compare('none','perm',[1,2,3,4],42,'primary_oof',C['promotion']):
  event('stop',reason='pooled primary practical gate failed');return
 # Prioritize replication; no best-seed selection.
 passed_seeds=[]
 for seed in (43,44):
  if remaining()<C['max_run_seconds']*2:break
  if pair('none','perm',4,seed) and compare('none','perm',[4],seed,f'seed{seed}_screen',C['screen']):passed_seeds.append(seed)
 for seed in passed_seeds:
  ok=True
  for f in (1,2,3):
   if not pair('none','perm',f,seed):ok=False;break
  if ok:compare('none','perm',[1,2,3,4],seed,f'seed{seed}_oof',C['promotion'])
 # Secondary one-arm schedule and matched multiview consistency, no broad grid.
 if remaining()>C['max_run_seconds'] and run('balanced',4,42):
  if compare('perm','balanced',[4],42,'balanced_screen',C['secondary']):
   if all(run('balanced',f,42) for f in (1,2,3)):compare('perm','balanced',[1,2,3,4],42,'balanced_oof',C['secondary'])
 if remaining()>C['max_run_seconds']*2 and pair('multi_ce','js',4,42):
  a=compare('multi_ce','js',[4],42,'js_matched_screen',C['secondary']);b=compare('perm','js',[4],42,'js_vs_perm_screen',C['secondary'])
  if a and b and all(pair('multi_ce','js',f,42) for f in (1,2,3)):
   compare('multi_ce','js',[1,2,3,4],42,'js_matched_oof',C['secondary']);compare('perm','js',[1,2,3,4],42,'js_vs_perm_oof',C['secondary'])
def main():
 lock=(O/'controller.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:
  status('starting')
  if not REG.exists():
   tasks={'cache':{'status':'pending','depends_on':'qualification'}}
   for arm in ('none','perm','balanced','multi_ce','js'):
    for seed in ((42,43,44) if arm in ('none','perm') else (42,)):
     for f in (4,1,2,3):
      tasks[f'{arm}_fold{f}_seed{seed}']={'status':'pending','depends_on':'cache + predefined screen/OOF gates'}
   atomic(REG,tasks)
  event('start',protocol_sha256=sha(PROTO));queue()
 except Exception:
  event('controller_error',traceback=traceback.format_exc())
 finally:
  reg=getreg()
  for k,v in reg.items():
   if v.get('status')=='pending':v.update(status='skipped',reason='not reached under predeclared gates or budget')
  atomic(REG,reg)
  try:seed_summary()
  except Exception:event('seed_summary_error',traceback=traceback.format_exc())
  try:
   if time.time()<DEADLINE-600:compatible()
   else:event('integration_deferred',reason='finalization reserve')
  except Exception:event('integration_error',traceback=traceback.format_exc())
  try:
   counts=report();status('finished',counts=counts,report='REPORT.md',dashboard='reports/dashboard.json')
  except Exception:
   status('finalization_failed',error=traceback.format_exc());raise
if __name__=='__main__':main()
