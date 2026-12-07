"""Fixed benchmark, identical raw-image transform for every model; group-aware uncertainty."""
from common import *
from robust_fit import validate_run,setup
from sklearn.metrics import f1_score
def path_for(policy,fold,seed):
 if policy=='baseline' and seed==43:return verify_baseline(fold)
 d=O/'runs'/f'{policy}_seed{seed}_fold{fold}';return d,validate_run(d,policy,fold,seed)
def bpath(policy,fold,seed):return O/'metrics'/f'{policy}_seed{seed}_fold{fold}'
def benchmark(fold,seed,policies):
 _,va=members(fold);raw,clean,ix=prepare();indices=ix.get_indexer(va.id);assert min(indices)>=0;models={};meta={};y=va.label.to_numpy()
 for policy in policies:
  d,m=path_for(policy,fold,seed);b=bpath(policy,fold,seed);b.mkdir(exist_ok=True);meta[policy]=m
  if (b/'benchmark.json').exists():validate_benchmark(policy,fold,seed);continue
  net,dev=setup(seed);ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False);assert ck['epoch']==80;net.load_state_dict(ck['model']);net.eval();models[policy]=net;del ck
 if not models:return
 with ThreadPoolExecutor(4) as pool:
  for cond in P['benchmark']:
   if time.time()>STOP:raise SystemExit(75)
   if all((bpath(p,fold,seed)/f'{cond}.json').exists() for p in models):continue
   t=time.perf_counter()
   if cond=='identity':x=clean[indices]
   elif cond.startswith('perm_'):x=clean[indices][:,list(T.PERMS[cond[5:]])].copy()
   elif cond.startswith('rotation'):x=np.rot90(clean[indices],int(cond[8:])//90,axes=(-2,-1)).copy()
   else:x=np.stack(list(pool.map(lambda pair:normalized(transform(np.asarray(raw[pair[0]]),pair[1],cond)),zip(indices,va.id))))
   prep=time.perf_counter()-t
   for policy,m in models.items():
    b=bpath(policy,fold,seed)
    if (b/f'{cond}.json').exists():
     prior=j(b/f'{cond}.json');assert sha(b/f'{cond}.csv')==prior['probabilities_sha256'] and prior['checkpoint_sha256']==meta[policy]['checkpoint_sha256'] and prior['benchmark_source_sha256']==sha(Path(__file__));check_probs(pd.read_csv(b/f'{cond}.csv'),va);continue
    p,t=train.predict(m,x,torch.device('cuda'),16,False);old=check_probs(pd.read_csv(path_for(policy,fold,seed)[0]/'ordinary.csv'),va) if cond in ('identity','rotation90','rotation180','rotation270') else None
    delta=None if old is None else float(abs(p-old).max())
    if old is not None:assert delta<1e-5
    q=va[C].copy();q[PC]=p;tmp=b/f'{cond}.tmp.csv';q.to_csv(tmp,index=False);tmp.rename(b/f'{cond}.csv');v=extra_metrics(y,p);v.update(confidence=float(p.max(1).mean()),condition=cond,inference_s=t,preparation_s=prep,probabilities_sha256=sha(b/f'{cond}.csv'),identity_max_abs=delta,checkpoint_sha256=meta[policy]['checkpoint_sha256'],benchmark_source_sha256=sha(Path(__file__)));dump(b/f'{cond}.json',v);print('BENCH',policy,fold,seed,cond,round(v['weighted_f1'],6),flush=True)
 for policy in models:
  b=bpath(policy,fold,seed);v={k:j(b/f'{k}.json') for k in P['benchmark']};dump(b/'benchmark.json',dict(policy=policy,fold=fold,seed=seed,checkpoint_sha256=meta[policy]['checkpoint_sha256'],conditions=v,benchmark_protocol_sha256=sha(O/'configs/protocol.json')));validate_benchmark(policy,fold,seed)
def validate_benchmark(policy,fold,seed):
 b=bpath(policy,fold,seed);v=j(b/'benchmark.json');_,m=path_for(policy,fold,seed);_,a=members(fold);assert v['checkpoint_sha256']==m['checkpoint_sha256'] and v['benchmark_protocol_sha256']==sha(O/'configs/protocol.json') and set(v['conditions'])==set(P['benchmark'])
 for k,c in v['conditions'].items():assert sha(b/f'{k}.csv')==c['probabilities_sha256'] and c['checkpoint_sha256']==m['checkpoint_sha256'] and c['benchmark_source_sha256']==sha(Path(__file__));check_probs(pd.read_csv(b/f'{k}.csv'),a)
 return v
def prediction(policy,folds,seed,cond):
 a=[];p=[]
 for f in folds:
  _,v=members(f);a.append(v[C]);p.append(check_probs(pd.read_csv(bpath(policy,f,seed)/f'{cond}.csv'),v))
 return pd.concat(a,ignore_index=True),np.concatenate(p)
def weighted(cm):
 s=cm.sum(-1);pr=cm.sum(-2);tp=np.diagonal(cm,axis1=-2,axis2=-1);f=np.divide(2*tp,s+pr,out=np.zeros_like(tp,dtype=float),where=s+pr>0);return (f*s).sum(-1)/s.sum(-1)
def bootstrap(a,probs,with_classes=False):
 # Same resampled safety groups for all conditions/models. Stratified by fold.
 names=list(probs);n=P['bootstrap']['reps'];rng=np.random.default_rng(P['bootstrap']['seed']);out=np.zeros((len(names),n,10,10),np.int32);y=a.label.to_numpy();preds=[probs[k].argmax(1) for k in names]
 for f in sorted(a.fold.unique()):
  sel=a.fold.eq(f).to_numpy();groups,g=np.unique(a.safety_guard.to_numpy()[sel],return_inverse=True);cm=np.zeros((len(names),len(groups),10,10),np.int16)
  for k,p in enumerate(preds):np.add.at(cm[k],(g,y[sel],p[sel]),1)
  for i in range(0,n,25):
   ix=rng.integers(len(groups),size=(min(25,n-i),len(groups)))
   for k in range(len(names)):out[k,i:i+len(ix)]+=cm[k][ix].sum(1,dtype=np.int32)
 v=weighted(out);w={k:v[i] for i,k in enumerate(names)}
 if not with_classes:return w
 sup=out.sum(-1);pred=out.sum(-2);tp=np.diagonal(out,axis1=-2,axis2=-1);cl=np.divide(2*tp,sup+pred,out=np.zeros_like(tp,dtype=float),where=sup+pred>0);return w,{k:cl[i] for i,k in enumerate(names)}
def summary(m):
 perm=[m['perm_'+p]['weighted_f1'] for p in PERMS];return dict(clean=m['identity']['weighted_f1'],macro=m['identity']['macro_f1'],perm_mean=float(np.mean(perm)),perm_worst=min(perm),mild_blur=m['blur_0.7']['weighted_f1'],strong_blur=m['blur_1.5']['weighted_f1'],mix=m['mixture_A']['weighted_f1'],nll=m['identity']['nll'],brier=m['identity']['brier'],ece=m['identity']['ece15'],per_class_f1=m['identity']['per_class_f1'],support=m['identity']['support'])
def analyze(tag,folds,seed,policies):
 o=O/'metrics'/tag;o.mkdir(exist_ok=True);result=dict(folds=folds,seed=seed,policies={},paired={},bootstrap=P['bootstrap'],limitations='Paired intervals conditional on fitted checkpoints; no training-seed or model-selection uncertainty. Mean condition F1 is not pooled corrupted-observation F1.');probs={};a=None
 for policy in policies:
  for f in folds:validate_benchmark(policy,f,seed)
  met={};pf={}
  for cond in P['benchmark']:
   d,p=prediction(policy,folds,seed,cond)
   if a is None:a=d
   else:assert a.equals(d)
   probs[policy,cond]=p;met[cond]=extra_metrics(a.label.to_numpy(),p);met[cond]['confidence']=float(p.max(1).mean());q=a.copy();q[PC]=p;q.to_csv(o/f'{policy}_{cond}.csv',index=False)
  for f in folds:pf[str(f)]=summary(validate_benchmark(policy,f,seed)['conditions'])
  result['policies'][policy]=dict(summary=summary(met),conditions=met,per_fold=pf,train_runtime_s=sum(path_for(policy,f,seed)[1]['training_elapsed_s'] for f in folds),mean_fold_f1=float(np.mean([x['clean'] for x in pf.values()])),sd_fold_f1=float(np.std([x['clean'] for x in pf.values()],ddof=1)) if len(pf)>1 else None)
 # All condition draws share same group resampling. CIs for differences and averaged permutation F1.
 boot,classboot=bootstrap(a,probs,with_classes=True);y=a.label.to_numpy();result.update(n=len(a),groups=int(a.safety_guard.nunique()))
 for p in policies:
  r=result['policies'][p];r['ci95']={c:np.quantile(boot[p,c],[.025,.975]).tolist() for c in P['benchmark']};r['perm_mean_ci95']=np.quantile(np.mean([boot[p,'perm_'+v] for v in PERMS],axis=0),[.025,.975]).tolist();r['per_class_clean_ci95']=np.quantile(classboot[p,'identity'],[.025,.975],axis=0).T.tolist();r['corruption_vs_own_clean']={}
  for c in P['benchmark']:
   u=probs[p,'identity'].argmax(1);v=probs[p,c].argmax(1);aa=u==y;bb=v==y;r['corruption_vs_own_clean'][c]=dict(agreement=float((u==v).mean()),rescued=int((~aa&bb).sum()),harmed=int((aa&~bb).sum()),delta=r['conditions'][c]['weighted_f1']-r['summary']['clean'],ci95=np.quantile(boot[p,c]-boot[p,'identity'],[.025,.975]).tolist())
  for b in policies:
   if p==b:continue
   s={};base=result['policies'][b]['summary'];can=r['summary']
   for c in P['benchmark']:
    u=probs[b,c].argmax(1);v=probs[p,c].argmax(1);aa=u==y;bb=v==y;s[c]=dict(delta=r['conditions'][c]['weighted_f1']-result['policies'][b]['conditions'][c]['weighted_f1'],ci95=np.quantile(boot[p,c]-boot[b,c],[.025,.975]).tolist(),agreement=float((u==v).mean()),rescued=int((~aa&bb).sum()),harmed=int((aa&~bb).sum()),error_correlation=float(np.corrcoef(aa.astype(float),bb.astype(float))[0,1]) if aa.std() and bb.std() else None,per_class={str(i):dict(support=int((y==i).sum()),rescued=int(((y==i)&~aa&bb).sum()),harmed=int(((y==i)&aa&~bb).sum())) for i in range(10)})
   result['paired'][p+'_minus_'+b]=dict(conditions=s,per_class_clean_delta_ci95=np.quantile(classboot[p,'identity']-classboot[b,'identity'],[.025,.975],axis=0).T.tolist(),perm_mean_delta=can['perm_mean']-base['perm_mean'],perm_mean_ci95=np.quantile(np.mean([boot[p,'perm_'+v]-boot[b,'perm_'+v] for v in PERMS],axis=0),[.025,.975]).tolist())
 dump(o/'analysis.json',result);pd.DataFrame([{'policy':p,**{k:v for k,v in r['summary'].items() if not isinstance(v,list)}} for p,r in result['policies'].items()]).to_csv(o/'summary.csv',index=False);print('ANALYSIS',tag,[(p,r['summary']) for p,r in result['policies'].items()],flush=True);return result
if __name__=='__main__':
 if sys.argv[1]=='bench':benchmark(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
 else:analyze(sys.argv[2],list(map(int,sys.argv[3].split(','))),int(sys.argv[4]),sys.argv[5:])
