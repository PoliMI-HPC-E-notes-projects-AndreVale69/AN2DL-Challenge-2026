"""Fixed clean-only HP4/HP6 ensembles, only if exact strict memberships and provenance verified.
Corruption ensembles require the same native transform definitions and matrices and are deferred if absent."""
from bench import *
def hp_input(arch,f):
 d=O/'external'/f'{arch}_fold{f}'
 if not d.exists():return None
 h=j(d/'source_hashes.json');assert all(sha(d/n)==s for n,s in h.items() if n!='final.pt');c=j(d/'config.json');m=j(d/'metrics.json');assert c['strict_manifest_sha256']==m['strict_manifest_sha256']==j(W/'hp_strict_alignment.json')['hp_manifest_sha256'];assert c['fold']==f and c['experiment']==arch and c['seed']==42 and c['epochs']==20 and c['no_validation_selection'] and c['inference']=='C4 probability mean' and m['checkpoint_sha256']==h['final.pt']
 tr,va=members(f)
 for name,a,key in [('training',tr,'train_ids_sha256'),('evaluation',va,'eval_ids_sha256')]:
  p=d/f'{name}_membership.csv';assert hashlib.sha256('\n'.join(pd.read_csv(p).id).encode()).hexdigest()==c[key];b=pd.read_csv(p).set_index('id').loc[a.id].reset_index();assert len(b)==len(pd.read_csv(p))==len(a) and b[['id','label','fold']].equals(a[['id','label','fold']]) and b.group.equals(a.safety_guard) and b.historical_group.equals(a.group)
 b=pd.read_csv(d/'probabilities.csv').set_index('id').loc[va.id].reset_index();assert len(b)==len(va) and b[['id','label','fold']].equals(va[['id','label','fold']]) and b.group.equals(va.safety_guard);p=b[PC].to_numpy()
 with np.load(d/'view_logits.npz',allow_pickle=False) as z:
  assert np.array_equal(z['ids'],va.id.to_numpy()) and np.array_equal(z['class_order'],np.arange(10)) and np.array_equal(z['rotation_degrees'],[0,90,180,270]);l=z['logits'].astype(np.float64);assert l.shape==(len(va),4,10);e=np.exp(l-l.max(-1,keepdims=True));q=(e/e.sum(-1,keepdims=True)).mean(1);assert np.max(abs(q-p))<2e-6
 assert abs(extra_metrics(va.label.to_numpy(),p)['weighted_f1']-m['weighted_f1'])<1e-7;return p
def evaluate(tag,folds,seed,policies):
 o=O/'metrics'/tag;o.mkdir(exist_ok=True);res={}
 for arch in ('hp4_control','six_block'):
  try:
   ps=[hp_input(arch,f) for f in folds]
   if any(p is None for p in ps):res[arch]={'status':'missing','available_folds':[f for f,p in zip(folds,ps) if p is not None]};continue
   h=np.concatenate(ps);models={'hp':h};a=None
   for p in policies:
    d,x=prediction(p,folds,seed,'identity');a=d;models[p]=x;models['hp_'+p]=(h+x)/2
   boot=bootstrap(a,models);y=a.label.to_numpy();metrics={};pairs={}
   for n,p in models.items():
    v=extra_metrics(y,p);v['ci95']=np.quantile(boot[n],[.025,.975]).tolist();metrics[n]=v;q=a.copy();q[PC]=p;q.to_csv(o/f'{arch}_{n}.csv',index=False)
   for n in models:
    if not n.startswith('hp_'):continue
    for b in ('hp','hp_baseline'):
     if b not in models or b==n:continue
     u=models[b].argmax(1);v=models[n].argmax(1);aa=u==y;bb=v==y;pairs[n+'_minus_'+b]=dict(delta=metrics[n]['weighted_f1']-metrics[b]['weighted_f1'],ci95=np.quantile(boot[n]-boot[b],[.025,.975]).tolist(),rescued=int((~aa&bb).sum()),harmed=int((aa&~bb).sum()),agreement=float((u==v).mean()),error_correlation=float(np.corrcoef(aa.astype(float),bb.astype(float))[0,1]) if aa.std() and bb.std() else None)
   res[arch]=dict(status='verified',folds=folds,metrics=metrics,pairs=pairs,scope='clean only, exact strict training/eval membership; no corrupted HP probabilities received')
  except Exception as e:res[arch]=dict(status='rejected',reason=repr(e))
 dump(o/'heterogeneous.json',res);print('ENSEMBLE',tag,[(a,v['status']) for a,v in res.items()],flush=True);return res
if __name__=='__main__':evaluate(sys.argv[1],list(map(int,sys.argv[2].split(','))),int(sys.argv[3]),sys.argv[4:])
