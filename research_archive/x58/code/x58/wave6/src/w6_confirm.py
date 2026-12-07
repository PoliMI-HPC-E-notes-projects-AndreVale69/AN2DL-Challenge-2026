"""Repeat the frozen mild Wave5 policy, with only output path and deadline redirected.
Original baseline, seed43 and original Wave5 fold4 mild checkpoint remain immutable.
The copied source files are exact, and the wrapper records the runtime overrides."""
from w6_common import *
R=O/'replication'
def replica(f,stop):
 assert f in (1,2,3);assert all(sha(R/'src'/n)==sha(W5/'src'/n) for n in ('common.py','robust_fit.py','bench.py'));assert sha(R/'configs/protocol.json')==sha(W5/'configs/protocol.json')
 wf.O=R;wf.STOP=stop;wb.O=R;wb.STOP=stop
 # common.prepare and verify_input still reference immutable original W5 raw/clean caches.
 assert wc.O==W5 and wc.P['policies']['mild']=={'perm':.5,'blur':.15,'sigma':[.5,1.]}
 wf.run('mild',f,43);wf.validate_run(R/'runs'/f'mild_seed43_fold{f}','mild',f,43);wb.benchmark(f,43,['mild']);wb.validate_benchmark('mild',f,43)
def get(arm,f,c):
 if arm=='baseline' or f==4:return pred(arm,f,c)
 _,va=members(f);return wc.check_probs(pd.read_csv(R/'metrics'/f'mild_seed43_fold{f}'/f'{c}.csv'),va)
def analyze(folds,tag):
 a=pd.concat([members(f)[1][C] for f in folds],ignore_index=True);assert a.id.is_unique and a.safety_guard.nunique()==a.safety_guard.drop_duplicates().size
 dest=O/'metrics'/tag;dest.mkdir(exist_ok=True);ps={};res={};hps=[hp(f) for f in folds];h=np.concatenate(hps) if all(p is not None for p in hps) else None
 for c in CONDS:
  b=np.concatenate([get('baseline',f,c) for f in folds]);m=np.concatenate([get('mild',f,c) for f in folds]);models={'baseline':b,'mild':m,'dual':(b+m)/2}
  if c=='identity' and h is not None:models.update(hp6=h,hp6_original=(h+b)/2,hp6_mild=(h+m)/2,hp6_dual=.5*h+.25*b+.25*m,hp6_60_dual=.6*h+.2*b+.2*m)
  for n,p in models.items():
   ps[c,n]=p;q=a.copy();q[PC]=p;q.to_csv(dest/f'{n}_{c}.csv',index=False);z=metric(a,p);z['per_fold']={str(f):metric(a[a.fold.eq(f)],p[a.fold.eq(f)]) for f in folds};res.setdefault(n,{})[c]=z
 bo,cl=wb.bootstrap(a,ps,with_classes=True)
 for n,v in res.items():
  for c,m in v.items():
   k=c,n;b=c,'baseline';m['ci95']=np.quantile(bo[k],[.025,.975]).tolist();m['delta_ci95']=np.quantile(bo[k]-bo[b],[.025,.975]).tolist();m['class0_delta_ci95']=np.quantile(cl[k][:,0]-cl[b][:,0],[.025,.975]).tolist()
  if all('perm_'+p in v for p in PERMS):v['perm_mean']=float(np.mean([v['perm_'+p]['weighted_f1'] for p in PERMS]))
 b=res['baseline'];d=res['dual'];hpdelta=res['hp6_dual']['identity']['weighted_f1']-res['hp6_original']['identity']['weighted_f1'] if h is not None else None;g=gate(b['identity'],d['identity'],b['mixture_A']['weighted_f1'],d['mixture_A']['weighted_f1'],b['blur_1.5']['weighted_f1'],d['blur_1.5']['weighted_f1'],hpdelta)
 # Confirmation must pass pooled practical guards and no major clean degradation in confirmation folds.
 g['fold_clean_deltas']={str(f):d['identity']['per_fold'][str(f)]['weighted_f1']-b['identity']['per_fold'][str(f)]['weighted_f1'] for f in folds};g['checks']['fold_guard']=min(g['fold_clean_deltas'].values())>=-.03;g['promote']=all(g['checks'].values()) and set(folds)=={1,2,3,4};g['complete_oof']=set(folds)=={1,2,3,4}
 dump(dest/'analysis.json',dict(folds=folds,n=len(a),groups=int(a.safety_guard.nunique()),results=res,gate=g,scope='fitted-model paired safety group bootstrap; no training seed uncertainty'))
 print('CONFIRMATION',tag,[(n,v['identity']['weighted_f1'],v['identity']['per_class_f1'][0]) for n,v in res.items()],g,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='fit':replica(int(sys.argv[2]),float(sys.argv[3]))
 else:analyze(list(map(int,sys.argv[2].split(','))),sys.argv[3])
