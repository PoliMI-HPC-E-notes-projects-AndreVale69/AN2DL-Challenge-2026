"""Fold-aligned development analysis. Fixed weights only; paired fold-stratified group bootstrap."""
from fit import *
from sklearn.metrics import f1_score
N=PROTO['bootstrap']['repetitions']; RNG=PROTO['bootstrap']['seed']
def expected(folds):
 a=pd.concat([train.selection(f)[1][COL] for f in folds]).sort_values('id').reset_index(drop=True);assert a.id.is_unique and not a.fold.eq(0).any();return a

def load_old(path,run,seed,fold):
 m=json.loads((path/'metadata.json').read_text());c=m['config'];r=config();keys=['arch','size','epochs','micro','effective_batch','peak_lr','weight_decay','warmup_epochs','label_smoothing','max_shift','precision','class_order','manifest_hashes'];assert all(c[k]==r[k] for k in keys) and c['seed']==seed and c['inner']==fold and m['checkpoint_epoch']==80 and m['parameters']==584170 and sha(ROOT/m['checkpoint_source'])==m['checkpoint_sha256'] and sha(path/'ordinary.csv')==m['policies']['ordinary']['sha256'];return pd.read_csv(path/'ordinary.csv'),m

def seed(seed):
 oldpath=W/'fold4/X58-010_shared_c4_128_seed42' if seed==42 else W/'fixed'/f'shared_fold4_seed{seed}'
 f4,m4=load_old(oldpath,None,seed,4);frames=[f4];metas=[m4]
 for fold in (1,2,3):
  d=W/'fixed'/f'shared_fold{fold}_seed42' if seed==42 else O/'runs'/f'supervised_seed{seed}_fold{fold}'
  if seed==42:a,m=load_old(d,None,seed,fold)
  else:
   m=json.loads((d/'metadata.json').read_text());c=m['config'];r=config();keys=['arch','size','epochs','micro','effective_batch','peak_lr','weight_decay','warmup_epochs','label_smoothing','max_shift','precision','class_order','manifest_hashes'];assert all(c[k]==r[k] for k in keys) and c['seed']==seed and c['inner']==fold and c['objective']=='supervised' and c['inference_policy']=='ordinary' and m['checkpoint_epoch']==80 and not m['qualification_only'] and m['parameters']==584170 and sha(d/'last.pt')==m['checkpoint_sha256'] and sha(d/'ordinary.csv')==m['probabilities_sha256'];a=pd.read_csv(d/'ordinary.csv');tr,va=train.selection(fold);assert pd.read_csv(d/'training_membership.csv').equals(tr[COL]) and pd.read_csv(d/'evaluation_membership.csv').equals(va[COL]);assert sha(d/'training_membership.csv')==c['training_membership_sha256'] and sha(d/'evaluation_membership.csv')==c['evaluation_membership_sha256'];assert m['optimizer_updates']==math.ceil(len(tr)/64)*80 and m['exposures']==len(tr)*80
  align(a,expected([fold]));frames.append(a);metas.append(m)
 a=expected([1,2,3,4]);assert len(a)==2382 and a.group.nunique()==2370;return align(pd.concat(frames),a),metas

def hp(a):
 d=O/'inputs/hp4';m=json.loads((d/'transfer_manifest.json').read_text());assert sha(d/'probabilities.csv')==m['oof/HP-W4-001_b4_seed42/probabilities.csv'];return align(pd.read_csv(d/'probabilities.csv').query('fold in @a.fold.unique()'),a)

def draws(a,probs):
 # Build one confusion matrix per duplicate group, then resample the same groups for each model.
 rng=np.random.default_rng(RNG);y=a.label.to_numpy();total=np.zeros((len(probs),N,10,10),dtype=np.int64);ps=[p.argmax(1) for p in probs]
 for f in sorted(a.fold.unique()):
  mask=a.fold.eq(f).to_numpy();g,idx=np.unique(a.group.to_numpy()[mask],return_inverse=True);cm=np.zeros((len(probs),len(g),10,10),dtype=np.int64)
  for j,p in enumerate(ps):np.add.at(cm[j],(idx,y[mask],p[mask]),1)
  for i in range(0,N,50):
   ix=rng.integers(len(g),size=(min(50,N-i),len(g)))
   for j in range(len(probs)):total[j,i:i+len(ix)]+=cm[j][ix].sum(1)
 support=total.sum(-1);pred=total.sum(-2);tp=np.diagonal(total,axis1=-2,axis2=-1);f=np.divide(2*tp,support+pred,out=np.zeros_like(tp,dtype=float),where=support+pred>0);return (f*support).sum(-1)/support.sum(-1)

def compare(a,p,q):
 y=a.label.to_numpy();pr=p.argmax(1);qr=q.argmax(1);pc=pr==y;qc=qr==y;er1=(~pc).astype(float);er2=(~qc).astype(float);cor=float(np.corrcoef(er1,er2)[0,1]) if er1.std()>0 and er2.std()>0 else None;return dict(agreement=float((pr==qr).mean()),error_correlation=cor,rescued=int((~pc&qc).sum()),harmed=int((pc&~qc).sum()),both_wrong=int((~pc&~qc).sum()),per_class={str(i):dict(rescued=int(((y==i)&~pc&qc).sum()),harmed=int(((y==i)&pc&~qc).sum())) for i in range(10)})

def analyze(a,models,pairs,output):
 output.mkdir(parents=True,exist_ok=False);names=list(models);p=[models[n] for n in names];result={'n':len(a),'groups':int(a.group.nunique()),'folds':sorted(map(int,a.fold.unique())),'bootstrap':PROTO['bootstrap'],'metrics':{},'pairs':{},'subsets':{}}
 for n,q in models.items():
  f=a[COL].copy();f[PC]=q;f.to_csv(output/f'{n}.csv',index=False);m=metrics(a.label,q);per={str(i):metrics(a.label[a.fold==i],q[a.fold==i]) for i in sorted(a.fold.unique())};fs=[x['weighted_f1'] for x in per.values()];m.update(per_fold=per,mean_fold_f1=float(np.mean(fs)),std_fold_f1=float(np.std(fs,ddof=1)) if len(fs)>1 else None,probabilities_sha256=sha(output/f'{n}.csv'));result['metrics'][n]=m
 for tag,mask in [('all',np.ones(len(a),bool)),('confirmation_1_3',a.fold.ne(4).to_numpy()),('screening_4',a.fold.eq(4).to_numpy())]:
  if not mask.any():continue
  sub=a[mask].reset_index(drop=True);ps=[q[mask] for q in p];boot=draws(sub,ps);ss={n:{**metrics(sub.label,ps[i]),'ci95':np.quantile(boot[i],[.025,.975]).tolist()} for i,n in enumerate(names)};cs={}
  for base,can in pairs:
   i,j=names.index(base),names.index(can);cs[f'{can}_minus_{base}']={**compare(sub,ps[i],ps[j]),'weighted_f1_delta':ss[can]['weighted_f1']-ss[base]['weighted_f1'],'ci95':np.quantile(boot[j]-boot[i],[.025,.975]).tolist(),'macro_f1_delta':ss[can]['macro_f1']-ss[base]['macro_f1']}
  result['subsets'][tag]=dict(n=len(sub),groups=int(sub.group.nunique()),metrics=ss,pairs=cs)
 result['pairs']=result['subsets']['all']['pairs'];train.dump(output/'analysis.json',result);print('ANALYSIS',output.name,{n:round(v['weighted_f1'],6) for n,v in result['metrics'].items()},flush=True);return result

def seed_analysis(n):
 a=expected([1,2,3,4]);p42,m42=seed(42);p43,m43=seed(43);h=hp(a);ref=.5*h+.5*p42;assert abs(metrics(a.label,ref)['weighted_f1']-.8094450967385645)<1e-8
 models={'seed42':p42,'seed43':p43,'x58_42_43':(p42+p43)/2,'hp4':h,'hp4_x58_42':ref,'hp4_x58_42_43':.5*h+.25*p42+.25*p43};pairs=[('seed42','seed43'),('seed42','x58_42_43'),('hp4','hp4_x58_42'),('hp4','hp4_x58_42_43'),('hp4_x58_42','hp4_x58_42_43'),('hp4','seed42'),('hp4','seed43')]
 if n==44:
  p44,m44=seed(44);models.update(seed44=p44,x58_42_43_44=(p42+p43+p44)/3,hp4_x58_42_43_44=.5*h+.5*(p42+p43+p44)/3);pairs += [('seed42','seed44'),('x58_42_43','x58_42_43_44'),('hp4','hp4_x58_42_43_44'),('hp4_x58_42','hp4_x58_42_43_44'),('hp4_x58_42_43','hp4_x58_42_43_44')]
 out=O/'analysis'/f'seed{n}';r=analyze(a,models,pairs,out);train.dump(out/'fold_provenance.json',dict(seed42=m42,seed43=m43,**({'seed44':m44} if n==44 else {})))
 if n==43:
  base=r['metrics']['hp4_x58_42'];can=r['metrics']['hp4_x58_42_43'];d=can['weighted_f1']-base['weighted_f1'];macro=can['macro_f1']-base['macro_f1'];fd={str(f):can['per_fold'][str(f)]['weighted_f1']-base['per_fold'][str(f)]['weighted_f1'] for f in (1,2,3)};g=PROTO['seed44_gate'];passed=d>=g['min_pooled_weighted_f1_gain'] and macro>=g['min_macro_f1_gain'] and min(fd.values())>=-g['confirmation_fold_max_drop'];train.dump(O/'seed44_gate.json',dict(promote=passed,delta=d,macro_delta=macro,confirmation_fold_deltas=fd,rule=g,paired_ci95=r['pairs']['hp4_x58_42_43_minus_hp4_x58_42']['ci95']));print('SEED44 GATE',passed,flush=True)

def kd_analysis(folds):
 a=expected(folds);h=hp(a);p42,_=seed(42);p42=align(pd.DataFrame(expected([1,2,3,4])[COL]).assign(**{k:p42[:,i] for i,k in enumerate(PC)}).query('fold in @folds'),a);frames=[];base=[];teach=[]
 for f in folds:
  d=O/'runs'/f'kd_seed42_fold{f}';m=json.loads((d/'metadata.json').read_text());assert m['checkpoint_epoch']==80 and sha(d/'last.pt')==m['checkpoint_sha256'] and sha(d/'ordinary.csv')==m['probabilities_sha256'];frames.append(pd.read_csv(d/'ordinary.csv'));b=O/'runs'/f'supervised_seed42_fold{f}'
  if (b/'metadata.json').exists():
   bm=json.loads((b/'metadata.json').read_text());assert bm['checkpoint_epoch']==80 and sha(b/'ordinary.csv')==bm['probabilities_sha256'] and sha(b/'last.pt')==bm['checkpoint_sha256'];base.append(pd.read_csv(b/'ordinary.csv'))
  else:base.append(pd.read_csv(W/'fixed'/f'shared_fold{f}_seed42'/'ordinary.csv'))
  t=O/'inputs'/f'teacher_fold{f}'/'evaluation_probabilities.csv';teach.append(pd.read_csv(t))
 q=align(pd.concat(frames),a);b=align(pd.concat(base),a);t=align(pd.concat(teach),a);r=analyze(a,{'supervised':b,'kd':q,'teacher2':t,'hp4':h,'hp4_supervised':(h+b)/2,'hp4_kd':(h+q)/2},[('supervised','kd'),('teacher2','supervised'),('teacher2','kd'),('hp4','hp4_supervised'),('hp4','hp4_kd'),('hp4_supervised','hp4_kd')],O/'analysis'/('kd_screening' if folds==[4] else 'kd_oof'))
 if folds==[4]:
  g=PROTO['kd_gate'];m=r['metrics'];delta=m['kd']['weighted_f1']-m['supervised']['weighted_f1'];macro=m['kd']['macro_f1']-m['supervised']['macro_f1'];hd=m['hp4_kd']['weighted_f1']-m['hp4_supervised']['weighted_f1'];hm=m['hp4_kd']['macro_f1']-m['hp4_supervised']['macro_f1'];passed=delta>=g['min_standalone_weighted_f1_gain'] and macro>=g['min_standalone_macro_f1_gain'] and hd>=-g['max_heterogeneous_weighted_f1_drop'] and hm>=-g['max_heterogeneous_macro_f1_drop'];train.dump(O/'kd_gate.json',dict(promote=passed,delta=delta,macro_delta=macro,heterogeneous_delta=hd,heterogeneous_macro_delta=hm,rule=g,paired_ci95=r['pairs']['kd_minus_supervised']['ci95'],heterogeneous_ci95=r['pairs']['hp4_kd_minus_hp4_supervised']['ci95']));print('KD GATE',passed,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='seed':seed_analysis(int(sys.argv[2]))
 elif sys.argv[1]=='kd':kd_analysis([int(x) for x in sys.argv[2:]])
