"""Matched strict-population analyses, fixed HP4 mixtures, paired safety-group bootstrap."""
from train_strict import *
from analyze import draws,compare

def expected(folds):
 a=pd.read_csv(O/'strict_manifest.csv');a=a[a.fold.isin(folds)].sort_values('id').reset_index(drop=True);assert len(a)>0 and a.id.is_unique and not a.fold.eq(0).any();return a

def align_strict(p,a):
 assert list(p)==C+PC and p.id.is_unique and len(p)==len(a) and set(p.id)==set(a.id);q=p.set_index('id').loc[a.id].reset_index();assert q[C].equals(a[C]);z=q[PC].to_numpy(dtype=np.float64);extra_metrics(a.label,z);return z

def old(n,a):
 b=ROOT/'outputs/runs/x58/wave3/analysis/seed43';m=j(b/'analysis.json');p=b/f'{n}.csv';assert sha(p)==m['metrics'][n]['probabilities_sha256'];q=pd.read_csv(p).set_index('id').loc[a.id].reset_index();assert q[COL].equals(a[COL]);z=q[PC].to_numpy(dtype=np.float64);extra_metrics(a.label,z);return z

def new(arch,folds,a):
 frames=[];meta=[]
 for f in folds:
  d=W/f'{arch}_seed43_fold{f}';m=j(d/'metadata.json');assert m['checkpoint_epoch']==80 and sha(d/'last.pt')==m['checkpoint_sha256'] and sha(d/'ordinary.csv')==m['probabilities_sha256'];tr,va=members(f);c=m['config'];assert c['strict_manifest_sha256']==sha(O/'strict_manifest.csv') and c['seed']==43 and c['inner']==f and c['outer_access']==False and c['inference_policy']=='ordinary internal C4' and m['optimizer_updates']==math.ceil(len(tr)/64)*80 and m['exposures']==len(tr)*80 and pd.read_csv(d/'training_membership.csv').equals(tr[C]) and pd.read_csv(d/'evaluation_membership.csv').equals(va[C]);assert all(sha(ROOT/n)==h for n,h in c['source_hashes'].items());frames.append(pd.read_csv(d/'ordinary.csv'));meta.append(m)
 return align_strict(pd.concat(frames),a),meta

def run(stage,arches):
 folds=[4] if stage in ('baseline','screening') else [1,2,3,4];a=expected(folds);h=old('hp4',a);historical42=old('hp4_x58_42',a);historical2343=old('hp4_x58_42_43',a);models={'hp4':h,'historical_hp4_x58_42':historical42,'historical_hp4_x58_42_43':historical2343};metas={}
 for n in arches:
  p,m=new(n,folds,a);models[n]=p;models['hp4_'+n]=(h+p)/2;metas[n]=m
 o=O/'analysis'/stage;o.mkdir(parents=True,exist_ok=False);r=dict(n=len(a),groups=int(a.safety_guard.nunique()),folds=folds,metrics={},subsets={},provenance=metas,bootstrap=PRO['bootstrap'],historical_reference_caveat=j(O/'audit.json')['historical_reference_caveat']);pairs=[('hp4','hp4_'+n) for n in arches]
 for n in arches[1:]:pairs += [('baseline',n),('hp4_baseline','hp4_'+n),('historical_hp4_x58_42_43','hp4_'+n)]
 if len(arches)>2:pairs += [(arches[1],arches[2]),('hp4_'+arches[1],'hp4_'+arches[2])]
 for n,p in models.items():
  v=a[C].copy();v[PC]=p;v.to_csv(o/f'{n}.csv',index=False);m=extra_metrics(a.label.to_numpy(),p);pf={str(f):extra_metrics(a.label[a.fold.eq(f)].to_numpy(),p[a.fold.eq(f)]) for f in folds};scores=[q['weighted_f1'] for q in pf.values()];m.update(per_fold=pf,mean_fold_f1=float(np.mean(scores)),std_fold_f1=float(np.std(scores,ddof=1)) if len(scores)>1 else None,probabilities_sha256=sha(o/f'{n}.csv'));r['metrics'][n]=m
 names=list(models)
 for name,mask in [('all',np.ones(len(a),bool)),('confirmation_1_3',a.fold.ne(4).to_numpy()),('screening_4',a.fold.eq(4).to_numpy())]:
  if not mask.any():continue
  d=a[mask].reset_index(drop=True).copy();d['group']=d.safety_guard;ps=[models[n][mask] for n in names];boot=draws(d,ps);mm={n:{**extra_metrics(d.label.to_numpy(),ps[i]),'ci95':np.quantile(boot[i],[.025,.975]).tolist()} for i,n in enumerate(names)};cmp={}
  for base,can in pairs:
   i,jj=names.index(base),names.index(can);cmp[f'{can}_minus_{base}']={**compare(d,ps[i],ps[jj]),'weighted_f1_delta':mm[can]['weighted_f1']-mm[base]['weighted_f1'],'macro_f1_delta':mm[can]['macro_f1']-mm[base]['macro_f1'],'ci95':np.quantile(boot[jj]-boot[i],[.025,.975]).tolist()}
  r['subsets'][name]=dict(n=len(d),groups=int(d.group.nunique()),metrics=mm,pairs=cmp)
 r['pairs']=r['subsets']['all']['pairs'];dump(o/'analysis.json',r);print('ANALYSIS',stage,{n:round(m['weighted_f1'],6) for n,m in r['metrics'].items()},flush=True)
 if stage=='screening' and len(arches)>1:
  ctrl,can=arches[1:];m=r['metrics'];b=m['baseline'];c=m[can];hp=m['hp4_baseline'];hpc=m['hp4_'+can];g=PRO['screen_gate'];cg=j(O/'selection_policy.json')['capacity_gate'];delta=c['weighted_f1']-b['weighted_f1'];hd=hpc['weighted_f1']-hp['weighted_f1'];macro=c['macro_f1']-b['macro_f1'];hm=hpc['macro_f1']-hp['macro_f1'];other={str(i):c['per_class_f1'][i]-b['per_class_f1'][i] for i in range(10) if i not in [0,6,7] and b['support'][i]>=15};rt=metas[can][0]['training_elapsed_s']/metas['baseline'][0]['training_elapsed_s'];cap=c['weighted_f1']-m[ctrl]['weighted_f1'];caph=hpc['weighted_f1']-m['hp4_'+ctrl]['weighted_f1'];checks=dict(practical_gain=delta>=g['min_standalone_gain'] or hd>=g['min_heterogeneous_gain'],positive_ensemble=hd>g['max_heterogeneous_drop'],macro=macro>=-g['max_macro_drop'],ensemble_macro=hm>=-g['max_heterogeneous_macro_drop'],unrelated_classes=min(other.values())>=-g['max_other_class_f1_drop'],calibration=c['nll']-b['nll']<=g['max_nll_increase'] and c['ece15']-b['ece15']<=g['max_ece_increase'],runtime=rt<=g['max_runtime_ratio'],capacity=cap>=cg['min_standalone_over_capacity'] or caph>=cg['or_min_heterogeneous_over_capacity']);gate=dict(promote=all(checks.values()),candidate=can,control=ctrl,checks=checks,standalone_delta=delta,heterogeneous_delta=hd,macro_delta=macro,heterogeneous_macro_delta=hm,capacity_delta=cap,capacity_heterogeneous_delta=caph,other_class_deltas=other,runtime_ratio=rt,nll_delta=c['nll']-b['nll'],ece_delta=c['ece15']-b['ece15'],paired_ci95=r['pairs'][can+'_minus_baseline']['ci95'],heterogeneous_ci95=r['pairs']['hp4_'+can+'_minus_hp4_baseline']['ci95']);dump(O/'screen_gate.json',gate);print('SCREEN GATE',gate,flush=True)
 if stage=='confirmation':
  can=arches[-1];m=r['metrics'];hp=m['hp4_baseline'];hpc=m['hp4_'+can];g=PRO['confirmation_gate'];d=hpc['weighted_f1']-hp['weighted_f1'];md=hpc['macro_f1']-hp['macro_f1'];fd={str(f):hpc['per_fold'][str(f)]['weighted_f1']-hp['per_fold'][str(f)]['weighted_f1'] for f in (1,2,3)};dump(O/'confirmation_gate.json',dict(recommend=d>=g['min_pooled_heterogeneous_gain'] and md>=-g['max_macro_drop'] and min(fd.values())>=-g['max_confirmation_fold_drop'],candidate=can,heterogeneous_delta=d,macro_delta=md,confirmation_fold_deltas=fd,ci95=r['pairs']['hp4_'+can+'_minus_hp4_baseline']['ci95'],rule=g))
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
