from w6_common import *
def main():
 ref=wc.verify_input();a=strict();tr,va=members(4);audit={'utc':now(),'strict_n':len(a),'groups':int(a.safety_guard.nunique()),'manifest_sha256':sha(W5/'configs/strict_manifest.csv'),'source_revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'resources':resource(),'runs':{},'historical_report_sha256':sha(W5/'REPORT.md'),'protocol_sha256':sha(O/'configs/protocol.json')}
 # Compare the exact checkpoint configurations, predictions and frozen benchmark hashes.
 for arm in ARMS:
  d,m=wb.path_for(arm,4,43);b=wb.validate_benchmark(arm,4,43);p=pred(arm,4,'identity');z=metric(va,p);assert abs(z['weighted_f1']-m['metrics']['weighted_f1'])<1e-7
  audit['runs'][arm]=dict(checkpoint_sha256=sha(d/'last.pt'),params=m['parameters'],exposures=m['exposures'],updates=m['optimizer_updates'],runtime_s=m['training_elapsed_s'],epoch=m['checkpoint_epoch'],metrics=z,source_hashes=m['config'].get('wave5_source_hashes',m['config'].get('source_hashes')),history_sha256=sha(d/'history.json'))
  assert m['parameters']==584170 and m['optimizer_updates']==2000 and m['exposures']==126320
  for c in CONDS:assert abs(metric(va,pred(arm,4,c))['weighted_f1']-b['conditions'][c]['weighted_f1'])<1e-7
 dump(O/'diagnostics/audit.json',audit)
 # Per-image all classes/conditions, class0 ranks and false positives.
 rows=[]
 for arm in ARMS:
  for c in CONDS:
   p=pred(arm,4,c);q=va[C].copy();q['arm']=arm;q['condition']=c;q['prediction']=p.argmax(1);q['p0']=p[:,0];q['rank0']=1+(p>p[:,0,None]).sum(1);q['confidence']=p.max(1);q['margin0']=p[:,0]-p[:,1:].max(1);q['entropy']=(-p*np.log(np.maximum(p,1e-15))).sum(1);rows.append(q)
 pd.concat(rows).to_csv(O/'diagnostics/per_image.csv',index=False)
 # Fixed combinations, no tuning. HP clean only unless equivalent corruption outputs supplied.
 results={};pp={};h=hp(4)
 for c in CONDS:
  b=pred('baseline',4,c);m=pred('mild',4,c);pp[c]={f'mild_{w:.2f}':(1-w)*b+w*m for w in P['weights_mild']}
  if c=='identity' and h is not None:pp[c].update(hp6=h,hp6_original=(h+b)/2,hp6_robust=(h+m)/2,hp6_dual=.5*h+.25*b+.25*m,hp6_60_dual=.6*h+.2*b+.2*m)
  for n,p in pp[c].items():
   q=va[C].copy();q[PC]=p;q.to_csv(O/'metrics'/f'{n}_{c}.csv',index=False);results.setdefault(n,{})[c]=metric(va,p)
 boot,cl=wb.bootstrap(va,{(c,n):p for c,v in pp.items() for n,p in v.items()},with_classes=True)
 for n,v in results.items():
  for c,m in v.items():
   key=(c,n);m['ci95']=np.quantile(boot[key],[.025,.975]).tolist();m['class0_ci95']=np.quantile(cl[key][:,0],[.025,.975]).tolist();b=(c,'mild_0.00');m['delta_ci95']=np.quantile(boot[key]-boot[b],[.025,.975]).tolist()
  if all('perm_'+p in v for p in PERMS):v['perm_mean']=float(np.mean([v['perm_'+p]['weighted_f1'] for p in PERMS]))
 b=results['mild_0.00'];g={}
 for n,v in results.items():
  if 'mixture_A' not in v:continue
  hpdelta=None
  if h is not None:hpdelta=metric(va,(h+pp['identity'][n])/2)['weighted_f1']-results['hp6_original']['identity']['weighted_f1']
  g[n]=gate(b['identity'],v['identity'],b['mixture_A']['weighted_f1'],v['mixture_A']['weighted_f1'],b['blur_1.5']['weighted_f1'],v['blur_1.5']['weighted_f1'],hpdelta)
 dump(O/'metrics/dual_analysis.json',dict(results=results,gates=g,scope='fold4 exploratory; only fixed 50/50 mixture eligible for confirmation; HP6 clean only'))
 print('AUDIT',[(n,v['metrics']['predicted_class0'],v['metrics']['class0_mean_rank'],v['metrics']['class0_absorbed']) for n,v in audit['runs'].items()],flush=True)
 print('MIX',[(n,round(v['identity']['weighted_f1'],6),round(v['identity']['per_class_f1'][0],6),round(v.get('mixture_A',{}).get('weighted_f1',0),6),g.get(n,{}).get('promote')) for n,v in results.items()],flush=True)
if __name__=='__main__':main()
