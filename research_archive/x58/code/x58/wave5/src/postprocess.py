"""Bounded CPU-only final supplement; never starts training or GPU inference."""
from common import *
from bench import analyze,validate_benchmark,prediction,bootstrap
from ensemble import evaluate,hp_input
def main():
 while time.time()<DEADLINE-240:
  a=subprocess.check_output(['systemctl','--user','show','an2dl-x58-wave5-overnight','-p','ActiveState','--value'],text=True).strip()
  if a in ('inactive','failed'):break
  time.sleep(30)
 else:
  print('No safe postprocessing window; primary report preserved',flush=True);return
 results=[]
 def attempt(name,fn):
  if time.time()>DEADLINE-180:results.append(dict(task=name,status='deadline_skip'));return
  try:fn();results.append(dict(task=name,status='complete'))
  except Exception as e:results.append(dict(task=name,status='failed',error=repr(e)))
 for path in sorted((O/'metrics').glob('oof_*/analysis.json')):
  a=j(path);policies=list(a['policies']);tag='confirmation_only_'+path.parent.name.removeprefix('oof_')
  if a['folds']==[1,2,3,4]:
   attempt(tag,lambda tag=tag,policies=policies:analyze(tag,[1,2,3],43,policies))
 for tag in ['screening']+[p.parent.name for p in (O/'metrics').glob('oof_*/analysis.json')]:
  p=O/'metrics'/tag/'analysis.json'
  if p.exists():
   a=j(p);attempt(tag+'_late_ensemble',lambda a=a,tag=tag:evaluate(tag+'_late_ensemble',a['folds'],a['seed'],list(a['policies'])))
 p=O/'metrics/seed42_screen/analysis.json'
 if p.exists():
  a=j(p);policy=next(n for n in a['policies'] if n!='baseline')
  def seedcompare():
   _,rows=members(4);out={};dest=O/'metrics/seed_diversity';dest.mkdir(exist_ok=True)
   for cond in P['benchmark']:
    models={}
    for n in ('baseline',policy):
     u=prediction(n,[4],42,cond)[1];v=prediction(n,[4],43,cond)[1];models.update({n+'_42':u,n+'_43':v,n+'_mean':(u+v)/2})
    bo=bootstrap(rows,models);m={n:extra_metrics(rows.label.to_numpy(),v) for n,v in models.items()}
    out[cond]={n:dict(seed42=m[n+'_42']['weighted_f1'],seed43=m[n+'_43']['weighted_f1'],sample_sd=float(np.std([m[n+'_42']['weighted_f1'],m[n+'_43']['weighted_f1']],ddof=1)),mean=m[n+'_mean']['weighted_f1'],mean_minus_seed43_ci95=np.quantile(bo[n+'_mean']-bo[n+'_43'],[.025,.975]).tolist(),agreement=float((models[n+'_42'].argmax(1)==models[n+'_43'].argmax(1)).mean())) for n in ('baseline',policy)}
    for n,v in models.items():d=rows[C].copy();d[PC]=v;d.to_csv(dest/f'{n}_{cond}.csv',index=False)
   dump(dest/'seed_comparison.json',dict(scope='fold4 only; two seeds do not establish variance reduction',policy=policy,conditions=out))
  attempt('seed_diversity',seedcompare)
 dump(O/'reports/postprocess_status.json',dict(utc=now(),results=results));print('SUPPLEMENT',results,flush=True)
 if time.time()<DEADLINE-120:
  from report import report,pack
  report('supplemental');pack('supplemental')
  marker='### Wave 5 overnight — supplemental CPU analysis'
  log=ROOT/'src/RESEARCH_LOG_X58.md'
  if marker not in log.read_text():
   with log.open('a') as f:f.write('\n\n'+marker+'\n\n'+str(results)+'\n')
if __name__=='__main__':main()
