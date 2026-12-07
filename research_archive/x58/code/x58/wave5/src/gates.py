"""Predeclared practical gates, not equivalence claims or leaderboard selection."""
from common import *
def class_guard(b,c,g):
 return {str(i):c['per_class_f1'][i]-b['per_class_f1'][i] for i,n in enumerate(b['support']) if n>=g['min_class_support']}
def decision(r,ens=None):
 a=r['policies'];base=a['baseline']['summary'];out={}
 def shared(p,b,g,drop):
  u=a[b]['summary'];v=a[p]['summary'];cd=class_guard(u,v,g);return dict(clean=v['clean']-u['clean']>=-drop,macro=v['macro']-u['macro']>=-g['max_macro_drop' if b=='baseline' else 'max_macro_drop_vs_perm'],minority=min(cd.values(),default=0)>=-g['max_supported_class_drop'],nll=v['nll']-u['nll']<=g['max_nll_increase'],ece=v['ece']-u['ece']<=g['max_ece_increase'],runtime=a[p]['train_runtime_s']/a['baseline']['train_runtime_s']<=g['max_runtime_ratio']),cd
 def hp_guard(p):
  # Optional compatible strict clean HP evidence; no wait and no historical substitution.
  vals={}
  for n,v in (ens or {}).items():
   if v['status']=='verified' and 'hp_'+p in v['metrics'] and 'hp_baseline' in v['metrics']:vals[n]=v['metrics']['hp_'+p]['weighted_f1']-v['metrics']['hp_baseline']['weighted_f1']
  return all(v>=-P['ensemble']['max_clean_drop_vs_hp_baseline'] for v in vals.values()),vals
 g=P['screen']['perm'];v=a['perm']['summary'];ch,cd=shared('perm','baseline',g,g['max_clean_drop']);ch.update(mix=v['mix']-base['mix']>=g['min_mix_gain'],perm=v['perm_mean']-base['perm_mean']>=g['min_perm_mean_gain']);ch['compatible_hp'],hp=hp_guard('perm');out['perm']=dict(promote=all(ch.values()),checks=ch,class_deltas=cd,hp_deltas=hp)
 for p in ('permblur','mild'):
  if p not in a:continue
  g=P['screen']['blur'];v=a[p]['summary'];u=a['perm']['summary'];ch,cd=shared(p,'perm',g,g['max_clean_drop_vs_perm']);ch.update(strong=v['strong_blur']-u['strong_blur']>=g['min_strong_gain_vs_perm'],perm=v['perm_mean']-u['perm_mean']>=-g['max_perm_mean_drop'],mix=v['mix']-u['mix']>=-g['max_mix_drop'],absolute_mix=v['mix']-base['mix']>=P['screen']['perm']['min_mix_gain'],absolute_perm=v['perm_mean']-base['perm_mean']>=P['screen']['perm']['min_perm_mean_gain'],absolute_clean=v['clean']-base['clean']>=-P['screen']['perm']['max_clean_drop'],absolute_macro=v['macro']-base['macro']>=-P['screen']['perm']['max_macro_drop']);ch['compatible_hp'],hp=hp_guard(p);out[p]=dict(promote=all(ch.values()),checks=ch,class_deltas=cd,hp_deltas=hp)
 # Prefer blur only if it adds qualified strong-blur benefit; otherwise simple permutation.
 candidates=[p for p in ('permblur','mild','perm') if p in out and out[p]['promote']];b=out.get('permblur',{}).get('checks',{});mild=bool(b.get('strong') and any(not b.get(k,True) for k in ('clean','macro','minority','absolute_clean','absolute_macro')))
 return dict(selected=candidates[0] if candidates else None,arms=out,mild_trigger=mild,scope='fold4 exploratory; optional HP guard only when compatible files present; no CI-based equivalence claim')
def confirm(r,p,ens=None):
 g=P['confirmation'];b=r['policies']['baseline'];c=r['policies'][p];u=b['summary'];v=c['summary'];cd=class_guard(u,v,g);fd={f:c['per_fold'][f]['clean']-b['per_fold'][f]['clean'] for f in ('1','2','3')};hp={}
 for n,w in (ens or {}).items():
  if w['status']=='verified' and 'hp_'+p in w['metrics'] and 'hp_baseline' in w['metrics']:hp[n]=w['metrics']['hp_'+p]['weighted_f1']-w['metrics']['hp_baseline']['weighted_f1']
 checks=dict(complete=r['n']==2104 and r['groups']==2097 and set(r['folds'])=={1,2,3,4},mix=v['mix']-u['mix']>=g['min_pooled_mix_gain'],perm=v['perm_mean']-u['perm_mean']>=g['min_mean_perm_gain'],clean=v['clean']-u['clean']>=-g['max_clean_drop'],macro=v['macro']-u['macro']>=-g['max_macro_drop'],class_guard=min(cd.values(),default=0)>=-g['max_supported_class_drop'],fold_guard=min(fd.values())>=-g['max_confirmation_fold_clean_drop'],nll=v['nll']-u['nll']<=g['max_nll_increase'],ece=v['ece']-u['ece']<=g['max_ece_increase'],compatible_hp=all(x>=-P['ensemble']['max_clean_drop_vs_hp_baseline'] for x in hp.values()))
 return dict(policy=p,promote=all(checks.values()),checks=checks,class_deltas=cd,confirmation_fold_deltas=fd,hp_deltas=hp,scope='strict pooled confirmation; final competition fitting not authorized')
