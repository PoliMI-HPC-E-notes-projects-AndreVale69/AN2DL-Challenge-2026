"""Reproduce the exact inexpensive HGB comparison and preserve its prediction matrices/paired CIs."""
from evaluate import *
from sklearn.ensemble import HistGradientBoostingClassifier

def main():
 a=expected([1,2,3]);d=pd.read_csv(O/'training_diagnostics_features.csv').set_index('id').loc[a.id].reset_index();assert d[['id','label','fold','safety_guard']].equals(a[['id','label','fold','safety_guard']]);y=d.label.to_numpy();oldcols=[k for k in d if k.startswith('old_')];geo=[k for k in d if k.startswith('geo_')];spec={'legacy_scalar':oldcols,'geometry_only':geo,'legacy_plus_geometry':oldcols+geo};models={};diagnostic=j(O/'diagnostics.json');o=O/'diagnostic_predictions';o.mkdir(exist_ok=False)
 for name,cols in spec.items():
  p=np.zeros((len(d),10))
  for f in (1,2,3):
   tr=d.fold.ne(f);va=~tr;clf=HistGradientBoostingClassifier(max_iter=150,learning_rate=.06,max_leaf_nodes=31,l2_regularization=1,early_stopping=False,random_state=43);clf.fit(d.loc[tr,cols],y[tr]);assert np.array_equal(clf.classes_,np.arange(10));p[va]=clf.predict_proba(d.loc[va,cols])
  assert abs(extra_metrics(y,p)['weighted_f1']-diagnostic['nested_metrics'][name]['weighted_f1'])<1e-10;models[name]=p
 h=old('hp4',a);c=old('seed43',a);models.update(hp4=h,historical_seed43=c,hp4_legacy_scalar=(h+models['legacy_scalar'])/2,hp4_geometry_fusion=(h+models['legacy_plus_geometry'])/2,cnn_legacy_scalar=(c+models['legacy_scalar'])/2,cnn_geometry_fusion=(c+models['legacy_plus_geometry'])/2);names=list(models);aa=a.copy();aa['group']=aa.safety_guard;boot=draws(aa,list(models.values()));result=dict(scope='nested strict training-side folds1–3 HGB; historical HP and CNN scores restricted to same eligible IDs, fixed 50/50 probability mixtures, not matched retraining or embedding fusion',n=len(a),groups=int(a.safety_guard.nunique()),metrics={},pairs={},bootstrap=PRO['bootstrap'])
 for i,(n,p) in enumerate(models.items()):
  q=a[C].copy();q[PC]=p;q.to_csv(o/f'{n}.csv',index=False);m=extra_metrics(y,p);m['ci95']=np.quantile(boot[i],[.025,.975]).tolist();m['probabilities_sha256']=sha(o/f'{n}.csv');result['metrics'][n]=m
 for b,c in [('legacy_scalar','legacy_plus_geometry'),('hp4','hp4_geometry_fusion'),('hp4_legacy_scalar','hp4_geometry_fusion'),('historical_seed43','cnn_geometry_fusion'),('cnn_legacy_scalar','cnn_geometry_fusion')]:
  i,k=names.index(b),names.index(c);result['pairs'][c+'_minus_'+b]={**compare(aa,models[b],models[c]),'weighted_f1_delta':result['metrics'][c]['weighted_f1']-result['metrics'][b]['weighted_f1'],'ci95':np.quantile(boot[k]-boot[i],[.025,.975]).tolist()}
 dump(O/'diagnostic_replay.json',result);print('REPLAY COMPLETE',{n:round(m['weighted_f1'],6) for n,m in result['metrics'].items()},flush=True)
if __name__=='__main__':main()
