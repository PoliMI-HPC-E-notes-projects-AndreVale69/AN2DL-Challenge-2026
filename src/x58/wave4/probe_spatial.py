"""Diagnostic probes of the matched strict baseline. In-sample train embeddings; held-out fold4.
No claim of causal attribution or nested OOF representation learning.
"""
from train_strict import *
from spatial import radial,quadrant
from diagnose import getrow
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
@torch.no_grad()
def embeddings(m,x,ids,dev):
 out={k:[] for k in ('stage2_gap','stage3_gap','final_gap','final_radial','final_quadrant','ordinary')}
 for j in range(0,len(ids),16):
  b=train.batch(x,ids[j:j+16]).to(dev);n=len(b);z=torch.cat([torch.rot90(b,k,(-2,-1)) for k in range(4)],0)
  for i,l in enumerate(m.encoder):
   z=l(z)
   if i in (13,20,27):
    k={13:'stage2_gap',20:'stage3_gap',27:'final_gap'}[i];out[k].append(z.mean((-2,-1)).reshape(4,n,-1).mean(0).cpu().numpy())
  for k,p in [('final_radial',radial(z)),('final_quadrant',quadrant(z))]:out[k].append(p.reshape(4,n,-1).mean(0).cpu().numpy())
  out['ordinary'].append(m.head(z.mean((-2,-1)).reshape(4,n,-1).mean(0)).softmax(1).cpu().numpy())
 return {k:np.concatenate(v) for k,v in out.items()}

def main():
 torch.set_num_threads(4);tr,va=members(4);x,ix=cache();d=W/'baseline_seed43_fold4';me=j(d/'metadata.json');assert sha(d/'last.pt')==me['checkpoint_sha256'];dev=torch.device('cuda');m=model('baseline').to(dev);ck=torch.load(d/'last.pt',map_location='cpu',weights_only=True);m.load_state_dict(ck['model']);m.eval();a=embeddings(m,x,ix.get_indexer(tr.id),dev);b=embeddings(m,x,ix.get_indexer(va.id),dev);assert np.max(abs(b['ordinary']-pd.read_csv(d/'ordinary.csv')[PC].to_numpy()))<1e-5
 # Fit all transformations and classifiers on the training rows only.
 ft=pd.read_csv(O/'training_diagnostics_features.csv').set_index('id').loc[tr.id].reset_index();fv=pd.DataFrame([getrow(r) for r in va.itertuples()]);old=[k for k in ft if k.startswith('old_')];geo=[k for k in ft if k.startswith('geo_')];X={k:(a[k],b[k]) for k in a if k!='ordinary'};X['gap_plus_legacy']=(np.concatenate([a['final_gap'],ft[old]],1),np.concatenate([b['final_gap'],fv[old]],1));X['gap_plus_geometry']=(np.concatenate([a['final_gap'],ft[geo]],1),np.concatenate([b['final_gap'],fv[geo]],1));X['gap_plus_stage2']=(np.concatenate([a['final_gap'],a['stage2_gap']],1),np.concatenate([b['final_gap'],b['stage2_gap']],1));y=tr.label.to_numpy();v=va.label.to_numpy();hp=pd.read_csv(ROOT/'outputs/runs/x58/wave3/inputs/hp4/probabilities.csv').set_index('id').loc[va.id,PC].to_numpy();res={};o=O/'probes';o.mkdir(exist_ok=False)
 for name,(u,w) in X.items():
  lr=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1500,random_state=43));lr.fit(u,y);p=lr.predict_proba(w);assert np.array_equal(lr.classes_,np.arange(10));q=va[C].copy();q[PC]=p;q.to_csv(o/f'{name}.csv',index=False);pair={}
  for ca,cb in [(0,7),(6,7)]:
   t=np.isin(y,[ca,cb]);e=np.isin(v,[ca,cb]);clf=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1500,random_state=43));clf.fit(u[t],y[t]==cb);pair[f'{ca}_{cb}']=float(roc_auc_score(v[e]==cb,clf.predict_proba(w[e])[:,1]))
  res[name]=dict(metrics=extra_metrics(v,p),pair_auc=pair,hp4_equal_ensemble=extra_metrics(v,(p+hp)/2),dimensions=u.shape[1],probabilities_sha256=sha(o/f'{name}.csv'))
 g=j(O/'selection_policy.json')['spatial_fallback'];base=res['final_gap'];rad=res['final_radial'];delta=rad['metrics']['weighted_f1']-base['metrics']['weighted_f1'];macro=rad['metrics']['macro_f1']-base['metrics']['macro_f1'];auc=rad['pair_auc']['6_7']-base['pair_auc']['6_7'];passed=(delta>=g['weighted_f1_probe_gain_min'] or auc>=g['or_tight_loose_pair_auc_gain_min']) and macro>=-g['max_macro_drop'];dump(O/'spatial_probe.json',dict(scope='strict fold4 frozen encoder screening, training embeddings in-sample',results=res,radial_probe_delta=delta,radial_probe_macro_delta=macro,radial_pair_auc_delta=auc,spatial_gate=bool(passed),limitations='linear probe association does not prove pooling causes errors; HP probabilities historical, not strict retrained'));print('SPATIAL PROBES',[(n,round(q['metrics']['weighted_f1'],6),q['pair_auc']) for n,q in res.items()],'gate',passed,flush=True)
if __name__=='__main__':main()
