"""Frozen-backbone probes, fitted only on each checkpoint's own training membership."""
from w6_common import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy import ndimage as nd
@torch.no_grad()
def embed(net,x,dev):
 out={i:[] for i in (6,13,20,27)};ps=[]
 for i in range(0,len(x),16):
  a=torch.from_numpy(np.array(x[i:i+16],copy=True)).to(dev);n=len(a);z=torch.cat([torch.rot90(a,k,(-2,-1)) for k in range(4)])
  for k,l in enumerate(net.encoder):
   z=l(z)
   if k in out:out[k].append(z.mean((-2,-1)).reshape(4,n,-1).mean(0).cpu().numpy())
  ps.append(net.head(z.mean((-2,-1)).reshape(4,n,-1).mean(0)).softmax(1).cpu().numpy())
 return {str(k):np.concatenate(v) for k,v in out.items()},np.concatenate(ps)
def probe(x,y):
 return make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1500,random_state=43)).fit(x,y)
def main():
 torch.set_num_threads(4);raw,clean,ix=wc.prepare();tr,va=members(4);ti=ix.get_indexer(tr.id);vi=ix.get_indexer(va.id);y=tr.label.to_numpy();v=va.label.to_numpy();dev=torch.device('cuda');res={}
 for arm in ARMS:
  d,m=wb.path_for(arm,4,43);net,_=wf.setup(43);ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False);net.load_state_dict(ck['model']);net.eval();del ck
  a,pt=embed(net,clean[ti],dev);b,pv=embed(net,clean[vi],dev);assert np.max(abs(pv-pred(arm,4,'identity')))<1e-5
  # Report clean training prediction distribution (not held-out evidence).
  r={'training_clean':metric(tr,pt),'layers':{},'head_conditions':{},'checkpoint_sha256':m['checkpoint_sha256'],'params':m['parameters']}
  for k in a:
   lr=probe(a[k],y);p=lr.predict_proba(b[k]);sel=np.isin(y,[0,7]);s=np.isin(v,[0,7]);bi=probe(a[k][sel],y[sel]==0);pair=bi.predict_proba(b[k][s])[:,1];q=metric(va,p);q.update(pair_auc=float(roc_auc_score(v[s]==0,pair)),pair_ap=float(average_precision_score(v[s]==0,pair)),feature_norm_train=float(np.linalg.norm(a[k],axis=1).mean()),feature_norm_eval=float(np.linalg.norm(b[k],axis=1).mean()),dimensions=a[k].shape[1]);r['layers'][k]=q
   if k=='27':head=lr
  # Refit only final GAP head; all benchmark conditions, no fitted normalization on evaluation.
  np.savez_compressed(O/'diagnostics'/f'{arm}_features.npz',train_ids=tr.id.to_numpy(dtype=str),eval_ids=va.id.to_numpy(dtype=str),**{'train_'+k:z for k,z in a.items()},**{'eval_'+k:z for k,z in b.items()})
  # Save explicit head parameters, no pickle dependency.
  np.savez(O/'diagnostics'/f'{arm}_head.npz',mean=head[0].mean_,scale=head[0].scale_,coef=head[1].coef_,intercept=head[1].intercept_,classes=head[1].classes_)
  for c in CONDS:
   if c=='identity':z=b['27']
   elif c.startswith('perm_'):z=embed(net,clean[vi][:,list(T.PERMS[c[5:]])],dev)[0]['27']
   elif c.startswith('rotation'):z=embed(net,np.rot90(clean[vi],int(c[8:])//90,axes=(-2,-1)).copy(),dev)[0]['27']
   else:z=embed(net,np.stack([normalized(wc.transform(np.asarray(raw[i]),id,c)) for i,id in zip(vi,va.id)]),dev)[0]['27']
   p=head.predict_proba(z);q=va[C].copy();q[PC]=p;q.to_csv(O/'metrics'/f'{arm}_refit_{c}.csv',index=False);r['head_conditions'][c]=metric(va,p)
  res[arm]=r;dump(O/'diagnostics/representation.json',res);print('PROBES',arm,[(k,round(v['pair_auc'],4),round(v['weighted_f1'],4),round(v['per_class_f1'][0],4)) for k,v in r['layers'].items()],flush=True);del net;torch.cuda.empty_cache()
 # Matched head refit decision vs original; do not tune C or thresholds.
 b=metric(va,pred('baseline',4,'identity'));r=res['mild']['head_conditions'];h=hp(4);p=pd.read_csv(O/'metrics/mild_refit_identity.csv')[PC].to_numpy();hpdelta=metric(va,(h+p)/2)['weighted_f1']-metric(va,(h+pred('baseline',4,'identity'))/2)['weighted_f1'] if h is not None else None
 g=gate(b,r['identity'],metric(va,pred('baseline',4,'mixture_A'))['weighted_f1'],r['mixture_A']['weighted_f1'],metric(va,pred('baseline',4,'blur_1.5'))['weighted_f1'],r['blur_1.5']['weighted_f1'],hpdelta)
 ps={};
 for c in ('identity','mixture_A','blur_1.5'):
  ps[c,'baseline']=pred('baseline',4,c);ps[c,'mild']=pred('mild',4,c);ps[c,'refit']=pd.read_csv(O/'metrics'/f'mild_refit_{c}.csv')[PC].to_numpy()
 bo,cl=wb.bootstrap(va,ps,with_classes=True);g['paired']={c:{'delta_ci95':np.quantile(bo[c,'refit']-bo[c,'baseline'],[.025,.975]).tolist(),'class0_delta_ci95':np.quantile(cl[c,'refit'][:,0]-cl[c,'baseline'][:,0],[.025,.975]).tolist()} for c in ('identity','mixture_A','blur_1.5')}
 dump(O/'metrics/head_gate.json',g);print('HEAD GATE',g,flush=True)
if __name__=='__main__':main()
