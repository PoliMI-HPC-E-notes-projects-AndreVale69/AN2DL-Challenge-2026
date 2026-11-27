from w6_common import *
_,a=members(4);y=a.label.to_numpy();out={}
for c in CONDS:
 b=pred('baseline',4,c);m=pred('mild',4,c);d=(b+m)/2;res={}
 for name,p in [('mild',m),('dual',d)]:
  u=b.argmax(1);v=p.argmax(1);aa=u==y;bb=v==y;g=a.safety_guard.to_numpy()[y==0];families,ix=np.unique(g,return_inverse=True);t=np.zeros((len(families),3),np.int32);np.add.at(t[:,0],ix,1);np.add.at(t[:,1],ix,aa[y==0].astype(int));np.add.at(t[:,2],ix,bb[y==0].astype(int));rng=np.random.default_rng(20261127);s=t[rng.integers(len(t),size=(2000,len(t)))].sum(1);delta=(s[:,2]-s[:,1])/s[:,0]
  res[name]=dict(agreement=float((u==v).mean()),rescued=int((~aa&bb).sum()),harmed=int((aa&~bb).sum()),error_correlation=float(np.corrcoef(aa.astype(float),bb.astype(float))[0,1]),class0_recall_delta_ci95=np.quantile(delta,[.025,.975]).tolist(),per_class={str(k):dict(support=int((y==k).sum()),rescued=int(((y==k)&~aa&bb).sum()),harmed=int(((y==k)&aa&~bb).sum())) for k in range(10)})
 out[c]=res
dump(O/'diagnostics/dual_complementarity.json',out)
for c in ('identity','blur_1.5','mixture_A'):print(c,out[c]['dual'])
