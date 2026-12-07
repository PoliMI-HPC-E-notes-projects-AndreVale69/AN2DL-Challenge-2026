"""Training-side colour/structure probes and descriptive morphology diagnostics, no label corrections."""
from w6_common import *
from scipy import ndimage as nd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
def feat(a):
 x=normalized(a).astype(float);g=x.mean(0);mask=g>np.quantile(g,.8);rgb=x[:,mask];s=rgb.mean(1);r=s/(s.sum()+1e-8);v=np.std(rgb,axis=1);center=g[48:80,48:80];outer=g.copy();outer[48:80,48:80]=np.nan
 h=g-nd.gaussian_filter(g,2);return np.r_[r,v,np.mean(np.abs(rgb[0]-rgb[1])),np.mean(np.abs(rgb[1]-rgb[2])),np.mean(np.abs(g-np.rot90(g,2)))/(np.mean(abs(g))+1e-8),np.std(g),np.mean(abs(h)),np.linalg.norm(h),np.mean(center),np.nanmean(outer),mask.sum()]
def main():
 torch.set_num_threads(1);raw,clean,ix=wc.prepare();a=strict();tr=a[a.fold.isin([1,2,3])].reset_index(drop=True);rows=[]
 for r in tr.itertuples():
  x=np.asarray(raw[ix.get_loc(r.id)]);b=feat(x);u=feat(T.blur(x,.75));v=feat(T.blur(x,1.5));rows.append(dict(id=r.id,label=r.label,fold=r.fold,**{f'f{i}':z for i,z in enumerate(b)},energy075=u[11]/max(b[11],1e-8),energy15=v[11]/max(b[11],1e-8),asym075=u[8]-b[8],asym15=v[8]-b[8]))
 d=pd.DataFrame(rows);d.to_csv(O/'diagnostics/colour_structure.csv',index=False);results={}
 for name,cols in [('colour',[f'f{i}' for i in range(8)]),('structure',[f'f{i}' for i in range(8,15)]),('combined',[f'f{i}' for i in range(15)])]:
  q=d[d.label.isin([0,7])].reset_index(drop=True);y=q.label.eq(0).to_numpy();p=np.zeros(len(q))
  for f in (1,2,3):
   tr=q.fold.ne(f);va=~tr;lr=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=43)).fit(q.loc[tr,cols],y[tr]);p[va]=lr.predict_proba(q.loc[va,cols])[:,1]
  results[name]=dict(pair_auc=float(roc_auc_score(y,p)),pair_ap=float(average_precision_score(y,p)))
 summary=d.groupby('label')[['energy075','energy15','asym075','asym15']].median().to_dict(orient='index');dump(O/'diagnostics/colour_summary.json',dict(probes=results,blur_medians=summary,scope='strict training-side folds1–3; descriptive proxies, not physical morphology labels'));print('COLOUR',results,'BLUR',summary,flush=True)
if __name__=='__main__':main()
