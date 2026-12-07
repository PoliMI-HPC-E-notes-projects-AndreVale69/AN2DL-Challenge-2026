"""Independent descriptive color/blur checks and archived optimization summaries.
Only strict approved image pixels; no fitting on evaluation images."""
from w6_common import *
from scipy import ndimage as nd
from scipy.stats import spearmanr
raw,clean,ix=wc.prepare();tr,va=members(4);rows=[]
for r in pd.concat([tr,va]).itertuples():
 a=np.asarray(raw[ix.get_loc(r.id)]);g=a.astype(np.float64).mean(2);h=g-nd.gaussian_filter(g,4);e=np.linalg.norm(h);r0=(a[...,0].astype(float)-a[...,2]).mean();rec=dict(id=r.id,label=r.label,fold=r.fold,raw_red_minus_blue=r0)
 for s in (.75,1.5):
  z=T.blur(a,s).astype(float).mean(2);v=z-nd.gaussian_filter(z,4);rec[f'raw_energy_retention_{s}']=float(np.linalg.norm(v)/(e+1e-9));rec[f'raw_highpass_corr_{s}']=float(np.corrcoef(h.ravel(),v.ravel())[0,1]) if e>0 and np.linalg.norm(v)>0 else 0.
 rows.append(rec)
d=pd.DataFrame(rows);d.to_csv(O/'diagnostics/raw_signal.csv',index=False);t=d[d.fold.ne(4)];med=t.groupby('label')[[c for c in d if c.startswith('raw_')]].median().to_dict(orient='index')
v=d[d.fold.eq(4)].set_index('id').loc[va.id].reset_index();y=va.label.to_numpy();res={};hist={}
for arm in ARMS:
 z={}
 for c in ('identity','perm_BGR','grayscale','blur_1.5'):
  p=pred(arm,4,c);p0=p[:,0];z[c]=dict(auc=float(roc_auc_score(y==0,p0)),ap=float(average_precision_score(y==0,p0)),p0_positive=float(p0[y==0].mean()),p0_negative=float(p0[y!=0].mean()),true_positive=int(((y==0)&(p.argmax(1)==0)).sum()))
 x=v.raw_red_minus_blue.to_numpy()[y==0];p=pred(arm,4,'identity')[y==0,0];z['color_assoc']={'rho':float(spearmanr(x,p).statistic),'p0_blue_half':float(p[x<=np.median(x)].mean()),'p0_red_half':float(p[x>np.median(x)].mean())};res[arm]=z
 path,m=wb.path_for(arm,4,43);a=j(path/'history.json');hist[arm]=dict(available_fields=list(a[-1]),epochs=len(a),first=a[0],last=a[-1],sampled=[{k:e.get(k) for k in ('epoch','train_loss','train_f1','weighted_f1','lr','permuted','blurred')} for e in a if e['epoch'] in (1,10,20,40,60,80)])
dump(O/'diagnostics/signal_audit.json',dict(training_raw_medians=med,output_corruption=res,history=hist,scope='strict training-side raw morphology medians; evaluation color association descriptive only; normalized-domain energy is affected by noise rescaling and not a physical structure retention measure'))
print('SIGNAL',[(n,z['identity']['auc'],z['perm_BGR']['auc'],z['color_assoc']) for n,z in res.items()],flush=True)
print('RAW RETENTION', {k:v for k,v in med.items() if k in (0,6,7)},flush=True)
