"""Training-side morphology tests, nested original folds 1–3 only. No holdout or test fitting."""
from audit import *
import time,math
from scipy import ndimage as nd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from geometry import polar
import galaxy_features as gf
from scipy.stats import spearmanr

def normalized(rgb,n):
 x=gf.asinh_stretch(gf.normalise(rgb,mode='noise'),3.).astype(np.float32)
 if n==128:x=x.reshape(128,2,128,2,3).mean((1,3))
 return torch.from_numpy(x.transpose(2,0,1).copy())[None]
def corr(a,b):
 a=np.asarray(a).ravel();b=np.asarray(b).ravel();a=a-a.mean();b=b-b.mean();return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-10))
def features(z):
 # Log-polar radial/azimuthal spectrum. Winding proxy is slope of angular phase across log r,
 # not a physical pitch measurement unless a coherent mode is actually present.
 p=z[0,0].numpy();a=p-p.mean(1,keepdims=True);f=np.fft.rfft(a,axis=1)/a.shape[1];out={}
 for k in range(4):
  sl=slice(k*8,(k+1)*8);out[f'radial_mean_{k}']=float(p[sl].mean());out[f'radial_std_{k}']=float(p[sl].std())
  for m in range(1,5):out[f'angular_m{m}_r{k}']=float(np.abs(f[sl,m]).mean())
 rr=np.linspace(math.log(1.5),math.log(60),32);sel=np.arange(5,28);slopes=np.linspace(-18,18,73)
 for m in (1,2,3,4):
  c=f[sel,m];amp=np.abs(c);phase=np.exp(-1j*slopes[:,None]*rr[sel][None]);score=np.abs(phase@c)/(amp.sum()+1e-8);i=int(score.argmax());out[f'm{m}_coherence']=float(score[i]);out[f'm{m}_slope']=float(abs(slopes[i]));out[f'm{m}_pitch_proxy']=float(np.degrees(np.arctan(m/max(abs(slopes[i]),.5))));out[f'm{m}_amplitude']=float(amp.mean())
 out['angular_asymmetry']=float(np.abs(p-np.roll(p,32,axis=1)).mean()/(np.abs(p).mean()+1e-6));return out

def getrow(row):
 x=np.asarray(Image.open(ROOT/'data/train'/f'{row.id}.png').convert('RGB'));assert x.shape==(256,256,3);old=gf.extract_features(x);old={k:v for k,v in old.items() if not k.startswith(('psd_','hog_'))};z=normalized(x,128);p,c=polar(z);q=features(p);return {**{k:getattr(row,k) for k in ['id','label','fold','safety_guard']},**{f'old_{k}':v for k,v in old.items()},**{f'geo_{k}':v for k,v in q.items()}}

def robustness(rows):
 # Fixed stratified subset of eligible training-side images only; no evaluation-guided transform choice.
 rng=np.random.default_rng(20261126);a=rows.groupby('label',group_keys=False).sample(n=8,random_state=20261126);out=[];gallery=[]
 for r in a.itertuples():
  rgb=np.asarray(Image.open(ROOT/'data/train'/f'{r.id}.png').convert('RGB'));x=normalized(rgb,128);z,c=polar(x);v=z[0,0].numpy();ar=v-v.mean(1,keepdims=True);rot=polar(torch.rot90(x,1,(-2,-1)))[0][0,0].numpy();rot-=rot.mean(1,keepdims=True);rotc=max(corr(ar,np.roll(rot,16,axis=1)),corr(ar,np.roll(rot,-16,axis=1)));center=polar(x,offset=(2,2))[0][0,0].numpy();center-=center.mean(1,keepdims=True);fixed=polar(x,center='image')[0][0,0].numpy();fixed-=fixed.mean(1,keepdims=True);native=polar(normalized(rgb,256))[0][0,0].numpy();native-=native.mean(1,keepdims=True);lin=polar(x,log=False)[0][0,0].numpy();
  transformations={'channel_permutation':rgb[...,::-1].copy(),'gain_1_3':np.clip(rgb.astype(float)*1.3,0,255).astype(np.uint8),'blur_sigma1_5':nd.gaussian_filter(rgb.astype(float),(1.5,1.5,0)).astype(np.uint8),'noise_sd5':np.clip(rgb.astype(float)+rng.normal(0,5,rgb.shape),0,255).astype(np.uint8)};rec=dict(id=r.id,label=int(r.label),rotation_corr=rotc,center_shift_corr=corr(ar,center),fixed_center_corr=corr(ar,fixed),native128_corr=corr(ar,native),center_offset=float(c.norm()));
  for n,u in transformations.items():
   zz=polar(normalized(u,128))[0][0,0].numpy();zz-=zz.mean(1,keepdims=True);rec[n+'_corr']=corr(ar,zz)
  out.append(rec)
  if not any(vv[0]==r.label for vv in gallery):gallery.append((int(r.label),r.id,rgb,lin,v,ar))
 df=pd.DataFrame(out);df.to_csv(O/'diagnostic_robustness.csv',index=False);import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,ax=plt.subplots(len(gallery),4,figsize=(11,2.0*len(gallery)),squeeze=False)
 for i,(cl,id,im,lin,lp,res) in enumerate(gallery):
  ax[i,0].imshow(im);ax[i,0].set_ylabel(f'{cl}: {id}',fontsize=8);ax[i,1].imshow(lin,aspect='auto',cmap='gray');ax[i,2].imshow(lp,aspect='auto',cmap='gray');ax[i,3].imshow(res,aspect='auto',cmap='coolwarm')
  for z in ax[i]:z.set_xticks([]);z.set_yticks([])
 for j,n in enumerate(['Original','Linear polar','Log-polar','Azimuthal residual']):ax[0,j].set_title(n)
 fig.tight_layout();fig.savefig(O/'morphology_gallery.png',dpi=130);plt.close(fig);return {k:float(df[k].median()) for k in df if k.endswith('_corr') or k=='center_offset'}

def main():
 torch.set_num_threads(2);t=time.perf_counter();rows=pd.read_csv(O/'strict_manifest.csv');rows=rows[rows.fold.isin([1,2,3])].reset_index(drop=True);assert len(rows)==1579 and rows.safety_guard.nunique()==1572
 # Geometry descriptors computed from strictly eligible images only. No transform fit on all folds.
 out=[]
 for i,r in enumerate(rows.itertuples()):
  out.append(getrow(r))
  if (i+1)%100==0:print('FEATURES',i+1,len(rows),flush=True)
 d=pd.DataFrame(out);assert np.isfinite(d.select_dtypes('number')).all().all();d.to_csv(O/'training_diagnostics_features.csv',index=False);y=d.label.to_numpy();old=[k for k in d if k.startswith('old_')];geo=[k for k in d if k.startswith('geo_')];spec={'legacy_scalar':old,'geometry_only':geo,'legacy_plus_geometry':old+geo};pred={};pair={};fold_metrics={};
 for name,cols in spec.items():
  pp=np.zeros((len(d),10));fold_metrics[name]={}
  for f in (1,2,3):
   tr=d.fold.ne(f);va=~tr;clf=HistGradientBoostingClassifier(max_iter=150,learning_rate=.06,max_leaf_nodes=31,l2_regularization=1,early_stopping=False,random_state=43);clf.fit(d.loc[tr,cols],y[tr]);assert np.array_equal(clf.classes_,np.arange(10));pp[va]=clf.predict_proba(d.loc[va,cols]);fold_metrics[name][str(f)]=metrics(y[va],pp[va])['weighted_f1']
  pred[name]=pp
 for name,cols in {'legacy_pitch':['old_pitch_inner','old_pitch_outer'],'asymmetry':['old_asymmetry'],'geometry':geo,'legacy_scalar':old,'legacy_plus_geometry':old+geo}.items():
  pair[name]={}
  for ca,cb in [(0,7),(6,7)]:
   q=d[d.label.isin([ca,cb])].reset_index(drop=True);p=np.zeros(len(q));target=q.label.eq(cb).astype(int).to_numpy()
   for f in (1,2,3):
    tr=q.fold.ne(f);va=~tr;model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=43));model.fit(q.loc[tr,cols],target[tr]);p[va]=model.predict_proba(q.loc[va,cols])[:,1]
   pair[name][f'{ca}_{cb}']=float(roc_auc_score(target,p))
 rob=robustness(rows);m={k:metrics(y,p) for k,p in pred.items()};gain=m['legacy_plus_geometry']['weighted_f1']-m['legacy_scalar']['weighted_f1'];gate=j(O/'protocol.json')['diagnostic_gate'];qual=(gain>=gate['min_nested_feature_fusion_f1_gain'] or pair['geometry']['6_7']>=gate['min_pair_auc'] or pair['geometry']['0_7']>=gate['min_pair_auc']) and rob['rotation_corr']>=gate['min_polar_rotation_correlation'] and rob['center_shift_corr']>=gate['min_center_shift_correlation'];
 # Descriptive correlations to existing OOF margin, not fit/promotion evidence because historical fits used different population.
 h=pd.read_csv(ROOT/'outputs/runs/x58/wave3/analysis/seed43/hp4_x58_42_43.csv').set_index('id').loc[d.id,PC].to_numpy();margin=h[np.arange(len(y)),y]-np.max(np.where(np.eye(10)[y].astype(bool),-1,h),axis=1);correlations={k:float(spearmanr(d[k],margin).statistic) for k in ['old_asymmetry','old_pitch_inner','geo_m2_pitch_proxy','geo_m2_coherence','geo_angular_asymmetry']};summary=dict(n=len(d),groups=int(d.safety_guard.nunique()),nested_metrics=m,fold_metrics=fold_metrics,pair_auc=pair,robustness=rob,legacy_fusion_gain=gain,gate=bool(qual),gate_definition=gate,margin_correlations=correlations,seconds=time.perf_counter()-t,limitations=['All descriptors are empirical proxies; no calibrated physical pitch angle ground truth.','Correlation uses historical predictions only for description; strict training-only nested probes determine the gate.','No deprojection or center-rule tuning on fold4.','Native/128 correlation is a representation diagnostic, not a high-resolution training comparison.'])
 dump(O/'diagnostics.json',summary);print('DIAGNOSTICS',json.dumps({k:summary[k] for k in ('pair_auc','robustness','legacy_fusion_gain','gate','seconds')}),flush=True)
if __name__=='__main__':main()
