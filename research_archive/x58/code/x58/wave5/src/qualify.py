"""CPU qualification while Wave4 owns GPU. All inspected pixels from strict training folds 1–3."""
from common import *
from collections import Counter

def main():
 torch.set_num_threads(1);verify_input();raw,clean,ix=prepare();tr,_=members(4);rng=np.random.default_rng(20261127);rows=tr.groupby('label',group_keys=False).sample(n=5,random_state=43);indices=ix.get_indexer(rows.id);delta=0.;rot=0.;t=time.perf_counter();morph=[]
 import scipy.ndimage as nd
 for i,r in zip(indices,rows.itertuples()):
  a=np.asarray(raw[i]);base=normalized(a);assert np.array_equal(base,clean[i]);
  for p in PERMS:
   z=T.permute(a,p);assert z.dtype==np.uint8 and z.shape==a.shape and np.array_equal(z,a[...,list(T.PERMS[p])]);delta=max(delta,float(abs(normalized(z)-base[list(T.PERMS[p])]).max()))
  for s in (.5,1.,1.5):
   b=T.blur(a,s);assert b.dtype==np.uint8 and b.shape==a.shape;rot=max(rot,float(abs(T.blur(np.rot90(a,1).copy(),s).astype(float)-np.rot90(b,1).astype(float)).max()));g=a.astype(float).mean(2);q=b.astype(float).mean(2);g-=nd.gaussian_filter(g,4);q-=nd.gaussian_filter(q,4);corr=np.corrcoef(g.ravel(),q.ravel())[0,1];ratio=np.linalg.norm(q)/(np.linalg.norm(g)+1e-9);morph.append(dict(id=r.id,label=int(r.label),sigma=s,highpass_correlation=float(corr),highpass_energy_ratio=float(ratio)))
 assert delta<1e-6 and rot<=1
 spec=[exposure(43,e,id,'permblur') for e in range(1,81) for id in tr.id];pc=Counter(p for p,s in spec);ss=np.array([s for p,s in spec if s>0]);assert abs(1-pc['RGB']/len(spec)-.5)<.006 and abs(len(ss)/len(spec)-.3)<.006 and ss.min()>=.5 and ss.max()<=1.5;assert all(abs(pc[p]/(len(spec)-pc['RGB'])-.2)<.01 for p in PERMS);assert all(exposure(43,1,id,'perm')[0]==exposure(43,1,id,'permblur')[0] for id in tr.id);assert spec==[exposure(43,e,id,'permblur') for e in range(1,81) for id in tr.id]
 with ThreadPoolExecutor(2) as pool:
  times={}
  for p in ['baseline','perm','permblur']:
   ti=time.perf_counter();a,n,b=batch_photo(raw,clean,indices,rows.id,43,1,p,pool);times[p]=(time.perf_counter()-ti)/len(a);assert a.shape==(50,3,128,128) and a.dtype==torch.float32 and torch.isfinite(a).all()
 # A real training-side gallery, not label adjudication. Quantitative high-pass retention is a proxy only.
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,ax=plt.subplots(10,5,figsize=(11,18));
 for l in range(10):
  r=rows[rows.label.eq(l)].iloc[0];a=np.asarray(raw[ix.get_loc(r.id)]);ims=[a,T.permute(a,'BGR'),T.blur(a,.5),T.blur(a,1.),T.blur(a,1.5)]
  for j,u in enumerate(ims):ax[l,j].imshow(u);ax[l,j].set_xticks([]);ax[l,j].set_yticks([])
  ax[l,0].set_ylabel(f'{l} {r.id}',fontsize=8)
 for j,n in enumerate(['Original','BGR','σ 0.5','σ 1.0','σ 1.5']):ax[0,j].set_title(n)
 fig.tight_layout();fig.savefig(O/'qualification/augmentation_gallery.png',dpi=115);plt.close(fig);md=pd.DataFrame(morph);md.to_csv(O/'qualification/morphology_proxy.csv',index=False)
 # Match exact Dell benchmark code without importing its model/test routines: parse function AST only.
 import ast
 tree=ast.parse((O/'opus/src/ps_stageB.py').read_text());funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('seed_of','mixture_spec','transform')];ns={'np':np,'hashlib':hashlib,'T':T};exec(compile(ast.Module(body=funcs,type_ignores=[]),'opus_benchmark','exec'),ns)
 for r in rows.itertuples():
  a=np.asarray(raw[ix.get_loc(r.id)]);assert mixture(r.id)==ns['mixture_spec'](r.id) and np.array_equal(transform(a,r.id,'mixture_A'),ns['transform'](a,r.id,'mixture')) and np.array_equal(transform(a,r.id,'noise_8'),ns['transform'](a,r.id,'noise'))
 out=dict(status='PASS',strict_rows=len(strict()),n_training_sample=len(rows),permutation_counts=dict(pc),permutation_probability=1-pc['RGB']/len(spec),blur_probability=len(ss)/len(spec),sigma_min=float(ss.min()),sigma_max=float(ss.max()),sigma_mean=float(ss.mean()),permutation_preprocessed_equivalence_max_abs=delta,blur_rotation_uint8_max_abs=rot,identity_cache_exact=True,deterministic_exposure_replay=True,dell_mixture_noise_exact=True,timing_seconds_per_image=times,highpass_medians=md.groupby('sigma')[['highpass_correlation','highpass_energy_ratio']].median().to_dict(),elapsed_s=time.perf_counter()-t,limitations='High-pass correlation/energy and gallery are not proof of class preservation. Native blur can erase structure; primary matched clean and per-class metrics test that risk. No fold4 images used for qualification.')
 dump(O/'qualification/cpu.json',out);print('CPU QUALIFIED',json.dumps(out),flush=True)
if __name__=='__main__':main()
