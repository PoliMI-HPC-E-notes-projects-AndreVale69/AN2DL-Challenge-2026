"""Wave 7 final competition fitting: original + mild-blur Shared C4, seed 43, HP6 2,979-image population.
User-authorized (Wave 7 prompt, 2026-11-27). No uploads, no fold-0 evaluation, no TTA/TTA-adaptation.
Training loop and photometric policy are imported unchanged from the frozen Wave 5 sources
(common.py exposure/batch_photo/normalized, robust_fit.py setup/update/rng_state/restore).
Actions: preflight | fit <policy> | infer <policy> | ensemble | verify"""
import sys,os,math,json,time,fcntl,platform,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
W5=ROOT/'outputs/runs/x58/wave5_overnight_robustness_20261126'
sys.path.insert(0,str(W5/'src'));sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'src/x58/wave2'))
import common as wc
import robust_fit as wf
from common import sha,j,dump,now,np,pd,torch,Image,train
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import f1_score
from predict_release import preprocess,predict_batch
from dell_wave4_contract import template,checked_probs
O=ROOT/'outputs/runs/x58/independent_submission_v2_dual_20261127';V1=ROOT/'outputs/runs/x58/independent_submission_v1'
PC=[f'p{i}' for i in range(10)];SEED=43;POL={'original':'baseline','mild':'mild'}
HP6_SHA='dd19cf10197e9d7600c27748cfa5eb024f59ad69145597526c3a27f35856d797'
EXCL={'train_00284','train_00713','train_00854','train_00944','train_01821','train_02152'}
SRC=[Path(__file__).resolve(),W5/'src/common.py',W5/'src/robust_fit.py',W5/'opus/src/ps_transforms.py',W5/'configs/protocol.json',ROOT/'src/x58/train.py',ROOT/'src/x58/models.py',ROOT/'src/x58/wave2/predict_release.py',ROOT/'src/dell_wave4_contract.py',ROOT/'src/galaxy_features.py',ROOT/'src/x58/wave4/train_strict.py']
def source_hashes():return {str(p.relative_to(ROOT)):sha(p) for p in SRC}
def lock(name):
 f=open(O/f'.{name}.lock','w')
 try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise SystemExit(f'DUPLICATE RUN BLOCKED: {name}')
 return f
def population():
 p=O/'manifest/final_train.csv';assert sha(p)==HP6_SHA;d=pd.read_csv(p);v1=pd.read_csv(V1/'final_train.csv')
 assert len(d)==2979 and d.id.is_unique and set(d.label)==set(range(10)) and not set(d.id)&EXCL
 assert v1[~v1.id.isin(EXCL)].reset_index(drop=True).equals(d) and set(v1.id)-set(d.id)==EXCL
 return d
def caches(d):
 raw_p=O/'cache/raw_final.npy';cl_p=O/'cache/clean128_final.npy';meta=O/'cache/cache.json'
 if not meta.exists():
  (O/'cache').mkdir(exist_ok=True);v1c=np.load(V1/'cache/v1_128_innerall_clean_train.npy',mmap_mode='r');v1=pd.read_csv(V1/'final_train.csv');keep=np.flatnonzero(~v1.id.isin(EXCL).to_numpy())
  raw=np.lib.format.open_memmap(raw_p.with_suffix('.partial.npy'),mode='w+',dtype=np.uint8,shape=(len(d),256,256,3));cl=np.lib.format.open_memmap(cl_p.with_suffix('.partial.npy'),mode='w+',dtype=np.float32,shape=(len(d),3,128,128));mx=0.
  for i,id in enumerate(d.id):
   with Image.open(ROOT/'data/train'/f'{id}.png') as im:r=np.asarray(im.convert('RGB'))
   raw[i]=r;z=wc.normalized(r);cl[i]=z;mx=max(mx,float(np.abs(z-v1c[keep[i]]).max()))
  assert mx==0.,mx;raw.flush();cl.flush();del raw,cl;raw_p.with_suffix('.partial.npy').rename(raw_p);cl_p.with_suffix('.partial.npy').rename(cl_p)
  dump(meta,dict(raw_sha256=sha(raw_p),clean_sha256=sha(cl_p),membership_sha256=HP6_SHA,max_abs_vs_v1_cache=mx))
 m=j(meta);assert m['membership_sha256']==HP6_SHA and sha(raw_p)==m['raw_sha256'] and sha(cl_p)==m['clean_sha256']
 return np.load(raw_p,mmap_mode='r'),np.load(cl_p,mmap_mode='r')
def preflight():
 d=population();c=wc.reference_config();assert c['epochs']==80 and c['seed']==43 and c['effective_batch']==64 and c['micro']==16
 assert wc.P['policies']['mild']=={'perm':.5,'blur':.15,'sigma':[.5,1.]} and wc.P['policies']['baseline']=={'perm':0,'blur':0}
 for line in (W5/'opus/SHA256SUMS').read_text().splitlines():h,n=line.split(maxsplit=1);assert sha(W5/'opus'/n)==h
 # The mild component's frozen fold runs must have been produced by the same source files we import now.
 for f in (4,):
  mc=j(W5/'runs'/f'mild_seed43_fold{f}/metadata.json')['config'];assert all(sha(W5/'src'/n)==h for n,h in mc['wave5_source_hashes'].items()) and mc['opus_transforms_sha256']==sha(W5/'opus/src/ps_transforms.py')
  assert {k:mc['reference_recipe'][k] for k in ('peak_lr','weight_decay','warmup_epochs','label_smoothing','max_shift','size')}=={k:c[k] for k in ('peak_lr','weight_decay','warmup_epochs','label_smoothing','max_shift','size')}
 raw,cl=caches(d);t=template();assert len(t)==14736 and set(t.id)=={p.stem for p in (ROOT/'data/test').glob('*.png')}
 # Photometric realisation check: identical draws across policies, rates near nominal on the final population.
 st={}
 for pol in ('baseline','mild'):
  sp=[wc.exposure(SEED,ep,id,pol) for ep in (1,40,80) for id in d.id];st[pol]=dict(perm_rate=float(np.mean([p!='RGB' for p,s in sp])),blur_rate=float(np.mean([s>0 for p,s in sp])),sigma_min=float(min([s for p,s in sp if s>0],default=0)),sigma_max=float(max([s for p,s in sp if s>0],default=0)))
 assert st['baseline']['perm_rate']==0 and st['baseline']['blur_rate']==0 and abs(st['mild']['perm_rate']-.5)<.02 and abs(st['mild']['blur_rate']-.15)<.02 and .5<=st['mild']['sigma_min'] and st['mild']['sigma_max']<=1.
 m,dev=wf.setup(SEED);n=sum(p.numel() for p in m.parameters())
 with ThreadPoolExecutor(4) as pool:xb,np_,nb=wc.batch_photo(raw,cl,np.arange(64),d.id.iloc[:64],SEED,1,'mild',pool)
 assert torch.isfinite(xb).all() and xb.shape==(64,3,128,128);torch.cuda.reset_peak_memory_stats();opt=torch.optim.AdamW(m.parameters(),lr=c['peak_lr'],weight_decay=c['weight_decay']);m.train();wf.update(m,opt,train.augment(xb,c['max_shift']),torch.tensor(d.label.iloc[:64].to_numpy()),dev);peak=torch.cuda.max_memory_allocated()/2**20
 rep=dict(status='PASS',utc=now(),train_n=len(d),membership_sha256=HP6_SHA,hp6_manifest_sha256_match=True,excluded=sorted(EXCL),fold_counts={int(k):int(v) for k,v in d.fold.value_counts().items()},class_counts={int(k):int(v) for k,v in d.label.value_counts().sort_index().items()},reference_config=c,policies={k:wc.P['policies'][v] for k,v in POL.items()},photometric_realisation=st,parameters=n,smoke_peak_allocated_mib=peak,smoke_batch_permuted=np_,smoke_batch_blurred=nb,official_test_n=len(t),sample_sha256=sha(ROOT/'data/sample_submission.csv'),source_hashes=source_hashes(),cache=j(O/'cache/cache.json'),environment=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),numpy=np.__version__,pandas=pd.__version__,commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()),rules_checked='Kaggle rules: provided data only (satisfied); logbook 2026-11-27 checked, no constraint on final fitting',authorization='Wave 7 prompt authorises final original+mild seed43 fitting and test inference; no upload; fold0 never evaluated')
 assert n==584170;dump(O/'preflight.json',rep);print('PREFLIGHT PASS',json.dumps({k:rep[k] for k in ('train_n','parameters','smoke_peak_allocated_mib','photometric_realisation')}),flush=True)
def verify():
 p=j(O/'preflight.json');assert p['status']=='PASS' and p['source_hashes']==source_hashes() and p['membership_sha256']==HP6_SHA;d=population();return p,d
def fit(name):
 policy=POL[name];p,d=verify();lk=lock('fit_'+name);r=O/f'{name}_seed{SEED}';r.mkdir(exist_ok=True)
 if (r/'training_complete.json').exists():print('ALREADY COMPLETE',name);return
 c=p['reference_config'];raw,cl=caches(d);yt=torch.tensor(d.label.to_numpy());m,dev=wf.setup(SEED);steps=math.ceil(len(d)/64)
 opt=torch.optim.AdamW(m.parameters(),lr=c['peak_lr'],weight_decay=c['weight_decay']);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:train.lr_at(s,80*steps,c['warmup_epochs']*steps));g=torch.Generator().manual_seed(SEED)
 cfg=dict(component=name,policy=policy,augmentation=wc.P['policies'][policy],seed=SEED,epochs=80,architecture='Shared C4 (multiview)',parameters=584170,train_n=len(d),membership_sha256=HP6_SHA,fold0_included_training_only=True,evaluation=None,checkpoint_selection='fixed epoch 80',reference_recipe=c,augmentation_stage='256px uint8 blur -> permute -> noise-normalise/asinh/box-resize; unblurred permutations applied as exact channel index on clean tensor; then dihedral+shift geometry (torch RNG)',rng=wc.P['rng'],inference='ordinary internal C4, no TTA',source_hashes=p['source_hashes'],preflight_sha256=sha(O/'preflight.json'))
 if (r/'config.json').exists():assert j(r/'config.json')==cfg
 else:dump(r/'config.json',cfg);d.to_csv(r/'train_ids.csv',index=False);assert sha(r/'train_ids.csv')==HP6_SHA
 hist=[];start=1;elapsed=0.;upd=exp=0
 if (r/'last.pt').exists():
  ck=torch.load(r/'last.pt',map_location='cpu',weights_only=False);assert ck['config']==cfg;m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);wf.restore(ck,g);hist=ck['history'];start=ck['epoch']+1;elapsed=ck['elapsed_s'];upd=hist[-1]['optimizer_updates'];exp=hist[-1]['exposures'];del ck;print('RESUME',name,start,flush=True)
 t0=time.perf_counter()
 with ThreadPoolExecutor(4) as pool:
  for ep in range(start,81):
   rs=wc.resource();assert rs['free_gib']>=25 and rs['gpu_temp']<=82,rs;m.train();t=time.perf_counter();perm=torch.randperm(len(d),generator=g);ls=0.;pr=[];ys=[];ph=0.;np_=nb_=0;torch.cuda.reset_peak_memory_stats()
   for j0 in range(0,len(perm),64):
    ids=perm[j0:j0+64].numpy();t1=time.perf_counter();xb,a,b=wc.batch_photo(raw,cl,ids,d.id.iloc[ids],SEED,ep,policy,pool);ph+=time.perf_counter()-t1;np_+=a;nb_+=b
    xb=train.augment(xb,c['max_shift']);loss,q,z=wf.update(m,opt,xb,yt[ids],dev);ls+=loss;pr.extend(q);ys.extend(z);sched.step();upd+=1;exp+=len(ids)
   train.sync(dev);row=dict(epoch=ep,train_loss=ls/len(d),train_f1=f1_score(ys,pr,average='weighted',zero_division=0),lr=opt.param_groups[0]['lr'],train_s=time.perf_counter()-t,photo_s=ph,permuted=np_,blurred=nb_,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,optimizer_updates=upd,exposures=exp,resource=rs);hist.append(row)
   train.save(r/'last.pt',dict(model=train.cpu_state(m),config=cfg,epoch=ep,history=hist,elapsed_s=elapsed+time.perf_counter()-t0,optimizer=opt.state_dict(),scheduler=sched.state_dict(),**wf.rng_state(g)));dump(r/'history.json',hist);print(name,json.dumps({k:v for k,v in row.items() if k!='resource'}),'temp',rs['gpu_temp'],flush=True)
   if ep in (20,40,60):train.save(r/f'epoch{ep}.pt',dict(model=train.cpu_state(m),epoch=ep,config=cfg))
 assert upd==steps*80 and exp==len(d)*80 and len(hist)==80 and all(math.isfinite(h['train_loss']) for h in hist)
 dump(r/'training_complete.json',dict(component=name,seed=SEED,epoch=80,parameters=584170,train_n=len(d),runtime_s=elapsed+time.perf_counter()-t0,final_training_loss=hist[-1]['train_loss'],peak_gpu_mib=max(h['peak_allocated_mib'] for h in hist),permuted_exposures=sum(h['permuted'] for h in hist),blurred_exposures=sum(h['blurred'] for h in hist),checkpoint_sha256=sha(r/'last.pt'),config_sha256=sha(r/'config.json'),history_sha256=sha(r/'history.json'),training_membership_sha256=HP6_SHA,utc=now()));print('TRAIN COMPLETE',name,flush=True)
def publish(name,prob,prov):
 t=template();assert prob.shape==(14736,10) and np.isfinite(prob).all() and (prob>=0).all() and np.allclose(prob.sum(1),1,atol=1e-5,rtol=0);dest=O/'validated_candidate'/name;tmp=dest.with_name('.'+name+'.partial');assert not dest.exists();tmp.mkdir(parents=True,exist_ok=True)
 f=t[['id']].copy();f[PC]=prob;f.to_csv(tmp/'probabilities.csv',index=False);s=t[['id']].copy();s['label']=prob.argmax(1);s.to_csv(tmp/'submission.csv',index=False)
 q=checked_probs(tmp/'probabilities.csv',t.id);csv=pd.read_csv(tmp/'submission.csv');assert list(csv)==['id','label'] and csv.id.equals(t.id) and csv.id.is_unique and len(csv)==14736 and pd.api.types.is_integer_dtype(csv.label) and csv.label.between(0,9).all() and np.array_equal(csv.label,q.argmax(1))
 prov.update(probabilities_sha256=sha(tmp/'probabilities.csv'),submission_sha256=sha(tmp/'submission.csv'),rows=len(t),class_order=list(range(10)),valid=True,uploaded=False,predicted_class_counts={int(k):int(v) for k,v in csv.label.value_counts().sort_index().items()},utc=now());dump(tmp/'provenance.json',prov)
 dump(tmp/'submission_validation.json',dict(valid=True,rows=len(t),unique_ids=True,exact_sample_order=True,class_order=list(range(10)),finite=True,nonnegative=True,normalized_atol=1e-5,labels_argmax=True,uploaded=False,submission_sha256=prov['submission_sha256'],probabilities_sha256=prov['probabilities_sha256']));tmp.rename(dest);print('CANDIDATE VALID',name,prov['submission_sha256'],flush=True)
def run_infer(r):
 ck=torch.load(r/'last.pt',map_location='cpu',weights_only=False);assert ck['epoch']==80;dev=torch.device('cuda');m=wc.model('baseline').to(dev);m.load_state_dict(ck['model']);m.eval();t=template();pp=[]
 for k in range(0,len(t),16):
  fr=[]
  for id in t.id.iloc[k:k+16]:
   with Image.open(ROOT/'data/test'/f'{id}.png') as im:fr.append(preprocess(im))
  pp.append(predict_batch(m,torch.from_numpy(np.stack(fr)).to(dev),'ordinary',True).cpu().numpy())
 return np.concatenate(pp).astype(np.float64)
def infer(name):
 p,d=verify();lk=lock('infer_'+name);r=O/f'{name}_seed{SEED}';a=j(r/'training_complete.json');assert a['checkpoint_sha256']==sha(r/'last.pt');torch.set_num_threads(4)
 # The Wave 2 preprocess must equal the training-cache normalisation on train images.
 with Image.open(ROOT/'data/train'/f'{d.id.iloc[0]}.png') as im:assert np.array_equal(preprocess(im),wc.normalized(np.asarray(im.convert('RGB'))))
 t0=time.perf_counter();p1=run_infer(r);s1=time.perf_counter()-t0;p2=run_infer(r);det=float(np.abs(p1-p2).max());assert det<1e-6,det
 publish(f'{name}_seed{SEED}',p1,dict(component=name,seed=SEED,policy=POL[name],augmentation=wc.P['policies'][POL[name]],inference='ordinary internal C4; no TTA',checkpoint_sha256=a['checkpoint_sha256'],training_config_sha256=a['config_sha256'],training_membership_sha256=HP6_SHA,sample_sha256=p['sample_sha256'],source_hashes=p['source_hashes'],inference_s=s1,deterministic_rerun_max_abs=det))
def ensemble():
 p,d=verify();t=template();pr=[];pp=[]
 for n in ('original','mild'):
  r=O/'validated_candidate'/f'{n}_seed{SEED}';a=j(r/'provenance.json');assert a['probabilities_sha256']==sha(r/'probabilities.csv') and a['training_membership_sha256']==HP6_SHA;pp.append(checked_probs(r/'probabilities.csv',t.id));pr.append(a)
 q=.5*pp[0]+.5*pp[1];publish('dual_seed43',q,dict(members=['original_seed43','mild_seed43'],weights=[.5,.5],policy='equal probability average, fixed a priori (Wave 6 dual)',member_provenance=pr,training_membership_sha256=HP6_SHA))
def manifest():
 files=sorted(x for x in O.rglob('*') if x.is_file() and 'cache' not in x.parts and not x.name.startswith('.') and x.name!='SHA256SUMS')
 (O/'SHA256SUMS').write_text(''.join(f'{sha(x)}  {x.relative_to(O)}\n' for x in files));print('MANIFEST',len(files))
if __name__=='__main__':
 a=sys.argv[1];assert a in ('preflight','fit','infer','ensemble','manifest');globals()[a](*sys.argv[2:])
