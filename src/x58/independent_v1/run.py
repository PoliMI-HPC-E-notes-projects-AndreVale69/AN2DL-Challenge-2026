"""User-authorized clean full-data fitting and independent test prediction. No uploads."""
import sys,os,math,json,time,random,platform,subprocess,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'src/x58/wave2'))
import numpy as np,pandas as pd,torch
from sklearn.metrics import f1_score
from PIL import Image
from predict_release import preprocess,predict_batch,make,train
from dell_wave4_contract import clean,template,checked_probs,require,sha
from fit_release import approved_paths
O=ROOT/'outputs/runs/x58/independent_submission_v1'; W=ROOT/'outputs/runs/x58/wave2'; REF=W/'raw/shared_fold1_seed42'; SRC=Path(__file__).resolve(); PC=[f'p{i}' for i in range(10)]
def atomic_json(p,x): train.dump(p,x)
def source_hashes():
 paths=[SRC,ROOT/'src/dell_gate_x58_native_v2.py',ROOT/'src/dell_wave4_contract.py',ROOT/'src/galaxy_features.py',ROOT/'src/x58/wave2/predict_release.py',ROOT/'src/x58/wave2/export_fixed.py',ROOT/'src/x58/wave2/fit_release.py',ROOT/'src/x58/train.py',ROOT/'src/x58/models.py',ROOT/'src/x58/architectures/symmetry.py',ROOT/'src/x58/architectures/run_variant.py']
 return {str(p.relative_to(ROOT)):sha(p) for p in paths}
def config():
 c=json.loads((REF/'config.json').read_text()); assert c['arch']=='multiview' and c['size']==128 and c['epochs']==80 and c['micro']==16 and c['effective_batch']==64 and c['precision']=='fp32' and c['class_order']==list(range(10)) and c['manifest_hashes']==train.HASHES
 for f,h in c['code_hashes'].items():assert sha(ROOT/'src/x58'/f)==h
 for f,h in json.loads((REF/'architecture_source.json').read_text()).items():assert sha(ROOT/'src/x58/architectures'/f)==h
 return c
def membership():
 c=config(); approved_paths(ROOT/list(train.HASHES)[1],ROOT/list(train.HASHES)[0]);train.selection(4)
 # Preserve research manifest row order, not sorted adapter order.
 m=pd.read_csv(ROOT/list(train.HASHES)[1]); d=m[~m.grey & ~m.blank & m.overlay_decision.eq('clean')][['id','label','fold','group']].reset_index(drop=True); q=clean(); assert d.sort_values('id').reset_index(drop=True).equals(q) and len(d)==2985 and d.id.is_unique and set(d.label)==set(range(10));return d

def preflight():
 c=config();d=membership();d.to_csv(O/'final_train.csv',index=False);t=template();assert set(t.id)=={p.stem for p in (ROOT/'data/test').glob('*.png')};
 torch.set_num_threads(4); dev=torch.device('cuda'); m=make('multiview').to(dev); assert sum(p.numel() for p in m.parameters())==584170
 cp=ROOT/'outputs/runs/x58/X58-010_shared_c4_128_seed42/last.pt';assert sha(cp)=='8c3db2a845dc902e821728f5bb1fbb760649bde55cd1e7f0e56e20e3384199bc';ck=torch.load(cp,map_location='cpu',weights_only=False);assert ck['epoch']==80;m.load_state_dict(ck['model']);m.eval()
 # Compare native adapter's actual input and forward code with original cached preprocessing and saved predictions.
 import dell_gate_x58_native_v2 as adapter
 _,va=train.selection(4); ids=va.id.iloc[:8]; x=adapter.raw(ids,'development');train.OUT=W/'raw';cached=train.cache(va,128,4,'val'); ref=torch.from_numpy(np.array(cached[:8],copy=True)); assert torch.equal(x,ref)
 x=x.to(dev); q=adapter.predict_batch(m,x,'ordinary',True).cpu().numpy(); old=pd.read_csv(W/'fold4/X58-010_shared_c4_128_seed42/ordinary.csv').set_index('id').loc[ids,PC].to_numpy(); delta=float(np.max(abs(q-old))); rot=max(float(np.max(abs(q-predict_batch(m,torch.rot90(x,k,(-2,-1)),'ordinary',True).cpu().numpy()))) for k in range(4));assert delta<1e-5 and rot<1e-5
 # Test original optimizer update and checkpoint restore on permitted development fixtures.
 torch.manual_seed(42); sm=make('multiview').to(dev);opt=torch.optim.AdamW(sm.parameters(),lr=c['peak_lr'],weight_decay=c['weight_decay']); sm.train();z=train.augment(ref[:4],c['max_shift']).to(dev); y=torch.tensor(va.label.iloc[:4].to_numpy(),device=dev);loss=torch.nn.functional.cross_entropy(sm(z),y,label_smoothing=c['label_smoothing']);loss.backward();assert all(torch.isfinite(p.grad).all() for p in sm.parameters() if p.grad is not None);opt.step();sm.eval(); other=make('multiview').to(dev);other.load_state_dict(train.cpu_state(sm));other.eval();restore=float((predict_batch(sm,x,'ordinary',True)-predict_batch(other,x,'ordinary',True)).abs().max());assert restore<1e-6
 report=dict(status='PASS',reference_config=c,reference_config_sha256=sha(REF/'config.json'),source_hashes=source_hashes(),membership_sha256=sha(O/'final_train.csv'),train_n=len(d),fold_counts={int(k):int(v) for k,v in d.fold.value_counts().items()},class_counts={int(k):int(v) for k,v in d.label.value_counts().items()},official_test_n=len(t),sample_sha256=sha(ROOT/'data/sample_submission.csv'),parameters=584170,checkpoint_replay_delta=delta,rotation_max_delta=rot,restore_max_delta=restore,adapter_preprocessing_exact=True,synthetic_optimizer_update_loss=float(loss.item()),environment=dict(python=platform.python_version(),torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()),authorization='User explicitly approved independent submission V1; all clean fit and test inference, no fold0 evaluation or upload')
 atomic_json(O/'preflight.json',report);print('PREFLIGHT PASS',json.dumps({k:report[k] for k in ('train_n','fold_counts','parameters','checkpoint_replay_delta','rotation_max_delta','restore_max_delta')}),flush=True)

def verify():
 p=json.loads((O/'preflight.json').read_text());assert p['status']=='PASS' and p['source_hashes']==source_hashes() and p['membership_sha256']==sha(O/'final_train.csv') and p['sample_sha256']==sha(ROOT/'data/sample_submission.csv');c=config();d=membership();assert pd.read_csv(O/'final_train.csv').equals(d);return c,d,p

def fit(seed):
 c,d,p=verify();r=O/f'seed_{seed}';assert not r.exists();r.mkdir();torch.set_num_threads(4);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);dev=torch.device('cuda');train.OUT=O
 cfg={**c,'id':r.name,'seed':seed,'inner':None,'validation_fold':None,'train_folds':list(range(5)),'train_n':len(d),'inner_n':0,'outer_access':True,'scope':'final full clean training only; no outer evaluation','checkpoint_selection':'fixed epoch 80','reference_config_sha256':p['reference_config_sha256'],'training_membership_sha256':p['membership_sha256'],'source_hashes':p['source_hashes'],'environment':p['environment'],'parameters':584170,'inference_policy':'ordinary; internal C4 only'};atomic_json(r/'config.json',cfg);d.to_csv(r/'train_ids.csv',index=False);assert sha(r/'train_ids.csv')==p['membership_sha256']
 xtr=train.cache(d,c['size'],'all_clean','train');ytr=torch.tensor(d.label.to_numpy(),dtype=torch.long);m=make(c['arch']).to(dev);assert sum(v.numel() for v in m.parameters())==584170;opt=torch.optim.AdamW(m.parameters(),lr=c['peak_lr'],weight_decay=c['weight_decay']);steps=math.ceil(len(d)/c['effective_batch']);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:train.lr_at(s,c['epochs']*steps,c['warmup_epochs']*steps));g=torch.Generator().manual_seed(seed);hist=[];t0=time.perf_counter()
 for ep in range(1,c['epochs']+1):
  m.train();et=time.perf_counter();perm=torch.randperm(len(d),generator=g);ls=0.;preds=[];ys=[];torch.cuda.reset_peak_memory_stats()
  for j in range(0,len(perm),c['effective_batch']):
   ids=perm[j:j+c['effective_batch']];opt.zero_grad();xb=train.augment(train.batch(xtr,ids.numpy()),c['max_shift']);yb=ytr[ids]
   for k in range(0,len(ids),c['micro']):
    xx=xb[k:k+c['micro']].to(dev);yy=yb[k:k+c['micro']].to(dev);logits=m(xx);loss=torch.nn.functional.cross_entropy(logits,yy,label_smoothing=c['label_smoothing']);assert torch.isfinite(loss);(loss*len(yy)/len(ids)).backward();ls+=loss.item()*len(yy);preds.extend(logits.detach().argmax(1).cpu().tolist());ys.extend(yy.cpu().tolist())
   opt.step();sched.step()
  train.sync(dev);row=dict(epoch=ep,train_loss=ls/len(d),train_f1=f1_score(ys,preds,average='weighted',zero_division=0),lr=opt.param_groups[0]['lr'],train_s=time.perf_counter()-et,peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20);hist.append(row);train.save(r/'last.pt',dict(model=train.cpu_state(m),config=cfg,epoch=ep,optimizer=opt.state_dict(),scheduler=sched.state_dict(),shuffle=g.get_state(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),history=hist,elapsed_s=time.perf_counter()-t0));atomic_json(r/'history.json',hist);print('SEED',seed,json.dumps(row),flush=True)
 atomic_json(r/'training_complete.json',dict(seed=seed,epoch=80,parameters=584170,train_n=len(d),runtime_s=time.perf_counter()-t0,final_training_loss=hist[-1]['train_loss'],peak_gpu_mib=max(h['peak_gpu_mib'] for h in hist),checkpoint_sha256=sha(r/'last.pt'),config_sha256=sha(r/'config.json'),history_sha256=sha(r/'history.json'),training_membership_sha256=p['membership_sha256']));print('TRAIN COMPLETE',seed,flush=True)

def publish(name,prob,provenance):
 t=template();assert prob.shape==(14736,10) and np.isfinite(prob).all() and (prob>=0).all() and np.allclose(prob.sum(1),1,atol=1e-5,rtol=0);dest=O/'validated_candidate'/name;tmp=dest.with_name('.'+name+'.partial');assert not dest.exists() and not tmp.exists();tmp.mkdir(parents=True);f=t[['id']].copy();f[PC]=prob;f.to_csv(tmp/'probabilities.csv',index=False);s=t[['id']].copy();s['label']=prob.argmax(1);s.to_csv(tmp/'submission.csv',index=False)
 # Reuse the existing native tested probability contract and independently enforce CSV submission rules.
 q=checked_probs(tmp/'probabilities.csv',t.id);csv=pd.read_csv(tmp/'submission.csv');assert list(csv)==['id','label'] and csv.id.equals(t.id) and csv.id.is_unique and pd.api.types.is_integer_dtype(csv.label) and csv.label.between(0,9).all() and np.array_equal(csv.label,q.argmax(1));assert pd.read_csv(tmp/'probabilities.csv').id.equals(t.id)
 provenance.update(probabilities_sha256=sha(tmp/'probabilities.csv'),submission_sha256=sha(tmp/'submission.csv'),rows=len(t),class_order=list(range(10)),valid=True,uploaded=False);atomic_json(tmp/'provenance.json',provenance);atomic_json(tmp/'submission_validation.json',dict(valid=True,rows=len(t),uploaded=False,probabilities_checked=True,exact_order=True,labels_argmax=True,finite=True,normalized=True,submission_sha256=provenance['submission_sha256'],probabilities_sha256=provenance['probabilities_sha256']));tmp.rename(dest);print('CANDIDATE VALID',name,provenance['submission_sha256'],flush=True)

def infer(seed):
 c,d,p=verify();r=O/f'seed_{seed}';a=json.loads((r/'training_complete.json').read_text());assert a['checkpoint_sha256']==sha(r/'last.pt');ck=torch.load(r/'last.pt',map_location='cpu',weights_only=True);assert ck['epoch']==80 and ck['config']['source_hashes']==p['source_hashes'] and ck['config']['training_membership_sha256']==p['membership_sha256'];torch.set_num_threads(4);dev=torch.device('cuda');m=make('multiview').to(dev);m.load_state_dict(ck['model']);m.eval();t=template();pp=[];train.sync(dev);start=time.perf_counter()
 for j in range(0,len(t),16):
  frames=[]
  for id in t.id.iloc[j:j+16]:
   with Image.open(ROOT/'data/test'/f'{id}.png') as im:frames.append(preprocess(im))
  pp.append(predict_batch(m,torch.from_numpy(np.stack(frames)).to(dev),'ordinary',True).cpu().numpy())
  if j%1600==0: print('INFER',seed,j,len(t),flush=True)
 train.sync(dev);secs=time.perf_counter()-start;publish(f'seed{seed}',np.concatenate(pp),dict(seed=seed,policy='ordinary internal C4',checkpoint_sha256=a['checkpoint_sha256'],training_config_sha256=a['config_sha256'],training_membership_sha256=p['membership_sha256'],manifest_hashes=train.HASHES,sample_sha256=p['sample_sha256'],source_hashes=p['source_hashes'],inference_s=secs,images_s=len(t)/secs))

def ensemble():
 c,d,p=verify();t=template();dirs=[O/'validated_candidate'/f'seed{s}' for s in (42,43,44)];pp=[];pr=[]
 for r in dirs:
  a=json.loads((r/'provenance.json').read_text());assert a['probabilities_sha256']==sha(r/'probabilities.csv') and a['training_membership_sha256']==p['membership_sha256'];pp.append(checked_probs(r/'probabilities.csv',t.id));pr.append(a)
 start=time.perf_counter();q=np.stack(pp).mean(0);publish('ensemble3',q,dict(seeds=[42,43,44],weights=[1/3]*3,policy='equal probability average; no additional neural inference',members=pr,training_membership_sha256=p['membership_sha256'],manifest_hashes=train.HASHES,sample_sha256=p['sample_sha256'],aggregation_s=time.perf_counter()-start));files=[x for x in O.rglob('*') if x.is_file() and 'cache' not in x.parts and x.name not in ('pipeline.log','completion_report.json')];atomic_json(O/'completion_report.json',dict(status='READY_FOR_MANUAL_SUBMISSION',primary='seed42',training=[json.loads((O/f'seed_{s}/training_complete.json').read_text()) for s in (42,43,44)],candidates={r.name:json.loads((r/'provenance.json').read_text()) for r in [*dirs,O/'validated_candidate/ensemble3']},hashes={str(x.relative_to(O)):sha(x) for x in files},no_upload=True,outer_evaluation=False,limitations=['Only seed42 has complete development OOF evidence; seed43/44 and ensemble have fold4 references only.','No competition score measured; full clean fit includes fold0 without evaluation.']))
if __name__=='__main__':
 action=sys.argv[1];assert action in ('preflight','fit','infer','ensemble');globals()[action](*([int(sys.argv[2])] if action in ('fit','infer') else []))
