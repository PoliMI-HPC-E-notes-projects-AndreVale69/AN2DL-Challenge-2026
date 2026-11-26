"""Fixed epoch 80, development only. Pinned Wave 2 functions; optional detached offline KD objective."""
import sys,math,time,random,json,platform,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src/x58/wave2'));sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd,torch
from torch.nn import functional as F
from sklearn.metrics import f1_score
from export_fixed import train,make
from dell_wave4_contract import sha,checked_probs
O=ROOT/'outputs/runs/x58/wave3';W=ROOT/'outputs/runs/x58/wave2';REF=W/'raw/shared_fold4_seed43';PC=[f'p{i}' for i in range(10)];COL=['id','label','fold','group']
PROTO=json.loads((O/'protocol.json').read_text());SOURCE=Path(__file__).resolve()
def config():
 c=json.loads((REF/'config.json').read_text());assert c['arch']=='multiview' and c['seed']==43 and c['size']==128 and c['epochs']==80 and c['micro']==16 and c['effective_batch']==64 and c['precision']=='fp32' and c['class_order']==list(range(10)) and c['manifest_hashes']==train.HASHES
 for f,h in c['code_hashes'].items():assert sha(ROOT/'src/x58'/f)==h
 for f,h in json.loads((REF/'architecture_source.json').read_text()).items():assert sha(ROOT/'src/x58/architectures'/f)==h
 return c

def metrics(y,p):
 y=np.asarray(y);p=np.asarray(p,dtype=np.float64);assert len(y)==len(p) and p.shape[1]==10 and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5,rtol=0)
 out=train.metrics(y,p);pr=p.argmax(1);confidence=p.max(1);correct=pr==y;bins=np.minimum((confidence*15).astype(int),14);ece=0.;bb=[]
 for k in range(15):
  m=bins==k
  if m.any():
   acc=float(correct[m].mean());conf=float(confidence[m].mean());ece+=float(m.mean())*abs(acc-conf);bb.append(dict(bin=k,n=int(m.sum()),accuracy=acc,confidence=conf))
 out.update(nll=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-15)).mean()),brier=float(np.square(p-np.eye(10)[y]).sum(1).mean()),ece15=ece,calibration_bins=bb,n=len(y));return out

def align(frame,expected):
 assert list(frame.columns)==COL+PC and frame.id.is_unique and len(frame)==len(expected) and set(frame.id)==set(expected.id)
 a=frame.set_index('id').loc[expected.id].reset_index();assert a[COL].equals(expected[COL].reset_index(drop=True));p=a[PC].to_numpy(dtype=np.float64);assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5,rtol=0);return p

def teacher(fold,tr,va):
 d=O/'inputs'/f'teacher_fold{fold}';m=json.loads((d/'provenance.json').read_text());manifest=json.loads((d/'transfer_manifest.json').read_text());assert all(sha(d/n)==h for n,h in manifest.items());assert all(sha(d/n)==h for n,h in m['files_sha256'].items());assert m['experiment']=='HP-W3-011' and m['teacher_seed']==42 and m['evaluation_fold']==fold and m['training_folds']==[f for f in range(1,5) if f!=fold] and m['class_order']==list(range(10)) and m['rotation_degrees']==[0,90,180,270] and m['aggregation']=='mean(softmax(logits_view/T),axis=views)' and 4 in m['temperatures'] and m['manifest_sha256']==list(train.HASHES.values())[1] and m['split_sha256']==list(train.HASHES.values())[0]
 for n,expected in [('training_membership.csv',tr),('evaluation_membership.csv',va)]:
  a=pd.read_csv(d/n);assert list(a.columns)==COL and a.id.is_unique and a.sort_values('id').reset_index(drop=True).equals(expected[COL].sort_values('id').reset_index(drop=True))
 assert not set(tr.group)&set(va.group) and not set(tr.id)&set(va.id)
 p=align(pd.read_csv(d/'probabilities_T4.csv'),tr);v=align(pd.read_csv(d/'probabilities_T1.csv'),tr)
 with np.load(d/'teacher_logits.npz',allow_pickle=False) as z:
  print('TEACHER NPZ',[(k,z[k].shape,str(z[k].dtype)) for k in z.files],flush=True); ids=z['ids'].astype(str); logits=z['logits'];assert logits.shape==(len(tr),4,10) and len(set(ids))==len(tr) and set(ids)==set(tr.id) and np.isfinite(logits).all();order=pd.Index(ids).get_indexer(tr.id);assert (order>=0).all();logits=logits[order]
  for T,target in [(4,p),(1,v)]:
   q=torch.softmax(torch.from_numpy(logits).float()/T,dim=-1).mean(1).numpy();assert np.max(np.abs(q-target))<2e-6
 assert len(m['teacher_checkpoint_sha256'])==64 and len(m['pretrained_sha256'])==64
 audit=json.loads((d/'dell_identity_audit.json').read_text());assert audit['teacher_checkpoint_sha256']==m['teacher_checkpoint_sha256'] and audit['pretrained_sha256']==m['pretrained_sha256'] and audit['verified_bundle_hashes']
 return torch.tensor(p,dtype=torch.float32),m

def objective(z,y,q=None):
 ce=F.cross_entropy(z,y,label_smoothing=.1)
 if q is None:return ce,ce,None
 # batchmean sums over classes, averages examples; scale by microbatch fraction at backward.
 kl=F.kl_div(F.log_softmax(z/4.,dim=1),q.detach(),reduction='batchmean');return .3*ce+.7*16*kl,ce,kl

def fit(seed,fold,mode='supervised',qualification=False):
 c=config();assert fold in (1,2,3,4) and seed in (42,43,44) and mode in ('supervised','kd');tr,va=train.selection(fold);assert not set(tr.group)&set(va.group) and set(tr.fold)==set(range(1,5))-{fold} and set(va.fold)=={fold}
 rid=f'{mode}_seed{seed}_fold{fold}'+('_qualification' if qualification else '');d=O/'runs'/rid;assert not d.exists();d.mkdir(parents=True)
 torch.set_num_threads(4);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);dev=torch.device('cuda');train.OUT=W/'raw' # existing read-only caches; verify existence; never write historic data
 for tag,rows in [('train',tr),('val',va)]:assert (train.OUT/'cache'/f'v1_128_inner{fold}_{tag}.npy').is_file()
 xtr=train.cache(tr,128,fold,'train');xv=train.cache(va,128,fold,'val');ytr=torch.from_numpy(tr.label.to_numpy().copy()).long();yv=va.label.to_numpy();q,teacher_meta=teacher(fold,tr,va) if mode=='kd' else (None,None)
 cfg={**c,'id':rid,'seed':seed,'inner':fold,'validation_fold':fold,'train_folds':sorted(set(map(int,tr.fold))),'train_n':len(tr),'inner_n':len(va),'outer_access':False,'objective':mode,'qualification_only':qualification,'checkpoint_selection':'fixed epoch80','inference_policy':'ordinary','reference_config_sha256':sha(REF/'config.json'),'protocol_sha256':sha(O/'protocol.json'),'runner_sha256':sha(SOURCE),'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'src/galaxy_features.py',ROOT/'src/x58/train.py',ROOT/'src/x58/models.py',ROOT/'src/x58/architectures/symmetry.py',ROOT/'src/x58/architectures/run_variant.py',ROOT/'src/x58/wave2/export_fixed.py',SOURCE]},'environment':{'python':platform.python_version(),'torch':str(torch.__version__),'cuda':torch.version.cuda,'numpy':np.__version__,'pandas':pd.__version__,'gpu':torch.cuda.get_device_name(),'revision':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()},'teacher':teacher_meta}
 tr[COL].to_csv(d/'training_membership.csv',index=False);va[COL].to_csv(d/'evaluation_membership.csv',index=False);cfg['training_membership_sha256']=sha(d/'training_membership.csv');cfg['evaluation_membership_sha256']=sha(d/'evaluation_membership.csv');train.dump(d/'config.json',cfg)
 m=make(c['arch']).to(dev);assert sum(p.numel() for p in m.parameters())==584170;opt=torch.optim.AdamW(m.parameters(),lr=c['peak_lr'],weight_decay=c['weight_decay']);steps=math.ceil(len(tr)/64);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:train.lr_at(s,80*steps,3*steps));g=torch.Generator().manual_seed(seed);hist=[];t0=time.perf_counter();updates=0;exposure=0
 for ep in range(1,2 if qualification else 81):
  m.train();et=time.perf_counter();perm=torch.randperm(len(tr),generator=g);ls=ce_sum=kl_sum=0.;pred=[];ys=[];torch.cuda.reset_peak_memory_stats()
  for j in range(0,len(perm),64):
   ids=perm[j:j+64];opt.zero_grad();xb=train.augment(train.batch(xtr,ids.numpy()),c['max_shift']);yb=ytr[ids];qb=None if q is None else q[ids]
   for k in range(0,len(ids),16):
    xx=xb[k:k+16].to(dev);yy=yb[k:k+16].to(dev);zz=m(xx);qq=None if qb is None else qb[k:k+16].to(dev);loss,ce,kl=objective(zz,yy,qq);assert torch.isfinite(loss);(loss*len(yy)/len(ids)).backward();ls+=loss.item()*len(yy);ce_sum+=ce.item()*len(yy);kl_sum+=0. if kl is None else kl.item()*len(yy);pred.extend(zz.detach().argmax(1).cpu().tolist());ys.extend(yy.cpu().tolist())
   if qualification:assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
   opt.step();sched.step();updates+=1;exposure+=len(ids)
  train.sync(dev);secs=time.perf_counter()-et;allocated=torch.cuda.max_memory_allocated()/2**20;reserved=torch.cuda.max_memory_reserved()/2**20;pv,inf=train.predict(m,xv,dev,16,False);met=metrics(yv,pv);row=dict(epoch=ep,train_loss=ls/len(tr),ce=ce_sum/len(tr),kl=None if q is None else kl_sum/len(tr),train_f1=f1_score(ys,pred,average='weighted',zero_division=0),lr=opt.param_groups[0]['lr'],train_s=secs,validation_s=inf,weighted_f1=met['weighted_f1'],macro_f1=met['macro_f1'],nll=met['nll'],peak_allocated_mib=allocated,peak_reserved_mib=reserved,optimizer_updates=updates,exposures=exposure);hist.append(row)
  train.save(d/'last.pt',dict(model=train.cpu_state(m),config=cfg,epoch=ep,history=hist,elapsed_s=time.perf_counter()-t0,optimizer=opt.state_dict(),scheduler=sched.state_dict(),shuffle=g.get_state(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()));train.dump(d/'history.json',hist);print(rid,json.dumps(row),flush=True)
 assert updates==steps*(1 if qualification else 80) and exposure==len(tr)*(1 if qualification else 80)
 a=va[COL].copy();a[PC]=pv;a.to_csv(d/'ordinary.csv',index=False);align(pd.read_csv(d/'ordinary.csv'),va);train.dump(d/'metadata.json',dict(config=cfg,checkpoint_epoch=hist[-1]['epoch'],checkpoint_sha256=sha(d/'last.pt'),probabilities_sha256=sha(d/'ordinary.csv'),metrics=met,training_elapsed_s=time.perf_counter()-t0,peak_allocated_mib=max(h['peak_allocated_mib'] for h in hist),peak_reserved_mib=max(h['peak_reserved_mib'] for h in hist),parameters=584170,optimizer_updates=updates,exposures=exposure,qualification_only=qualification));print('COMPLETE',rid,flush=True)
if __name__=='__main__':fit(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else 'supervised', '--qualification' in sys.argv)
