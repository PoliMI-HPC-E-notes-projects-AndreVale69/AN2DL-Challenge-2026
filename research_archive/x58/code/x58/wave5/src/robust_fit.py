"""Fixed 80-epoch Shared C4; identical original geometry and update budget.
Photometric choices independent of model/shuffle/augmentation RNG. Resume at last atomic epoch."""
from common import *
import argparse
from sklearn.metrics import f1_score
def rng_state(g):
 return dict(shuffle=g.get_state(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),python_rng=random.getstate(),numpy_rng=np.random.get_state())
def restore(ck,g):
 g.set_state(ck['shuffle']);torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state_all(ck['cuda_rng']);random.setstate(ck['python_rng']);np.random.set_state(ck['numpy_rng'])
def setup(seed):
 torch.set_num_threads(4);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);assert torch.cuda.is_available();dev=torch.device('cuda');m=model('baseline').to(dev);assert sum(p.numel() for p in m.parameters())==584170;return m,dev
def update(m,opt,xb,yb,dev):
 opt.zero_grad();ls=0.;pr=[];ys=[]
 for k in range(0,len(yb),16):
  yy=yb[k:k+16].to(dev);z=m(xb[k:k+16].to(dev));loss=F.cross_entropy(z,yy,label_smoothing=.1);assert torch.isfinite(loss);(loss*len(yy)/len(yb)).backward();ls+=loss.item()*len(yy);pr.extend(z.detach().argmax(1).cpu().tolist());ys.extend(yy.cpu().tolist())
 opt.step();return ls,pr,ys
def qualify():
 assert j(O/'qualification/cpu.json')['status']=='PASS';raw,clean,ix=prepare();tr,_=members(4);ids=tr.id.iloc[:64];indices=ix.get_indexer(ids);y=torch.tensor(tr.label.iloc[:64].to_numpy());result={}
 for policy in ('baseline','perm','permblur'):
  m,dev=setup(43);g=torch.Generator().manual_seed(43);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001);torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
  with ThreadPoolExecutor(4) as pool:xb,n,b=batch_photo(raw,clean,indices,ids,43,1,policy,pool)
  if policy=='baseline':assert torch.equal(xb,train.batch(clean,indices))
  xb=train.augment(xb,8);before=m.head[-1].weight.detach().clone();m.train();loss,_,_=update(m,opt,xb,y,dev);assert all(torch.isfinite(v.grad).all() for v in m.parameters() if v.grad is not None);assert not torch.equal(before,m.head[-1].weight);train.sync(dev)
  # Serialize and reconstruct the next actual optimizer/scheduler/shuffle/geometry update.
  m.eval();a=xb[:8].to(dev)
  with torch.no_grad():q=m(a).softmax(1);delta=max(float((m(torch.rot90(a,k,(-2,-1))).softmax(1)-q).abs().max()) for k in range(4))
  assert delta<1e-5
  import copy
  sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda n:train.lr_at(n,80*25,3*25));sched.step()
  ck=dict(model=train.cpu_state(m),optimizer=copy.deepcopy(opt.state_dict()),scheduler=sched.state_dict(),**rng_state(g));file=O/'qualification'/f'resume_{policy}.pt';train.save(file,ck);m.train()
  ii=torch.randperm(64,generator=g);aa=train.augment(xb[ii].clone(),8);update(m,opt,aa,y[ii],dev);sched.step();ref=train.cpu_state(m);lr=opt.param_groups[0]['lr'];m.eval()
  with torch.no_grad():pred=m(a).softmax(1).cpu()
  del m,opt,sched,ck;torch.cuda.empty_cache()
  m,dev=setup(43);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda n:train.lr_at(n,80*25,3*25));ck=torch.load(file,map_location='cpu',weights_only=False);m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);restore(ck,g);m.train();jj=torch.randperm(64,generator=g);bb=train.augment(xb[jj].clone(),8);assert torch.equal(ii,jj) and torch.equal(aa,bb);update(m,opt,bb,y[jj],dev);sched.step();assert opt.param_groups[0]['lr']==lr
  diff=max(float((ref[n]-p.cpu()).abs().max()) for n,p in m.state_dict().items() if p.is_floating_point());m.eval()
  with torch.no_grad():pdiff=float((pred-m(a).softmax(1).cpu()).abs().max())
  assert diff<2e-5 and pdiff<2e-5
  result[policy]=dict(loss=loss/64,permuted=n,blurred=b,rotation_max_abs=delta,resume_update_max_abs=diff,resume_probability_max_abs=pdiff,resume_checkpoint_sha256=sha(file),step_test_s=time.perf_counter()-t,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20);del m,opt,ck,ref;torch.cuda.empty_cache()
 dump(O/'qualification/gpu.json',dict(status='PASS',arms=result));print('GPU QUALIFIED',result,flush=True)
def validate_run(d,policy,fold,seed):
 m=j(d/'metadata.json');c=m['config'];tr,va=members(fold);assert c['policy']==policy and c['seed']==seed and c['fold']==fold and c['strict_manifest_sha256']==sha(O/'configs/strict_manifest.csv') and c['protocol_sha256']==sha(O/'configs/protocol.json') and m['checkpoint_epoch']==80 and m['parameters']==584170;assert all(sha(O/'src'/n)==h for n,h in c['wave5_source_hashes'].items());assert sha(d/'last.pt')==m['checkpoint_sha256'] and sha(d/'ordinary.csv')==m['probabilities_sha256'];assert pd.read_csv(d/'training_membership.csv').equals(tr[C]) and pd.read_csv(d/'evaluation_membership.csv').equals(va[C]);assert m['optimizer_updates']==math.ceil(len(tr)/64)*80 and m['exposures']==len(tr)*80;assert len(j(d/'history.json'))==80;check_probs(pd.read_csv(d/'ordinary.csv'),va);return m
def run(policy,fold,seed):
 assert policy in P['policies'];assert j(O/'qualification/gpu.json')['status']=='PASS';d=O/'runs'/f'{policy}_seed{seed}_fold{fold}';d.mkdir(exist_ok=True)
 if (d/'metadata.json').exists():validate_run(d,policy,fold,seed);print('ALREADY COMPLETE',d.name,flush=True);return
 ref=verify_input();tr,va=members(fold);raw,clean,ix=prepare();ti=ix.get_indexer(tr.id);vi=ix.get_indexer(va.id);assert min(ti)>=0 and min(vi)>=0;yt=torch.tensor(tr.label.to_numpy());yv=va.label.to_numpy();xv=clean[vi];m,dev=setup(seed);n=sum(p.numel() for p in m.parameters());steps=math.ceil(len(tr)/64);opt=torch.optim.AdamW(m.parameters(),lr=ref['peak_lr'],weight_decay=ref['weight_decay']);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:train.lr_at(s,80*steps,ref['warmup_epochs']*steps));g=torch.Generator().manual_seed(seed)
 # Only pin training-related sources, not mutable reporting/control scripts.
 cfg=dict(policy=policy,seed=seed,fold=fold,architecture='Shared C4',parameters=n,epochs=80,reference_recipe=ref,source_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),class_order=list(range(10)),train_n=len(tr),val_n=len(va),train_groups=int(tr.safety_guard.nunique()),val_groups=int(va.safety_guard.nunique()),strict_manifest_sha256=sha(O/'configs/strict_manifest.csv'),protocol_sha256=sha(O/'configs/protocol.json'),protocol_addendum_sha256=sha(O/'configs/protocol_addendum.json'),augmentation=P['policies'][policy],augmentation_stage='256px uint8 before noise/asinh + box resize; exact normalized channel permutation equivalence for unblurred samples',rng=P['rng'],inference='ordinary internal C4',precision='FP32',wave5_source_hashes={n:sha(O/'src'/n) for n in ('common.py','robust_fit.py')},opus_transforms_sha256=sha(O/'opus/src/ps_transforms.py'),environment=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,gpu=torch.cuda.get_device_name()),original_manifest_hashes=train.HASHES)
 if (d/'config.json').exists():assert j(d/'config.json')==cfg;assert pd.read_csv(d/'training_membership.csv').equals(tr[C]) and pd.read_csv(d/'evaluation_membership.csv').equals(va[C])
 else:tr[C].to_csv(d/'training_membership.csv',index=False);va[C].to_csv(d/'evaluation_membership.csv',index=False);dump(d/'config.json',cfg)
 hist=[];start=1;elapsed=0.;updates=exposure=0
 if (d/'last.pt').exists():
  ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False);assert ck['config']==cfg;m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);restore(ck,g);hist=ck['history'];start=ck['epoch']+1;elapsed=ck['elapsed_s'];updates=hist[-1]['optimizer_updates'];exposure=hist[-1]['exposures'];dump(d/'history.json',hist);del ck;print('RESUME',d.name,start,flush=True)
 t0=time.perf_counter()
 with ThreadPoolExecutor(4) as pool:
  for ep in range(start,81):
   if time.time()>STOP:raise SystemExit(75)
   r=resource();assert r['free_gib']>=P['safety']['free_disk_gib'] and r['gpu_temp']<=P['safety']['max_gpu_temp_c'];m.train();t=time.perf_counter();perm=torch.randperm(len(tr),generator=g);ls=0.;pr=[];ys=[];photo_s=0.;np_,nb_=0,0;torch.cuda.reset_peak_memory_stats()
   for j0 in range(0,len(perm),64):
    ids=perm[j0:j0+64];t1=time.perf_counter();xb,p,b=batch_photo(raw,clean,ti[ids.numpy()],tr.id.iloc[ids.numpy()],seed,ep,policy,pool);photo_s+=time.perf_counter()-t1;np_+=p;nb_+=b
    xb=train.augment(xb,ref['max_shift']);loss,a,z=update(m,opt,xb,yt[ids],dev);ls+=loss;pr.extend(a);ys.extend(z);sched.step();updates+=1;exposure+=len(ids)
   train.sync(dev);secs=time.perf_counter()-t;allocated=torch.cuda.max_memory_allocated()/2**20;reserved=torch.cuda.max_memory_reserved()/2**20;p,inf=train.predict(m,xv,dev,16,False);met=extra_metrics(yv,p);row=dict(epoch=ep,train_loss=ls/len(tr),train_f1=f1_score(ys,pr,average='weighted',zero_division=0),weighted_f1=met['weighted_f1'],macro_f1=met['macro_f1'],nll=met['nll'],lr=opt.param_groups[0]['lr'],train_s=secs,photo_s=photo_s,permuted=np_,blurred=nb_,validation_s=inf,peak_allocated_mib=allocated,peak_reserved_mib=reserved,optimizer_updates=updates,exposures=exposure,resource=r);hist.append(row);train.save(d/'last.pt',dict(model=train.cpu_state(m),config=cfg,epoch=ep,history=hist,elapsed_s=elapsed+time.perf_counter()-t0,optimizer=opt.state_dict(),scheduler=sched.state_dict(),**rng_state(g)));dump(d/'history.json',hist);print(d.name,json.dumps(row),flush=True)
 assert updates==steps*80 and exposure==len(tr)*80 and len(hist)==80
 # On resume after final epoch, replay clean inference only; no additional training.
 p,inf=train.predict(m,xv,dev,16,False);met=extra_metrics(yv,p);a=va[C].copy();a[PC]=p;tmp=d/'ordinary.tmp.csv';a.to_csv(tmp,index=False);tmp.rename(d/'ordinary.csv');dump(d/'metadata.json',dict(config=cfg,checkpoint_epoch=80,checkpoint_sha256=sha(d/'last.pt'),probabilities_sha256=sha(d/'ordinary.csv'),metrics=met,training_elapsed_s=elapsed+time.perf_counter()-t0,peak_allocated_mib=max(h['peak_allocated_mib'] for h in hist),peak_reserved_mib=max(h['peak_reserved_mib'] for h in hist),parameters=n,optimizer_updates=updates,exposures=exposure,inference_s=inf,images_s=len(va)/inf,photo_seconds=sum(h['photo_s'] for h in hist),permuted_exposures=sum(h['permuted'] for h in hist),blurred_exposures=sum(h['blurred'] for h in hist),final_loss=hist[-1]['train_loss']));validate_run(d,policy,fold,seed);print('COMPLETE',d.name,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='qualify':qualify()
 else:run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
