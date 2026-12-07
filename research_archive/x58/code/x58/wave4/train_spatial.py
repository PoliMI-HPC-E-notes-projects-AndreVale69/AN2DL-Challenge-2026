"""Matched strict-development training, ordinary C4 inference, fixed epoch 80.
Original Wave 3 optimizer, preprocessing, augmentation and schedule remain pinned.
"""
from audit import *
from geometry import polar
from spatial import SpatialResidual
import random,time,math
from torch.nn import functional as F
from sklearn.metrics import f1_score,precision_recall_fscore_support
from export_fixed import make
from scipy import ndimage as nd
import galaxy_features as gf

C=['id','label','fold','group','safety_guard'];W=O/'runs';PRO=j(O/'protocol.json')
def members(fold):
 assert fold in (1,2,3,4);a=pd.read_csv(O/'strict_manifest.csv');assert sha(O/'strict_manifest.csv')==j(O/'audit.json')['strict_manifest_sha256'];tr=a[a.fold.ne(fold)].reset_index(drop=True);va=a[a.fold.eq(fold)].reset_index(drop=True);assert set(tr.safety_guard).isdisjoint(va.safety_guard) and set(tr.fold)==set(range(1,5))-{fold};return tr,va

def cache():
 a=pd.read_csv(O/'strict_manifest.csv');d=O/'cache';d.mkdir(exist_ok=True);p=d/'clean128.npy';meta=d/'metadata.json';assert len(a)==2104 and a.fold.between(1,4).all()
 if p.exists():
  m=j(meta);assert m['membership_sha256']==sha(O/'strict_manifest.csv') and m['cache_sha256']==sha(p)
 else:
  t=p.with_suffix('.partial.npy');x=np.lib.format.open_memmap(t,mode='w+',dtype=np.float32,shape=(len(a),3,128,128));start=time.perf_counter()
  for i,id in enumerate(a.id):
   with Image.open(ROOT/'data/train'/f'{id}.png') as im:r=np.asarray(im.convert('RGB'))
   assert r.shape==(256,256,3);z=gf.asinh_stretch(gf.normalise(r,mode='noise'),3.).reshape(128,2,128,2,3).mean((1,3));x[i]=z.transpose(2,0,1).astype(np.float32)
  x.flush();del x;t.rename(p);dump(meta,dict(membership_sha256=sha(O/'strict_manifest.csv'),cache_sha256=sha(p),preprocessing_sha256=sha(ROOT/'src/galaxy_features.py'),shape=[len(a),3,128,128],seconds=time.perf_counter()-start,bytes=p.stat().st_size));print('STRICT CACHE READY',p,flush=True)
 return np.load(p,mmap_mode='r'),pd.Index(a.id)

def model(arch):
 base=make('multiview');assert sum(p.numel() for p in base.parameters())==584170
 return base if arch=='baseline' else SpatialResidual(base,arch)

def extra_metrics(y,p):
 m=metrics(y,p);pr=p.argmax(1);pre,rec,f1,sup=precision_recall_fscore_support(y,pr,labels=list(range(10)),zero_division=0);cm=np.array(m['confusion_matrix']);m.update(precision=pre.tolist(),recall=rec.tolist(),support=sup.tolist(),normalized_confusion=np.divide(cm,cm.sum(1,keepdims=True),out=np.zeros_like(cm,dtype=float),where=cm.sum(1,keepdims=True)>0).tolist(),errors=int((pr!=y).sum()),confusion_0_7=int(((y==0)&(pr==7)|((y==7)&(pr==0))).sum()),confusion_6_7=int(((y==6)&(pr==7)|((y==7)&(pr==6))).sum()));return m

def qualification():
 torch.set_num_threads(4);torch.manual_seed(43);dev=torch.device('cuda');tr,_=members(4);x,ix=cache();ids=ix.get_indexer(tr.id.iloc[:64]);batch=train.batch(x,ids);y=torch.tensor(tr.label.iloc[:64].to_numpy());result={};rot=[]
 for arch in ['baseline','quadrant_control','radial_residual']:
  torch.manual_seed(43);m=model(arch).to(dev);p=sum(z.numel() for z in m.parameters());m.eval();b=batch[:8].to(dev)
  with torch.no_grad():q=m(b).softmax(1);delta=max(float((m(torch.rot90(b,k,(-2,-1))).softmax(1)-q).abs().max()) for k in range(4));assert delta<1e-5
  m.train();opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001);torch.cuda.reset_peak_memory_stats();train.sync(dev);t=time.perf_counter();opt.zero_grad();before={n:v.detach().cpu().clone() for n,v in m.named_parameters()};
  for k in range(0,64,16):
   z=m(batch[k:k+16].to(dev));loss=F.cross_entropy(z,y[k:k+16].to(dev),label_smoothing=.1);(loss/4).backward();assert torch.isfinite(loss)
  assert all(torch.isfinite(v.grad).all() for v in m.parameters() if v.grad is not None);opt.step();train.sync(dev);assert any(not torch.equal(v.detach().cpu(),before[n]) for n,v in m.named_parameters());result[arch]=dict(parameters=p,rotation_max_abs=delta,step_s=time.perf_counter()-t,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20);del m,opt,b;torch.cuda.empty_cache()
 assert result['quadrant_control']['parameters']==result['radial_residual']['parameters'];dump(O/'gpu_qualification.json',dict(status='PASS',arms=result));print('GPU QUALIFICATION',result,flush=True)

def run(arch,fold):
 c=reference_config();tr,va=members(fold);assert arch in ('baseline','quadrant_control','radial_residual');d=W/f'{arch}_seed43_fold{fold}';d.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);random.seed(43);np.random.seed(43);torch.manual_seed(43);torch.cuda.manual_seed_all(43);dev=torch.device('cuda');x,ix=cache();ti=ix.get_indexer(tr.id);vi=ix.get_indexer(va.id);assert min(ti)>=0 and min(vi)>=0;yt=torch.tensor(tr.label.to_numpy());yv=va.label.to_numpy();xv=x[vi];m=model(arch).to(dev);n=sum(p.numel() for p in m.parameters());steps=math.ceil(len(tr)/64);opt=torch.optim.AdamW(m.parameters(),lr=c['peak_lr'],weight_decay=c['weight_decay']);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:train.lr_at(s,80*steps,c['warmup_epochs']*steps));g=torch.Generator().manual_seed(43);tr[C].to_csv(d/'training_membership.csv',index=False);va[C].to_csv(d/'evaluation_membership.csv',index=False)
 cfg={**c,'id':d.name,'arch':arch,'base_arch':'multiview','seed':43,'inner':fold,'validation_fold':fold,'train_folds':sorted(map(int,tr.fold.unique())),'train_n':len(tr),'inner_n':len(va),'training_groups':int(tr.safety_guard.nunique()),'evaluation_groups':int(va.safety_guard.nunique()),'parameters':n,'strict_manifest_sha256':sha(O/'strict_manifest.csv'),'training_membership_sha256':sha(d/'training_membership.csv'),'evaluation_membership_sha256':sha(d/'evaluation_membership.csv'),'protocol_sha256':sha(O/'protocol.json'),'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'src/x58/wave4/geometry.py',ROOT/'src/x58/wave4/spatial.py',ROOT/'src/galaxy_features.py',ROOT/'src/x58/train.py',ROOT/'src/x58/models.py',ROOT/'src/x58/architectures/symmetry.py',ROOT/'src/x58/architectures/run_variant.py']},'checkpoint_selection':'fixed epoch80','inference_policy':'ordinary internal C4','outer_access':False,'source_family_policy':'Astra conservative safety_guard singleton-fold + discordant label exclusion','geometry':'four radial bins on final 8x8 map; orbit-average residual logit head' if arch=='radial_residual' else 'four quadrant pools on final 8x8 map; orbit-average residual logit head' if arch=='quadrant_control' else 'original Shared C4'};dump(d/'config.json',cfg);hist=[];t0=time.perf_counter();updates=exposure=0
 for ep in range(1,81):
  m.train();t=time.perf_counter();perm=torch.randperm(len(tr),generator=g);ls=0.;pred=[];ys=[];torch.cuda.reset_peak_memory_stats()
  for j in range(0,len(perm),64):
   ids=perm[j:j+64];opt.zero_grad();xb=train.augment(train.batch(x,ti[ids.numpy()]),c['max_shift']);yb=yt[ids]
   for k in range(0,len(ids),16):
    xx=xb[k:k+16].to(dev);yy=yb[k:k+16].to(dev);z=m(xx);loss=F.cross_entropy(z,yy,label_smoothing=c['label_smoothing']);assert torch.isfinite(loss);(loss*len(yy)/len(ids)).backward();ls+=loss.item()*len(yy);pred.extend(z.detach().argmax(1).cpu().tolist());ys.extend(yy.cpu().tolist())
   opt.step();sched.step();updates+=1;exposure+=len(ids)
  train.sync(dev);secs=time.perf_counter()-t;allocated=torch.cuda.max_memory_allocated()/2**20;reserved=torch.cuda.max_memory_reserved()/2**20;p,inf=train.predict(m,xv,dev,16,False);met=extra_metrics(yv,p);row=dict(epoch=ep,train_loss=ls/len(tr),train_f1=f1_score(ys,pred,average='weighted',zero_division=0),weighted_f1=met['weighted_f1'],macro_f1=met['macro_f1'],nll=met['nll'],lr=opt.param_groups[0]['lr'],train_s=secs,validation_s=inf,peak_allocated_mib=allocated,peak_reserved_mib=reserved,optimizer_updates=updates,exposures=exposure);hist.append(row);train.save(d/'last.pt',dict(model=train.cpu_state(m),config=cfg,epoch=ep,history=hist,elapsed_s=time.perf_counter()-t0,optimizer=opt.state_dict(),scheduler=sched.state_dict(),shuffle=g.get_state(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()));dump(d/'history.json',hist);print(d.name,json.dumps(row),flush=True)
 assert updates==steps*80 and exposure==len(tr)*80;a=va[C].copy();a[PC]=p;a.to_csv(d/'ordinary.csv',index=False);dump(d/'metadata.json',dict(config=cfg,checkpoint_epoch=80,checkpoint_sha256=sha(d/'last.pt'),probabilities_sha256=sha(d/'ordinary.csv'),metrics=met,training_elapsed_s=time.perf_counter()-t0,peak_allocated_mib=max(h['peak_allocated_mib'] for h in hist),peak_reserved_mib=max(h['peak_reserved_mib'] for h in hist),parameters=n,optimizer_updates=updates,exposures=exposure,inference_s=inf,images_s=len(va)/inf));print('COMPLETE',d.name,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='qualify':qualification()
 else:run(sys.argv[1],int(sys.argv[2]))
