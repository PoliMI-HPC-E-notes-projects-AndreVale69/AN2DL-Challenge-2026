"""Strict, development-only EfficientNet experiments. No test/locked image reads."""
import argparse, hashlib, json, math, os, platform, resource, shutil, subprocess, sys, time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score, confusion_matrix
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from dell_wave4_contract import MAN,SPL,COLS,PC,clean,sha,require
from dell_wave2_finetune import init,prefix,tail,statehash
from dell_wave5_cache import prefix_hash,clean_cache,WEIGHT
from dell_wave5_train import model,logits,frozen_hash,bn_hash,sync
from dell_wave3_rotation import view
O=Path(os.environ['WAVE9_OUT']).resolve()
sys.path.insert(0,str(O/'src'))
import ps_transforms as T
PROTO=Path(__file__).with_name('protocol.json')
C=json.loads(PROTO.read_text())
PERMS=['RBG','GRB','GBR','BRG','BGR']
CONDS=['perm_'+p for p in PERMS]+['mixture_A','blur_1.5']
ALL=['clean_d4','identity_c4']+CONDS
DEVICE='xpu'
def read(p):return json.loads(Path(p).read_text())
def atomic(p,x):
 p=Path(p);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');q.replace(p)
def digest_ids(d):return hashlib.sha256('\n'.join(d.id).encode()).hexdigest()
def source_hashes():
 paths=[Path(__file__),PROTO,*[ROOT/'src'/n for n in ('dell_wave4_contract.py','dell_wave2_finetune.py','dell_wave5_cache.py','dell_wave5_train.py','dell_wave3_rotation.py','dell_modern_cnn_direct.py')],O/'src/ps_transforms.py']
 return {str(p):sha(p) for p in paths}
def strict():
 p=O/'manifests/strict_development.csv';a=read(O/'manifests/audit.json')
 require(sha(p)==C['strict_sha256']==a['strict_manifest_sha256'],'strict digest')
 require(a['original_manifest_sha256']==MAN and a['original_split_sha256']==SPL,'original hashes')
 d=pd.read_csv(p).sort_values('id').reset_index(drop=True);h=clean().query('fold != 0').reset_index(drop=True);b=pd.read_csv(O/'manifests/historical_clean_embargo.csv')
 require(len(d)==2104 and d.id.is_unique and d.group.nunique()==2097 and d.groupby('group').fold.nunique().max()==1,'strict groups')
 require(d.groupby('fold').size().to_dict()=={1:515,2:531,3:533,4:525},'fold counts')
 require(len(b)==278 and set(d.id).isdisjoint(b.id) and set(d.id)|set(b.id)==set(h.id),'embargo partition')
 q=h.set_index('id').loc[d.id];require(np.array_equal(q.label,d.label) and np.array_equal(q.fold,d.fold) and np.array_equal(q.group,d.historical_group),'historical identity')
 require(d.groupby('historical_group').group.nunique().max()==1 and d.groupby('acquisition_family').group.nunique().max()==1,'group union')
 return d,h
def rng_for(*args):
 return np.random.default_rng(int.from_bytes(hashlib.sha256('|'.join(map(str,args)).encode()).digest()[:8],'little'))
def spec(id,cond):
 if cond.startswith('perm_'):return [('permute',cond[5:])]
 if cond=='blur_1.5':return [('blur',1.5)]
 # Exact prior Opus mixture specification (independent, fixed per ID).
 r=rng_for('psB','mixA',id);s=[]
 if r.random()<.5:s.append(('gamma',float(np.exp(r.uniform(np.log(.5),np.log(2))))))
 if r.random()<.3:s.append(('blur',float(r.uniform(.5,1.5))))
 if r.random()<.3:s.append(('saturation',float(np.exp(r.uniform(np.log(.5),np.log(2))))))
 if r.random()<.5:s.append(('permute',PERMS[r.integers(5)]))
 return s
def transform(id,cond,c):
 with Image.open(ROOT/'data/train'/f'{id}.png') as im:
  a=np.asarray(im.convert('RGB'));require(a.shape==(256,256,3),'image shape')
  a=T.apply(a,spec(id,cond)) if cond!='identity' else a
  x=np.asarray(Image.fromarray(a).resize((224,224),Image.Resampling.BICUBIC),np.float32)/255
 return torch.from_numpy(((x-np.array(c['mean'],np.float32))/np.array(c['std'],np.float32)).transpose(2,0,1).copy())
def resources():
 require(shutil.disk_usage(O).free/2**30>=C['min_free_disk_gib'],'disk reserve')
 ram=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))/2**20
 require(ram>=C['min_available_ram_gib'],'RAM reserve')
 require(datetime.now().astimezone().timestamp()<datetime.fromisoformat(C['deadline']).timestamp()-C['reserve_seconds'],'deadline reserve')
 require(torch.xpu.is_available(),'XPU unavailable; no CPU fallback')
 # Driver-exposed temperature only; unavailable sensors are explicitly omitted.
 temps={}
 for f in Path('/sys/class/drm').glob('card*/device/hwmon/hwmon*/temp*_input'):
  try:
   v=int(f.read_text())/1000
   if 0<v<150:temps[str(f)]=v
  except (OSError,ValueError):pass
 require(not temps or max(temps.values())<95,'accelerator temperature safety limit')
 atomic(O/'metrics/resource_latest.json',dict(time=datetime.now().astimezone().isoformat(),available_ram_gib=ram,free_disk_gib=shutil.disk_usage(O).free/2**30,accelerator_temperature_c=temps,thermal_limit_c=95))
def cache_info(d,h):
 z,md=clean_cache(h);ix=h.set_index('id').loc[d.id].index
 indices=h.reset_index().set_index('id').loc[d.id,'index'].to_numpy()
 require(np.array_equal(h.iloc[indices].id,d.id),'historical cache row mapping')
 return z,md,indices
def bank(d,cond):
 p=O/'cache'/cond;meta=p/'metadata.json';a=p/'prefix.npy'
 if meta.exists():
  m=read(meta);require(m['strict_sha256']==C['strict_sha256'] and m['sha256']==sha(a) and m['ids_sha256']==sha(p/'ids.csv') and pd.read_csv(p/'ids.csv').equals(d[COLS]),'bank integrity')
  require(m['source_hashes']==source_hashes(),'bank source changed')
  z=np.load(a,mmap_mode='r');require(z.shape==(4,len(d),160,14,14) and z.dtype==np.float32,'bank shape')
  return z,m
 raise FileNotFoundError(str(meta))
def build_cache():
 d,h=strict();resources();z,md,indices=cache_info(d,h)
 m,c=init();m=m.to(DEVICE).eval();ph=prefix_hash(m)
 require(ph==read(ROOT/'outputs/runs/dell/wave5/cache_report.json')['prefix_state_sha256'],'frozen prefix')
 # Identity replay proves historical prefix preprocessing equals new path.
 with torch.inference_mode():
  x=torch.stack([transform(id,'identity',c) for id in d.id.iloc[:4]]).to(DEVICE)
  for v in range(8):
   q=prefix(m,view(x,v).contiguous()).cpu().numpy();require(np.allclose(q,z[v,indices[:4]],atol=3e-5,rtol=2e-4),'historical D4 view replay')
 for cond in CONDS:
  resources();p=O/'cache'/cond
  if (p/'metadata.json').exists():bank(d,cond);continue
  p.mkdir(exist_ok=True)
  tmp=p/'prefix.tmp.npy'
  # Interrupted bank is regenerated, not treated as complete. Preserve previous partial.
  if tmp.exists():tmp.rename(p/f'partial-{time.time_ns()}.npy')
  t=time.perf_counter();d[COLS].to_csv(p/'ids.csv',index=False)
  a=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(4,len(d),160,14,14))
  with torch.inference_mode():
   for j in range(0,len(d),16):
    if j%256==0:resources()
    x=torch.stack([transform(id,cond,c) for id in d.id.iloc[j:j+16]]).to(DEVICE)
    for v in range(4):a[v,j:j+len(x)]=prefix(m,view(x,v).contiguous()).cpu().numpy()
   errors=[]
   for v,j in ((0,0),(2,len(d)//2),(3,len(d)-1)):
    q=prefix(m,view(transform(d.id.iloc[j],cond,c).unsqueeze(0).to(DEVICE),v)).cpu().numpy()[0]
    errors.append(float(np.max(abs(q-a[v,j]))));require(np.allclose(q,a[v,j],atol=3e-5,rtol=2e-4),'cache direct replay')
  a.flush();del a;tmp.replace(p/'prefix.npy')
  atomic(p/'metadata.json',dict(condition=cond,sha256=sha(p/'prefix.npy'),ids_sha256=sha(p/'ids.csv'),strict_sha256=C['strict_sha256'],prefix_sha256=ph,pretrained=WEIGHT,source_hashes=source_hashes(),shape=[4,len(d),160,14,14],dtype='float32',replay_max_abs=max(errors),seconds=time.perf_counter()-t,bytes=(p/'prefix.npy').stat().st_size))
  print('CACHE COMPLETE',cond,flush=True)
 atomic(O/'cache/complete.json',dict(strict_sha256=C['strict_sha256'],clean_cache_sha256=md['sha256'],prefix_sha256=ph,conditions={k:sha(O/'cache'/k/'metadata.json') for k in CONDS}))
def metrics(y,p):
 raw=np.asarray(y);require(np.issubdtype(raw.dtype,np.number) and np.isfinite(raw).all() and ((raw>=0)&(raw<=9)&(raw==np.floor(raw))).all(),'integer labels 0..9');y=raw.astype(int);p=np.asarray(p,dtype=np.float64);require(p.shape==(len(y),10) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5,rtol=0),'probability contract')
 q=p.argmax(1);z=confusion_matrix(y,q,labels=np.arange(10));su=z.sum(1);rec=np.divide(z.diagonal(),su,out=np.zeros(10,dtype=float),where=su>0);conf=p.max(1);ok=q==y
 bins=[];ece=0.
 for i in range(15):
  ix=(conf>=i/15)&((conf<(i+1)/15) if i<14 else (conf<=1.00001))
  if ix.any():
   a=float(ok[ix].mean());c=float(conf[ix].mean());ece+=float(ix.mean())*abs(a-c);bins.append(dict(bin=i,count=int(ix.sum()),accuracy=a,confidence=c))
 return dict(weighted_f1=float(f1_score(y,q,labels=np.arange(10),average='weighted',zero_division=0)),macro_f1=float(f1_score(y,q,labels=np.arange(10),average='macro',zero_division=0)),per_class_f1=f1_score(y,q,labels=np.arange(10),average=None,zero_division=0).tolist(),recall=rec.tolist(),support=su.tolist(),accuracy=float(ok.mean()),nll=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-12)).mean()),brier=float(np.square(p-np.eye(10)[y]).sum(1).mean()),ece15=ece,reliability=bins,confusion=z.tolist(),confusions_0_7=int(z[0,7]+z[7,0]),confusions_6_7=int(z[6,7]+z[7,6]),confusions_5_6=int(z[5,6]+z[6,5]),high_confidence_errors=int(sum((conf>=.9)&~ok)))
def summarize(d,ps):
 m={k:metrics(d.label,p) for k,p in ps.items()}
 m['permutation_mean_f1']=float(np.mean([m['perm_'+k]['weighted_f1'] for k in PERMS]))
 m['permutation_pooled']=metrics(np.tile(d.label.to_numpy(),5),np.concatenate([ps['perm_'+k] for k in PERMS]))
 return m
def save_preds(dest,d,ps):
 for k,p in ps.items():
  a=d[COLS].copy();a[PC]=p;a.to_csv(dest/f'{k}.csv',index=False)
def train(arm,fold,seed):
 resources();d,histrows=strict();z,md,idx=cache_info(d,histrows);banks={k:bank(d,k)[0] for k in CONDS}
 cm=read(O/'cache/complete.json')
 require(cm['strict_sha256']==C['strict_sha256'] and cm['clean_cache_sha256']==md['sha256'] and set(cm['conditions'])==set(CONDS),'complete cache identity')
 require(all(cm['conditions'][k]==sha(O/'cache'/k/'metadata.json') for k in CONDS),'cache marker metadata chain')
 tr=np.flatnonzero(d.fold.to_numpy()!=fold);va=np.flatnonzero(d.fold.to_numpy()==fold)
 require(set(d.iloc[tr].group).isdisjoint(d.iloc[va].group) and set(d.iloc[tr].fold)==set(range(1,5))-{fold},'leakage')
 dest=O/'runs'/f'{arm}_fold{fold}_seed{seed}';dest.mkdir(exist_ok=True)
 cfg=dict(arm=arm,fold=fold,seed=seed,epochs=C['epochs'],batch=C['batch'],model='tf_efficientnetv2_s.in1k',precision='bf16 train / fp32 eval',pretrained=WEIGHT,strict_sha256=C['strict_sha256'],manifest=MAN,split=SPL,train_count=len(tr),eval_count=len(va),train_ids_sha256=digest_ids(d.iloc[tr]),eval_ids_sha256=digest_ids(d.iloc[va]),class_order=list(range(10)),protocol_sha256=sha(PROTO),source_hashes=source_hashes(),cache_metadata_sha256=sha(O/'cache/complete.json'),git_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=platform.python_version(),torch=str(torch.__version__),device='xpu',head_lr=C['head_lr'],backbone_lr=C['backbone_lr'],weight_decay=C['weight_decay'],dropout=C['dropout'],gradient_clip=C['gradient_clip'],scheduler='epoch warmup2 cosine floor .1',evaluation=C['stress_evaluation'],policy=arm)
 if (dest/'config.json').exists():require(read(dest/'config.json')==cfg,'resume config mismatch')
 else:atomic(dest/'config.json',cfg)
 # Config and both membership files are independently restart-safe.
 for tag,expected in [('training',d.iloc[tr]),('evaluation',d.iloc[va])]:
  f=dest/f'{tag}_membership.csv';good=False
  if f.exists():
   try:good=pd.read_csv(f).equals(expected.reset_index(drop=True))
   except Exception:pass
   if not good:f.rename(dest/f'{tag}_membership.invalid-{time.time_ns()}.csv')
  if not good:
   tmp=f.with_suffix('.tmp');expected.to_csv(tmp,index=False);tmp.replace(f)
  require(pd.read_csv(f).equals(expected.reset_index(drop=True)),'membership integrity')
 m,h,opt=model(seed);require(prefix_hash(m)==cm['prefix_sha256'],'prefix identity')
 frozen,bn=frozen_hash(m),bn_hash(m);history=[];start_epoch=1;updates=0;exposure=0
 ckpt=dest/'last.pt'
 if ckpt.exists():
  s=torch.load(ckpt,map_location='cpu',weights_only=True);require(s['config']==cfg,'checkpoint config')
  with torch.no_grad():
   for k,v in m.named_parameters():
    if v.requires_grad:v.copy_(s['state'][k])
  h.load_state_dict(s['head']);opt.load_state_dict(s['optimizer']);history=s['history'];start_epoch=s['epoch']+1;updates=s['updates'];exposure=s['exposure'];torch.set_rng_state(s['cpu_rng']);torch.xpu.set_rng_state(s['xpu_rng']);del s
 y=torch.tensor(d.label.to_numpy());steps=math.ceil(len(tr)/C['batch']);torch.xpu.reset_peak_memory_stats()
 def tensor(ii,choices):
  arr=np.stack([z[0,idx[i]] if ch==0 else banks['perm_'+PERMS[ch-1]][0,i] for i,ch in zip(ii,choices)])
  return torch.from_numpy(arr).to(DEVICE)
 def choice(ep,i):
  r=rng_for('wave9-perm',seed,ep,d.id.iloc[i])
  return int(r.integers(1,6)) if r.random()<.5 else 0
 for ep in range(start_epoch,C['epochs']+1):
  resources();t=time.perf_counter();m.eval();h.train()
  factor=min(1.,ep/2)*(.1+.9*(1+math.cos(math.pi*(ep-1)/11))/2)
  for pg,lr in zip(opt.param_groups,[C['head_lr'],C['backbone_lr']]):pg['lr']=lr*factor
  order=torch.randperm(len(tr),generator=torch.Generator().manual_seed(seed*1000+ep)).numpy();total=0.;js_sum=0.;n=0;trans=0
  for jj in np.array_split(order,np.arange(C['batch'],len(order),C['batch'])):
   ii=tr[jj];yy=y[ii].to(DEVICE)
   if arm=='none':ch=np.zeros(len(ii),dtype=int)
   elif arm=='balanced':
    ch=np.array([int(rng_for('balanced-perm',seed,ep,d.id.iloc[i]).integers(1,6)) if ep-1 in rng_for('balanced-slots',seed,d.id.iloc[i]).choice(12,6,replace=False) else 0 for i in ii])
   elif arm in ('multi_ce','js'):ch=np.array([rng_for('multi',seed,ep,d.id.iloc[i]).integers(1,6) for i in ii])
   else:ch=np.array([choice(ep,i) for i in ii])
   x=tensor(ii,ch);opt.zero_grad(set_to_none=True);js=torch.zeros((),device=DEVICE)
   with torch.autocast(DEVICE,dtype=torch.bfloat16):
    b=logits(h,tail(m,x)).float()
    if arm in ('multi_ce','js'):
     a=logits(h,tail(m,tensor(ii,np.zeros(len(ii),int)))).float();ce=(F.cross_entropy(a,yy)+F.cross_entropy(b,yy))/2
     p=a.softmax(-1);q=b.softmax(-1);mean=(p+q)/2
     js=.5*((p*(a.log_softmax(-1)-mean.clamp_min(1e-12).log())).sum(1)+(q*(b.log_softmax(-1)-mean.clamp_min(1e-12).log())).sum(1)).mean()
     loss=ce+(C['consistency']['lambda']*js if arm=='js' else 0)
    else:loss=F.cross_entropy(b,yy)
   require(torch.isfinite(loss).item(),'nonfinite loss');loss.backward();torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']],C['gradient_clip'],error_if_nonfinite=True);opt.step()
   total+=loss.item()*len(ii);js_sum+=js.item()*len(ii);n+=len(ii);trans+=int(sum(ch!=0));updates+=1;exposure+=len(ii)*(2 if arm in ('multi_ce','js') else 1)
  sync();rec=dict(epoch=ep,loss=total/n,js=js_sum/n,source_exposure=n,transformed=trans,updates=updates,view_exposure=exposure,seconds=time.perf_counter()-t,peak_xpu_mib=torch.xpu.max_memory_allocated()/2**20);history.append(rec)
  torch.save(dict(epoch=ep,state={k:v.detach().cpu() for k,v in m.named_parameters() if v.requires_grad},head=h.state_dict(),optimizer=opt.state_dict(),history=history,config=cfg,updates=updates,exposure=exposure,cpu_rng=torch.get_rng_state(),xpu_rng=torch.xpu.get_rng_state()),dest/'last.tmp');(dest/'last.tmp').replace(ckpt)
  pd.DataFrame(history).to_csv(dest/'history.csv',index=False);print(dest.name,rec,flush=True)
 require(updates==steps*12 and exposure==len(tr)*12*(2 if arm in ('multi_ce','js') else 1) and frozen_hash(m)==frozen and bn_hash(m)==bn,'frozen/matched exposure')
 m.eval();h.eval();ps={}
 with torch.inference_mode():
  for cond in ALL:
   arr=z if cond in ('clean_d4','identity_c4') else banks[cond];ix=idx[va] if cond in ('clean_d4','identity_c4') else va;views=8 if cond=='clean_d4' else 4;pp=[]
   for v in range(views):
    pp.append(np.concatenate([logits(h,tail(m,torch.tensor(np.array(arr[v,ii],copy=True)).to(DEVICE))).float().softmax(1).cpu().numpy() for ii in np.array_split(ix,math.ceil(len(ix)/32))]))
   ps[cond]=np.mean(pp,axis=0,dtype=np.float64)
 save_preds(dest,d.iloc[va],ps);result=summarize(d.iloc[va],ps);atomic(dest/'metrics.json',result)
 torch.save(dict(epoch=12,state={k:v.detach().cpu() for k,v in m.named_parameters() if v.requires_grad},head=h.state_dict(),config=cfg),dest/'final.tmp');(dest/'final.tmp').replace(dest/'final.pt')
 files={p.name:sha(p) for p in dest.iterdir() if p.is_file() and not p.name.endswith('.tmp') and p.name!='completion.json'}
 atomic(dest/'completion.json',dict(status='complete',files=files,updates=updates,source_exposure=len(tr)*12,view_exposure=exposure,training_seconds=sum(r['seconds'] for r in history),peak_xpu_mib=max(r['peak_xpu_mib'] for r in history),peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
 print('COMPLETE',dest.name,result['clean_d4']['weighted_f1'],result['mixture_A']['weighted_f1'],flush=True)
def qualify():
 d,h=strict();resources();m,c=init();m=m.to(DEVICE).eval()
 from dell_wave5_train import model
 for id in d.id.iloc[:2]:
  with Image.open(ROOT/'data/train'/f'{id}.png') as im:a=np.asarray(im.convert('RGB'))
  for perm in PERMS:require(np.array_equal(np.sort(T.permute(a,perm),axis=2),np.sort(a,axis=2)),'permutation pixel invariant')
 x=torch.stack([transform(id,'perm_BGR',c) for id in d.id.iloc[:4]]).to(DEVICE)
 z=prefix(m,x).detach();del m;m,h,opt=model(42);fr,bn=frozen_hash(m),bn_hash(m);h.train();yy=torch.tensor(d.label.iloc[:4].to_numpy()).to(DEVICE)
 with torch.autocast(DEVICE,dtype=torch.bfloat16):a=logits(h,tail(m,z)).float();loss=F.cross_entropy(a,yy)
 loss.backward();torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']],5,error_if_nonfinite=True);opt.step()
 require(fr==frozen_hash(m) and bn==bn_hash(m) and torch.isfinite(loss).item(),'qualification')
 atomic(O/'qualification.json',dict(status='passed',loss=float(loss.item()),strict_rows=len(d),groups=int(d.group.nunique()),source_hashes=source_hashes(),device='xpu',prefix_sha256=prefix_hash(m),no_test=True))
 print('QUALIFIED',float(loss.item()),flush=True)
if __name__=='__main__':
 torch.set_num_threads(4)
 a=argparse.ArgumentParser();a.add_argument('action',choices=['qualify','cache','train']);a.add_argument('--arm',default='none',choices=['none','perm','balanced','multi_ce','js']);a.add_argument('--fold',type=int,choices=[1,2,3,4],default=4);a.add_argument('--seed',type=int,choices=[42,43,44],default=42);x=a.parse_args()
 if x.action=='qualify':qualify()
 elif x.action=='cache':build_cache()
 else:train(x.arm,x.fold,x.seed)
