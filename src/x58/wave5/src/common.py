"""Wave5 immutable inputs and native-space photometry. No test or locked image access."""
import sys,json,hashlib,math,time,os,random,platform,subprocess,datetime
from pathlib import Path
O=Path(__file__).resolve().parents[1];ROOT=O.parents[3];W=ROOT/'outputs/runs/x58/wave4';sys.path.insert(0,str(ROOT/'src/x58/wave4'));sys.path.insert(0,str(O/'opus/src'))
from train_strict import train,model,extra_metrics,reference_config,C,PC,gf,Image,np,pd,torch,F
import ps_transforms as T
from concurrent.futures import ThreadPoolExecutor
P=json.loads((O/'configs/protocol.json').read_text());DEADLINE=datetime.datetime.fromisoformat(P['deadline_utc'].replace('Z','+00:00')).timestamp();STOP=datetime.datetime.fromisoformat(P['training_stop_utc'].replace('Z','+00:00')).timestamp();PERMS=['RBG','GRB','GBR','BRG','BGR']
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def j(p):return json.loads(Path(p).read_text())
def dump(p,x):train.dump(Path(p),x)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def strict():
 p=O/'configs/strict_manifest.csv';assert sha(p)==sha(W/'strict_manifest.csv')==j(W/'audit.json')['strict_manifest_sha256'];a=pd.read_csv(p);assert len(a)==2104 and a.id.is_unique and a.fold.between(1,4).all() and a.safety_guard.nunique()==2097 and a.groupby('safety_guard').fold.nunique().max()==1;return a

def members(fold):
 assert fold in (1,2,3,4);a=strict();tr=a[a.fold.ne(fold)].reset_index(drop=True);va=a[a.fold.eq(fold)].reset_index(drop=True);assert not set(tr.safety_guard)&set(va.safety_guard);return tr,va

def verify_input():
 for line in (O/'opus/SHA256SUMS').read_text().splitlines():h,n=line.split(maxsplit=1);assert sha(O/'opus'/n)==h
 a=strict();h=W/'hp_strict_protocol';m=j(h/'transfer_manifest.json');assert sha(h/'strict_development.csv')==m['strict_development.csv']=='2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8';b=pd.read_csv(h/'strict_development.csv').set_index('id').loc[a.id].reset_index();assert a[['id','label','fold']].equals(b[['id','label','fold']]) and a.group.equals(b.historical_group) and a.safety_guard.equals(b.group);assert all(sha(ROOT/n)==v for n,v in train.HASHES.items());c=reference_config();assert c['epochs']==80 and c['seed']==43;assert not j(W/'screen_gate.json')['promote'];return c

def normalized(r):
 assert r.shape==(256,256,3) and r.dtype==np.uint8
 return gf.asinh_stretch(gf.normalise(r,mode='noise'),3.).reshape(128,2,128,2,3).mean((1,3)).transpose(2,0,1).astype(np.float32)

def prepare():
 a=strict();p=O/'raw_strict.npy';meta=O/'raw_cache.json';clean=W/'cache/clean128.npy';cm=j(W/'cache/metadata.json');assert cm['cache_sha256']==sha(clean) and cm['membership_sha256']==sha(O/'configs/strict_manifest.csv')
 if not p.exists():
  tmp=p.with_suffix('.partial.npy');x=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(len(a),256,256,3));t=time.perf_counter()
  for i,id in enumerate(a.id):
   with Image.open(ROOT/'data/train'/f'{id}.png') as im:x[i]=np.asarray(im.convert('RGB'))
  x.flush();del x;tmp.rename(p);dump(meta,dict(sha256=sha(p),membership_sha256=sha(O/'configs/strict_manifest.csv'),seconds=time.perf_counter()-t,bytes=p.stat().st_size))
 assert j(meta)['sha256']==sha(p) and j(meta)['membership_sha256']==sha(O/'configs/strict_manifest.csv');return np.load(p,mmap_mode='r'),np.load(clean,mmap_mode='r'),pd.Index(a.id)

def seed_of(id,tag):return int.from_bytes(hashlib.sha256(f'psB|{tag}|{id}'.encode()).digest()[:8],'little')
def mixture(id):
 r=np.random.default_rng(seed_of(id,'mixA'));s=[]
 if r.random()<.5:s.append(('gamma',float(np.exp(r.uniform(np.log(.5),np.log(2.))))))
 if r.random()<.3:s.append(('blur',float(r.uniform(.5,1.5))))
 if r.random()<.3:s.append(('saturation',float(np.exp(r.uniform(np.log(.5),np.log(2.))))))
 if r.random()<.5:s.append(('permute',PERMS[r.integers(5)]))
 return s

def transform(r,id,cond):
 if cond=='identity':return r
 if cond.startswith('perm_'):return T.permute(r,cond[5:])
 if cond.startswith('blur_'):return T.blur(r,float(cond[5:]))
 if cond.startswith('gain_'):return T.brightness(r,float(cond[5:]))
 if cond=='grayscale':return T.saturation(r,0.)
 if cond=='noise_8':return np.clip(np.rint(r.astype(np.float32)+np.random.default_rng(seed_of(id,'noise8')).normal(0,8,r.shape)),0,255).astype(np.uint8)
 if cond=='mixture_A':return T.apply(r,mixture(id))
 if cond.startswith('rotation'):return np.rot90(r,int(cond[8:])//90,axes=(0,1)).copy()
 raise ValueError(cond)

def exposure(seed,epoch,id,policy):
 # Independent streams; identical permutation realization in perm/permblur/mild.
 v=P['policies'][policy];r=np.random.default_rng(int.from_bytes(hashlib.sha256(f'W5|{seed}|{epoch}|{id}'.encode()).digest()[:8],'little'));u=r.random();order=PERMS[r.integers(5)];b=r.random();s=r.random();return order if u<v['perm'] else 'RGB',float(v.get('sigma',[0,0])[0]+s*(v.get('sigma',[0,0])[1]-v.get('sigma',[0,0])[0])) if b<v['blur'] else 0.

def batch_photo(raw,clean,indices,ids,seed,epoch,policy,pool):
 specs=[exposure(seed,epoch,id,policy) for id in ids];x=np.array(clean[indices],copy=True);jobs=[(k,int(i),s,p) for k,(i,(p,s)) in enumerate(zip(indices,specs)) if s>0]
 def render(job):
  k,i,s,p=job;r=T.blur(np.asarray(raw[i]),s);return k,normalized(T.permute(r,p))
 for k,z in pool.map(render,jobs):x[k]=z
 for k,(p,s) in enumerate(specs):
  if s==0 and p!='RGB':x[k]=x[k,list(T.PERMS[p])].copy()
 return torch.from_numpy(x),sum(p!='RGB' for p,s in specs),len(jobs)

def check_probs(df,rows):
 assert list(df)==C+PC and df.id.is_unique and len(df)==len(rows);d=df.set_index('id').loc[rows.id].reset_index();assert d[C].equals(rows[C]);p=d[PC].to_numpy(dtype=np.float64);assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5,rtol=0);return p

def verify_baseline(f):
 d=W/'runs'/f'baseline_seed43_fold{f}';m=j(d/'metadata.json');c=m['config'];tr,va=members(f);r=reference_config();keys=['size','epochs','micro','effective_batch','peak_lr','weight_decay','warmup_epochs','label_smoothing','max_shift','precision','class_order','manifest_hashes'];assert all(c[k]==r[k] for k in keys) and c['seed']==43 and c['base_arch']=='multiview' and c['arch']=='baseline' and c['inner']==f and c['strict_manifest_sha256']==sha(O/'configs/strict_manifest.csv') and c['inference_policy']=='ordinary internal C4';assert m['checkpoint_epoch']==80 and m['parameters']==584170 and m['optimizer_updates']==math.ceil(len(tr)/64)*80 and m['exposures']==len(tr)*80;assert sha(d/'last.pt')==m['checkpoint_sha256'] and sha(d/'ordinary.csv')==m['probabilities_sha256'];assert pd.read_csv(d/'training_membership.csv').equals(tr[C]) and pd.read_csv(d/'evaluation_membership.csv').equals(va[C]);assert all(sha(ROOT/n)==h for n,h in c['source_hashes'].items());check_probs(pd.read_csv(d/'ordinary.csv'),va);return d,m

def resource():
 s=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip();u,m,t,c=map(int,s.split(','));import shutil
 return dict(utc=now(),gpu_util=u,gpu_mib=m,gpu_total_mib=t,gpu_temp=c,free_gib=shutil.disk_usage(O).free/2**30,load=os.getloadavg(),host_mem_available_kib=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))))
