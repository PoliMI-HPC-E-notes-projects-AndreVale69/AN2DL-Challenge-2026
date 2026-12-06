"""Family-balanced, exposure-matched CE/SimSiam experiments; strict training folds only."""
from family_audit import *
build=fit9.build
thermal_ok=fit9.thermal_ok
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch import nn
import torch.nn.functional as TF
from collections import Counter
import itertools
import random
import time

CORE=('clean','synthetic','real','ssl_synthetic','ssl_real')
ARMS=CORE+('ssl_overlay',)
CONDS=tuple(BENCH)
def codehash():
    return sha(Path(__file__))
def check_audit():
    q=j(FV/'qualification/audit.json')
    assert q['status']=='PASS' and q['protocol_sha256']==sha(FV/'configs/protocol.json')
    assert q['strict_sha256']==sha(W4/'strict_manifest.csv')
    assert all(sha(FV/'qualification'/n)==h for n,h in q['artifact_hashes'].items())
    assert all(sha(FV/'inputs'/n)==h for n,h in q['source_provenance']['export_hashes'].items())
    return q

def roster(f):
    assert f in FOLDS;check_audit()
    a=pd.read_csv(FV/'qualification/anchors.csv');v=pd.read_csv(FV/'qualification/views.csv')
    a=a[a.fold.ne(f)].reset_index(drop=True);v=v[v.fold.ne(f)].reset_index(drop=True)
    tr,va=members(f)
    assert set(a.safety_guard)==set(tr.safety_guard) and a.safety_guard.is_unique
    assert not set(a.safety_guard)&set(va.safety_guard) and set(v.family)<=set(a.safety_guard)
    assert set(v.anchor)<=set(a.id) and not set(v.view)&set(va.id)
    assert a.fold.between(1,4).all() and v.fold.between(1,4).all()
    return a,v,va

def hseed(*p):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,p)).encode()).digest()[:8],'little')
def fraction_id(fr):
    assert fr in (1.,.5,.25)
    return '100' if fr==1 else ('50' if fr==.5 else '25')
def runpath(arm,fr,seed,f):
    return FV/'runs'/f'{arm}_p{fraction_id(fr)}_seed{seed}_fold{f}'
def labeled_indices(a,fr,seed,f):
    result=[]
    for k,b in a.groupby('label',sort=True):
        order=sorted(b.index,key=lambda i:hseed('label-subset',seed,f,k,int(a.loc[i,'safety_guard'])))
        result.extend(order[:max(1,math.ceil(len(order)*fr))])
    return np.array(sorted(result),dtype=np.int64)
def family_order(pool,n,seed,f,phase,ep):
    # Cycle shuffled unique families, truncating the final cycle; no multiplicity weights.
    rng=np.random.default_rng(hseed('family-order',seed,f,phase,ep))
    return np.concatenate([rng.permutation(pool) for _ in range(math.ceil(n/len(pool)))])[:n]
def synthetic_raw(r,idx,variant):
    rng=np.random.default_rng(hseed('synthetic-native-v1',idx,variant))
    # Mild acquisition change grounded in previous grayscale audit; no fitted validation parameters.
    lum=r.astype(np.float32)@np.array([.299,.587,.114],dtype=np.float32)
    y=lum[...,None]*rng.uniform(1.5,2.5)+rng.normal(0,rng.uniform(3,8),r.shape)
    return np.clip(np.rint(y),0,255).astype(np.uint8)
def cached_arrays(f,a,v):
    d=O/'cache'/'family_views'/f'fold{f}';d.mkdir(parents=True,exist_ok=True)
    expected=dict(protocol_sha256=sha(FV/'configs/protocol.json'),source_sha256=codehash(),
      audit_sha256=sha(FV/'qualification/audit.json'),train_anchors=a.id.tolist(),views=v.view.tolist())
    if (d/'meta.json').exists():
        m=j(d/'meta.json');assert m['contract']==expected
        assert all(sha(d/n)==h for n,h in m['arrays'].items())
        return tuple(np.load(d/n,mmap_mode='r') for n in ('clean.npy','synthetic.npy','real.npy')),m
    raw,_,ix=wc.prepare();norm,ix2=train_cache('N2',f)
    assert list(ix)==list(ix2)
    sel=ix.get_indexer(a.id);assert (sel>=0).all()
    x=np.lib.format.open_memmap(d/'clean.tmp.npy',mode='w+',dtype=np.float32,shape=(len(a),3,128,128))
    syn=np.lib.format.open_memmap(d/'synthetic.tmp.npy',mode='w+',dtype=np.float32,shape=(len(a),2,3,128,128))
    for i,k in enumerate(sel):
        x[i]=norm[k]
        for variant in range(2):syn[i,variant]=normalise(synthetic_raw(raw[k],a.id.iloc[i],variant),'N2')
    rr=np.lib.format.open_memmap(d/'real.tmp.npy',mode='w+',dtype=np.float32,shape=(len(v),3,128,128))
    source={}
    for i,r in enumerate(v.itertuples()):
        # These are exclusively verified training-side derivative rows, not additional families.
        p=ROOT/'data'/'train'/f'{r.view}.png';assert p.is_file();source[r.view]=sha(p)
        with Image.open(p) as im: z=np.asarray(im.convert('RGB'))
        rr[i]=normalise(z,'N2')
    del x,syn,rr
    for n in ('clean','synthetic','real'): (d/f'{n}.tmp.npy').replace(d/f'{n}.npy')
    m=dict(contract=expected,source_png_sha256=source,arrays={n:sha(d/n) for n in ('clean.npy','synthetic.npy','real.npy')},created_utc=now())
    write(d/'meta.json',m)
    return tuple(np.load(d/n,mmap_mode='r') for n in ('clean.npy','synthetic.npy','real.npy')),m
def view_map(a,v):
    mapping={k:{} for k in ('grey','overlay')}
    ix={int(g):i for i,g in enumerate(a.safety_guard)}
    for i,r in enumerate(v.itertuples()):mapping[r.kind].setdefault(ix[int(r.family)],[]).append(i)
    return mapping
def batch_views(arm,ids,phase,ep,start,seed,f,arrays,mapping):
    clean,syn,real=arrays
    p=np.array(clean[ids],copy=True);count=Counter(clean=len(ids))
    if phase==1:
        q=np.empty_like(p)
        for k,i in enumerate(ids):
            if arm=='clean':q[k]=clean[i];count['clean']+=1;continue
            kind='grey' if arm in ('real','ssl_real') else 'overlay' if arm=='ssl_overlay' else None
            h=hseed('view-choice',seed,f,ep,start+k,int(i))
            eligible=mapping[kind].get(int(i),[]) if kind else []
            if eligible:q[k]=real[eligible[(h+ep)%len(eligible)]];count[kind]+=1
            else:q[k]=syn[i,h%2];count['synthetic']+=1
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(hseed('geometry-pair',seed,f,phase,ep,start)%(2**63-1))
            p=train.augment(torch.from_numpy(p),8);q=train.augment(torch.from_numpy(q),8)
        return torch.cat((p,q),dim=0),count
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(hseed('geometry-single',seed,f,phase,ep,start)%(2**63-1))
        p=train.augment(torch.from_numpy(p),8)
    return p,count
class Siam(nn.Module):
    def __init__(self,backbone):
        super().__init__();self.backbone=backbone
        self.projector=nn.Sequential(nn.Linear(64,128,bias=False),nn.BatchNorm1d(128),nn.ReLU(),nn.Linear(128,128,bias=False),nn.BatchNorm1d(128,affine=False))
        self.predictor=nn.Sequential(nn.Linear(128,64,bias=False),nn.BatchNorm1d(64),nn.ReLU(),nn.Linear(64,128))
    def encode(self,x):return self.projector(self.backbone.features(x).mean((1,3,4)))
    def forward(self,x):
        z=self.encode(x);p=self.predictor(z);n=len(z)//2
        return -.5*(TF.cosine_similarity(p[:n],z[n:].detach(),dim=1).mean()+TF.cosine_similarity(p[n:],z[:n].detach(),dim=1).mean())
def collapse_probe(m,clean):
    m.eval();z=[]
    with torch.no_grad():
        for k in range(0,min(128,len(clean)),16):
            z.append(m.encode(torch.from_numpy(np.array(clean[k:k+16],copy=True)).cuda()).cpu())
    z=torch.cat(z);u=TF.normalize(z,dim=1);sd=float(u.std(dim=0).mean())
    s=torch.linalg.svdvals(u-u.mean(0));p=s.square();p=p/p.sum().clamp_min(1e-12)
    rank=float(torch.exp(-(p*p.clamp_min(1e-12).log()).sum()))
    return dict(projected_normalized_mean_std=sd,effective_rank=rank,pass_noncollapse=bool(sd>=.01 and rank>=4))
def safe_gpu():
    assert torch.cuda.is_available()
    thermal_ok()
    free,tot=torch.cuda.mem_get_info();assert free>2*1024**3,('GPU free bytes',free)
def fit(arm,fr,seed,f):
    assert arm in ARMS and seed in (42,44) and f in FOLDS and fr in (1.,.5,.25)
    assert arm!='ssl_overlay' or (fr==1 and seed==42)
    d=runpath(arm,fr,seed,f);d.mkdir(parents=True,exist_ok=True)
    a,v,va=roster(f);lab=labeled_indices(a,fr,seed,f);n=len(a)
    arrays,cache=cached_arrays(f,a,v);mapping=view_map(a,v)
    cfg=dict(arm=arm,fraction=fr,seed=seed,fold=f,protocol_sha256=sha(FV/'configs/protocol.json'),
      source_sha256=codehash(),audit_sha256=sha(FV/'qualification/audit.json'),backbone_source_sha256=sha(Path(__file__).with_name('gcnn.py')),
      cache_arrays=cache['arrays'],train_n=n,label_n=len(lab),val_n=len(va),pair_epochs=40,fine_epochs=40,
      family_batch=32,micro_family=8,peak_lr=.002,weight_decay=.0001,label_smoothing=.1,exposure=120*n,
      effective_label_fraction=len(lab)/n,pretrain_ssl=arm.startswith('ssl_'))
    if (d/'config.json').exists():assert j(d/'config.json')==cfg
    else:
        a.to_csv(d/'train_membership.csv',index=False);a.iloc[lab].to_csv(d/'labeled_membership.csv',index=False)
        v.to_csv(d/'derivative_membership.csv',index=False);va[C].to_csv(d/'eval_membership.csv',index=False);write(d/'config.json',cfg)
    if (d/'metadata.json').exists():
        m=j(d/'metadata.json');assert m['config']==cfg and sha(d/'last.pt')==m['checkpoint_sha256'];return m
    if (d/'collapse_rejected.json').exists():return j(d/'collapse_rejected.json')
    torch.set_num_threads(2);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    backbone=build('resgc4').cuda();assert sum(p.numel() for p in backbone.parameters())==602074
    ssl=cfg['pretrain_ssl'];m=Siam(backbone).cuda() if ssl else backbone
    safe_gpu()
    steps=math.ceil(n/32)
    hist=[];startphase=1;startep=1;previous=None;elapsed=0.
    if (d/'last.pt').exists():
        previous=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
        assert previous['config']==cfg;hist=previous['history'];elapsed=previous['elapsed_s']
        startphase=previous['phase'];startep=previous['epoch']+1
        if startphase==1 and startep>40:startphase=2;startep=1
        if startphase==2 and startep>40:pass
        if previous['phase']==1:m.load_state_dict(previous['model'])
        else:backbone.load_state_dict(previous['model'])
        # Restore RNG even at a phase boundary; a resumed fine-tune matches the uninterrupted sequence.
        torch.set_rng_state(previous['rng']);torch.cuda.set_rng_state_all(previous['cuda_rng'])
    t0=time.perf_counter()
    # A phase-1 SSL checkpoint is not used for CE until the train-only collapse gate passes.
    if ssl and startphase==2 and previous is not None and previous['phase']==1:
        q=collapse_probe(m,arrays[0]);write(d/'ssl_collapse.json',q)
        if not q['pass_noncollapse']:
            q=dict(status='collapse_rejected',config=cfg,**q);write(d/'collapse_rejected.json',q);return q
    for phase in (1,2):
        if phase<startphase:continue
        model=m if phase==1 else backbone
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
        sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:train.lr_at(k,40*steps,3*steps))
        ep0=startep if phase==startphase else 1
        if previous is not None and previous['phase']==phase:
            opt.load_state_dict(previous['optimizer']);sched.load_state_dict(previous['scheduler'])
            torch.set_rng_state(previous['rng']);torch.cuda.set_rng_state_all(previous['cuda_rng'])
        for ep in range(ep0,41):
            thermal_ok();model.train();tic=time.perf_counter();torch.cuda.reset_peak_memory_stats()
            pool=np.arange(n) if phase==1 and ssl else lab
            order=family_order(pool,n,seed,f,phase,ep)
            visits=np.bincount(order,minlength=n)
            assert visits[pool].max()-visits[pool].min()<=1
            counts=Counter();loss_sum=0.;updates=0
            for start in range(0,n,32):
                ids=order[start:start+32];opt.zero_grad(set_to_none=True)
                for off in range(0,len(ids),8):
                    sub=ids[off:off+8];x,counts_i=batch_views(arm,sub,phase,ep,start+off,seed,f,arrays,mapping);counts.update(counts_i)
                    x=x.cuda(non_blocking=False)
                    if phase==1 and ssl:loss=model(x)
                    else:
                        y=torch.tensor(a.label.to_numpy()[sub],dtype=torch.long,device='cuda')
                        if phase==1:y=y.repeat(2)
                        loss=TF.cross_entropy(model(x),y,label_smoothing=.1)
                    assert torch.isfinite(loss)
                    (loss*(len(sub)/len(ids))).backward();loss_sum+=float(loss.detach())*len(sub)
                assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
                opt.step();sched.step();updates+=1
            torch.cuda.synchronize()
            row=dict(phase=phase,epoch=ep,train_loss=loss_sum/n,train_s=time.perf_counter()-tic,
              families=n,unique_families=int(np.count_nonzero(visits)),family_min_visits=int(visits[pool].min()),
              family_max_visits=int(visits[pool].max()),view_counts=dict(counts),images=n*(2 if phase==1 else 1),
              labeled_images=0 if phase==1 and ssl else n*(2 if phase==1 else 1),
              unlabeled_images=n*2 if phase==1 and ssl else 0,optimizer_updates=updates,
              peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
            assert sum(counts.values())==row['images']
            hist.append(row)
            state=dict(model=train.cpu_state(model),config=cfg,history=hist,phase=phase,epoch=ep,
              elapsed_s=elapsed+time.perf_counter()-t0,optimizer=opt.state_dict(),scheduler=sched.state_dict(),
              rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
            train.save(d/'last.pt',state);write(d/'history.json',hist)
            print(json.dumps(row),flush=True)
        if phase==1 and ssl:
            q=collapse_probe(m,arrays[0]);write(d/'ssl_collapse.json',q)
            if not q['pass_noncollapse']:
                q=dict(status='collapse_rejected',config=cfg,**q);write(d/'collapse_rejected.json',q);return q
            del m;torch.cuda.empty_cache()
    assert len(hist)==80 and sum(x['images'] for x in hist)==120*n and sum(x['optimizer_updates'] for x in hist)==80*steps
    m=dict(status='complete',config=cfg,checkpoint_sha256=sha(d/'last.pt'),history_sha256=sha(d/'history.json'),
      total_images=sum(x['images'] for x in hist),labeled_images=sum(x['labeled_images'] for x in hist),
      unlabeled_images=sum(x['unlabeled_images'] for x in hist),optimizer_updates=sum(x['optimizer_updates'] for x in hist),
      elapsed_s=elapsed+time.perf_counter()-t0,finished_utc=now())
    write(d/'metadata.json',m);return m

def benchmark(arm,fr,seed,f):
    d=runpath(arm,fr,seed,f);m=j(d/'metadata.json');assert m['checkpoint_sha256']==sha(d/'last.pt')
    _,_,va=roster(f);model=build('resgc4').cuda()
    ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
    assert ck['phase']==2 and ck['epoch']==40 and ck['config']==m['config'];model.load_state_dict(ck['model']);model.eval();del ck
    dest=d/'benchmark';dest.mkdir(exist_ok=True);out={}
    for cond in CONDS:
        thermal_ok();x=rendered('N2',f,cond)
        p,t=train.predict(model,x,torch.device('cuda'),16,False)
        q=va[C].copy();q[PC]=p;q.to_csv(dest/f'{cond}.tmp.csv',index=False);(dest/f'{cond}.tmp.csv').replace(dest/f'{cond}.csv')
        out[cond]=dict(metrics=extra_metrics(va.label.to_numpy(),p),inference_s=t,sha256=sha(dest/f'{cond}.csv'))
    write(d/'benchmark.json',dict(checkpoint_sha256=m['checkpoint_sha256'],conditions=out,eval_membership_sha256=sha(d/'eval_membership.csv')))
    print('BENCH COMPLETE',arm,fr,seed,f,out['identity']['metrics']['weighted_f1'],flush=True)
def cpu_smoke():
    a,v,va=roster(1)
    for fr in (1.,.5,.25):
        ix=labeled_indices(a,fr,42,1);assert len(set(ix))==len(ix)
        order=family_order(ix,len(a),42,1,1,1);z=np.bincount(order,minlength=len(a));assert z[ix].max()-z[ix].min()<=1
    assert set(labeled_indices(a,.25,42,1))<=set(labeled_indices(a,.5,42,1))
    m=build('resgc4');assert sum(p.numel() for p in m.parameters())==602074
    # Check all matched pair paths without opening derivative pixels.
    n=4;clean=np.zeros((n,3,32,32),np.float32);syn=np.ones((n,2,3,32,32),np.float32);real=np.full((2,3,32,32),2,np.float32)
    mp={'grey':{0:[0]},'overlay':{1:[1]}};ids=np.arange(n)
    for arm in ARMS:
        x,c=batch_views(arm,ids,1,1,0,42,1,(clean,syn,real),mp)
        assert x.shape==(8,3,32,32) and sum(c.values())==8
        assert c['grey']==(1 if arm in ('real','ssl_real') else 0)
        assert c['overlay']==(1 if arm=='ssl_overlay' else 0)
        x,c=batch_views(arm,ids,2,1,0,42,1,(clean,syn,real),mp)
        assert x.shape==(4,3,32,32) and c=={'clean':4}
    native=np.full((256,256,3),100,np.uint8);z=synthetic_raw(native,'smoke',0)
    assert z.shape==native.shape and z.dtype==np.uint8 and np.array_equal(z,synthetic_raw(native,'smoke',0))
    # No CUDA work while the architectural campaign is using the device.
    torch.set_num_threads(2);q=Siam(m);x=torch.randn(4,3,32,32);loss=q(x);loss.backward()
    assert torch.isfinite(loss) and any(p.grad is not None and p.grad.abs().sum()>0 for p in q.parameters())
    assert all(p.grad is None for p in q.backbone.head.parameters())
    # Explicit test of stop-gradient on detached target.
    z=torch.randn(4,128,requires_grad=True);p=torch.randn(4,128,requires_grad=True);(-TF.cosine_similarity(p,z.detach(),dim=1).mean()).backward()
    assert z.grad is None and p.grad is not None
    write(FV/'qualification/cpu_smoke.json',dict(status='PASS',cpu_only=True,source_sha256=codehash(),sampling='nested/equal-weight cyclic',ssl_stop_gradient=True,finite_gradient=True))
    print('CPU FAMILY/SSL SMOKE PASS')
def gpu_qualify():
    safe_gpu();torch.manual_seed(42);model=Siam(build('resgc4')).cuda();x=torch.randn(16,3,128,128,device='cuda')
    torch.cuda.reset_peak_memory_stats();loss=model(x);loss.backward();opt=torch.optim.AdamW(model.parameters(),lr=.002);opt.step()
    assert torch.isfinite(loss) and any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
    assert torch.cuda.max_memory_allocated()<3500*2**20
    write(FV/'qualification/gpu_smoke.json',dict(status='PASS',source_sha256=codehash(),loss=float(loss.detach()),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,device=torch.cuda.get_device_name()))
if __name__=='__main__':
    op=sys.argv[1]
    if op=='smoke':cpu_smoke()
    elif op=='gpu_qualify':gpu_qualify()
    else:
        arm,fr,seed,f=sys.argv[2:];args=(arm,float(fr),int(seed),int(f))
        if op=='fit':fit(*args)
        elif op=='bench':benchmark(*args)
        else:raise ValueError(op)
