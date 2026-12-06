"""Full 256-token readouts of outer-fold HP6. RAM-only cache, no new disk token bank."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='4'
import sys,time,math,hashlib,gc
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
from hp_wave11_data import R,j,dump
from hp_wave11_train import guard,cool,runpath
from hp_wave5_audit import W5,STRICT,load_strict,cache_info
from hp_wave10_spatial import arch,prob_write,image_condition,prior_prob,schedule
from hp_wave2 import DEVICE,seed_all,prefix,tail,reset,sync,hardware
from hp_wave2_train import tensor_batch,torch_atomic,EpochMonitor
from hp_wave3 import COLS,PC,aggregate,score
from hp_wave5_train import enrich
from hp_foundation import sha
NAMES=['E0','E1','E2','E3']
class FullHead(nn.Module):
    def __init__(self,name):
        super().__init__();self.name=name;self.drop=nn.Dropout(.1)
        if name=='E0':self.read=nn.Linear(768,10)
        else:
            self.proj=nn.Linear(768,64);self.query=nn.Parameter(torch.randn(4 if name=='E3' else 1,64)/8);self.read=nn.Linear(64 if name=='E1' else 128 if name=='E2' else 64*5,10)
    def forward(self,g,t):
        if self.name=='E0':return self.read(self.drop(F.layer_norm(g,(768,))))
        v=self.proj(F.layer_norm(t,(768,)));a=(v@self.query.T/8).softmax(1);z=(a.transpose(1,2)@v).flatten(1)
        if self.name!='E1':z=torch.cat([self.proj(F.layer_norm(g,(768,))),z],1)
        return self.read(self.drop(F.layer_norm(z,(z.shape[-1],))))
def available():
    return int(next(l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemAvailable:')))*1024
def extract(f,d):
    n=len(d);need=n*4*257*768*2+n*4*768*4;assert available()>need+2*2**30,'BUDGET_STOP: host RAM'
    m,h,ck=arch(f);path,meta,ids,p=cache_info(6);ix=pd.Index(ids.id).get_indexer(d.id);assert (ix>=0).all()
    g=np.empty((n,4,768),np.float32);t=np.empty((n,4,256,768),np.float16);reset();sync();st=time.perf_counter();maxerr=0.
    with torch.inference_mode():
        for k in range(0,n,16):
            if k%160==0:cool();assert available()>2*2**30,'BUDGET_STOP: host RAM reserve'
            ii=np.arange(k,min(k+16,n))
            for v in range(4):
                z=tail(m,tensor_batch(p,ix[ii],np.full(len(ii),v),DEVICE),6);g[ii,v]=z[:,0].cpu().numpy();t[ii,v]=z[:,1:].half().cpu().numpy();maxerr=max(maxerr,float((z[:,1:]-z[:,1:].half().float()).abs().max()))
        va=np.flatnonzero(d.fold.eq(f));ll=[]
        for k in range(0,len(va),64):
            q=va[k:k+64];ll.append(h(torch.from_numpy(g[q]).to(DEVICE)).cpu().numpy())
    sync();v=d.iloc[va].reset_index(drop=True);z=aggregate(np.concatenate(ll),'prob');a=prior_prob(v,'identity');err=float(abs(z-a).max());assert np.allclose(z,a,atol=2e-5,rtol=2e-5) and np.array_equal(z.argmax(1),a.argmax(1))
    # Hash the RAM content once, deterministic feature reconstruction from verified checkpoint.
    dig=hashlib.sha256();dig.update(memoryview(g).cast('B'));dig.update(memoryview(t).cast('B'));q=R/'spatial'/f'fold{f}';q.mkdir(parents=True,exist_ok=True);d[COLS].to_csv(q/'ids.csv',index=False)
    dump(q/'ram_cache.json',dict(checkpoint=ck,prefix_sha256=meta['prefix_sha256'],strict_sha256=sha(STRICT),cache_sha256=dig.hexdigest(),shape_cls=list(g.shape),shape_tokens=list(t.shape),bytes=g.nbytes+t.nbytes,seconds=time.perf_counter()-st,quantization_max_abs=maxerr,replay_max_abs=err,hardware=hardware(),scope='outer fold safe; RAM only; deterministic reconstruction; FP32 backbone, stored FP16 patch tokens'))
    del m,h;torch.cuda.empty_cache();return g,t,dig.hexdigest()
def fit_all(f,names):
    d=load_strict();todo=[n for n in names if not (runpath(n,f)/'metrics.json').exists()]
    if not todo:return
    g,t,digest=extract(f,d);tr=np.flatnonzero(d.fold.ne(f));va=np.flatnonzero(d.fold.eq(f));assert set(d.group.iloc[tr]).isdisjoint(d.group.iloc[va])
    for n in todo:
        guard();out=runpath(n,f);out.mkdir(parents=True,exist_ok=True);seed_all(42);m=FullHead(n).to(DEVICE);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);sch,steps=schedule(opt,len(tr));cfg=dict(name=n,fold=f,epochs=20,seed=42,cache_sha256=digest,strict_sha256=sha(STRICT),protocol_sha256=sha(R/'protocol.json'),parameters=sum(p.numel() for p in m.parameters()),source_sha256=sha(__file__),scope='frozen outer HP6; full 256-token attention; C4; fixed20, exact matched head refit E0')
        if (out/'config.json').exists():assert j(out/'config.json')==cfg
        else:dump(out/'config.json',cfg);d.iloc[tr].to_csv(out/'training_membership.csv',index=False);d.iloc[va].to_csv(out/'evaluation_membership.csv',index=False)
        last=out/'last.pt';final=out/'final.pt';hist=[];first=0
        if final.exists():
            ck=torch.load(final,map_location='cpu',weights_only=True);m.load_state_dict(ck['state']);hist=ck['history'];first=20
        elif last.exists():
            ck=torch.load(last,map_location='cpu',weights_only=True);assert ck['config']==cfg;m.load_state_dict(ck['state']);hist=ck['history'];first=ck['epoch']
            if first<20:opt.load_state_dict(ck['optimizer']);sch.load_state_dict(ck['scheduler'])
            else:last.replace(final)
        def pred(ii,v):
            a=torch.from_numpy(np.ascontiguousarray(g[ii,v])).to(DEVICE)
            b=torch.from_numpy(np.ascontiguousarray(t[ii,v].astype(np.float32))).to(DEVICE) if n!='E0' else torch.empty((len(ii),1,768),device=DEVICE)
            return m(a,b)
        for ep in range(first,20):
            cool();seed_all(42+ep+1000);rng=np.random.default_rng(42+ep+1000);ii=rng.permutation(tr);views=rng.integers(0,4,len(ii));m.train();reset();sync();mon=EpochMonitor(True);mon.start();st=time.perf_counter();loss=0;up=0
            for k in range(0,len(ii),32):
                if k%320==0:guard()
                q=ii[k:k+32];opt.zero_grad(set_to_none=True);y=torch.from_numpy(d.label.to_numpy()[q]).long().to(DEVICE);l=F.cross_entropy(pred(q,views[k:k+len(q)]),y);assert torch.isfinite(l);l.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters());nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();sch.step();loss+=float(l.detach())*len(q);up+=1
            sync();hw=hardware();hw.update(mon.finish());hist.append(dict(epoch=ep+1,loss=loss/len(ii),seconds=time.perf_counter()-st,hardware=hw,exposures=len(ii),optimizer_updates=up));state=dict(state=m.state_dict(),epoch=ep+1,history=hist,config=cfg)
            if ep<19:state.update(optimizer=opt.state_dict(),scheduler=sch.state_dict())
            torch_atomic(state,last);dump(out/'history.json',hist)
            if ep==19:last.replace(final)
            print('SPATIAL',n,f,ep+1,hist[-1]['loss'],flush=True);assert hw.get('temperature_max_c',0)<90,'BUDGET_STOP: thermal'
        m.eval();ll=[];st=time.perf_counter()
        with torch.inference_mode():
            for k in range(0,len(va),32):
                q=va[k:k+32];ll.append(np.stack([pred(q,np.full(len(q),v)).cpu().numpy() for v in range(4)],1))
        z=aggregate(np.concatenate(ll),'prob');v=d.iloc[va].reset_index(drop=True);prob_write(out/'probabilities.csv',v,z);dump(out/'metrics.json',dict(metrics=enrich(score(v,z)),config=cfg,checkpoint_sha256=sha(final),probabilities_sha256=sha(out/'probabilities.csv'),seconds=sum(x['seconds'] for x in hist),exposures=20*len(tr),updates=20*steps,peak_reserved=max(x['hardware']['peak_reserved_mib'] for x in hist),peak_temp=max(x['hardware'].get('temperature_max_c',0) for x in hist),inference_seconds=time.perf_counter()-st))
        print('FIT FULL PATCH',n,f,score(v,z)['weighted_f1'],flush=True)
    del g,t;gc.collect()
def bench(n,f):
    d=load_strict();v=d[d.fold.eq(f)].reset_index(drop=True);out=runpath(n,f);m,_,_=arch(f);h=FullHead(n).to(DEVICE);ck=torch.load(out/'final.pt',map_location='cpu',weights_only=True);h.load_state_dict(ck['state']);h.eval()
    for c in ['mixture_A','blur_1.5','perm_RBG']:
        p=out/f'{c}.csv';q=out/f'{c}.json'
        if q.exists():assert sha(p)==j(q)['probabilities_sha256'];continue
        cool();reset();sync();st=time.perf_counter();ll=[]
        with torch.inference_mode():
            for k in range(0,len(v),16):
                if k%160==0:guard()
                x=torch.stack([image_condition(i,c) for i in v.id.iloc[k:k+16]]).to(DEVICE);a=[]
                for r in range(4):
                    z=tail(m,prefix(m,torch.rot90(x,r,(-2,-1)),6),6);a.append(h(z[:,0],z[:,1:].half().float()).cpu().numpy())
                ll.append(np.stack(a,1))
        sync();a=aggregate(np.concatenate(ll),'prob');prob_write(p,v,a);dump(q,dict(condition=c,probabilities_sha256=sha(p),metrics=enrich(score(v,a)),seconds=time.perf_counter()-st,hardware=hardware()))
if __name__=='__main__':
    torch.set_num_threads(4)
    if sys.argv[1]=='fit':fit_all(int(sys.argv[2]),sys.argv[3:])
    else:bench(sys.argv[2],int(sys.argv[3]))
