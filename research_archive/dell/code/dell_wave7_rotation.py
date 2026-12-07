"""One finite-bank continuous-angle rotation arm and matched finite D4 control.
Original training pixels -> center rotation -> existing RGB224 preprocessing -> frozen prefix.
Evaluation remains existing D4 cache. No fold0/test access, no automatic final fit.
"""
import hashlib,json,math,time,platform,resource
from pathlib import Path
import numpy as np,pandas as pd,torch
from PIL import Image,ImageOps
import torch.nn.functional as F
from dell_wave4_contract import ROOT,MAN,SPL,COLS,PC,clean,checked_probs,require,sha,write_json
from dell_wave2_finetune import init,prefix,tail,statehash
from dell_wave5_cache import clean_cache,prefix_hash,WEIGHT
from dell_wave5_train import model,logits,frozen_hash,bn_hash,evaluate,sync,save_probs
from dell_wave7_analysis import metrics,compare
from dell_wave7_release import O,G,verify_pins
DEV='xpu';SEED=42;VIEWS=8
def read(p):return json.loads(p.read_text())
def rotation_params(id,v):
    # Stratified uniform angles (one per quadrant in each reflection coset).
    # The same deterministic view-index draw is used in both training arms.
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'wave7-v1|{id}|{v}'.encode()).digest()[:8],'little'))
    return float(90*(v%4)+rng.uniform(0,90)),v>=4
def transform(id,v,c):
    angle,flip=rotation_params(id,v)
    with Image.open(ROOT/'data/train'/f'{id}.png') as im:
        im=im.convert('RGB');require(im.size==(256,256),'geometry')
        a=np.asarray(im);border=np.concatenate([a[:8].reshape(-1,3),a[-8:].reshape(-1,3),a[8:-8,:8].reshape(-1,3),a[8:-8,-8:].reshape(-1,3)])
        fill=tuple(int(x) for x in np.rint(np.median(border,axis=0)))
        if flip:im=ImageOps.mirror(im)
        # Keep the 256 square canvas, no zoom/crop beyond rotation of corners.
        im=im.rotate(angle,resample=Image.Resampling.BICUBIC,expand=False,center=(128,128),fillcolor=fill)
        im=im.resize((224,224),Image.Resampling.BICUBIC)
        x=np.asarray(im,np.float32)/255
    return torch.from_numpy(((x-np.asarray(c['mean'],np.float32))/np.asarray(c['std'],np.float32)).transpose(2,0,1).copy())
def build_bank(d,ix,name):
    # Only allowed training indices are supplied; fold4 screen bank excludes fold4.
    require(len(ix)==len(set(ix)) and set(d.fold.iloc[ix])<={1,2,3,4},'training bank scope')
    out=O/name;require(not out.exists(),'refuse overwrite bank');out.mkdir()
    m,c=init();m=m.to(DEV).eval();ph=prefix_hash(m)
    require(ph==read(O.parent/'wave5/cache_report.json')['prefix_state_sha256'],'prefix')
    rows=d.iloc[ix].reset_index(drop=True);rows[COLS].to_csv(out/'ids.csv',index=False)
    angles=np.array([[rotation_params(id,v)[0] for id in rows.id] for v in range(VIEWS)])
    np.save(out/'angles.npy',angles)
    a=np.lib.format.open_memmap(out/'prefix.tmp.npy',mode='w+',dtype=np.float32,shape=(VIEWS,len(ix),160,14,14))
    t=time.perf_counter();torch.xpu.reset_peak_memory_stats()
    with torch.inference_mode():
        for v in range(VIEWS):
            for j in range(0,len(rows),16):
                x=torch.stack([transform(id,v,c) for id in rows.id.iloc[j:j+16]]).to(DEV)
                a[v,j:j+len(x)]=prefix(m,x).cpu().numpy()
            print('BANK',name,v+1,VIEWS,flush=True)
        # Recompute samples from raw training images independently of cache reading.
        errs=[]
        for v,j in [(0,0),(3,len(rows)//2),(7,len(rows)-1)]:
            x=transform(rows.id.iloc[j],v,c).unsqueeze(0).to(DEV)
            q=prefix(m,x).cpu().numpy()[0];e=float(np.max(abs(q-a[v,j])));errs.append(e)
            require(np.allclose(q,a[v,j],rtol=2e-4,atol=3e-5),'direct cache replay')
    a.flush();del a;(out/'prefix.tmp.npy').rename(out/'prefix.npy')
    report=dict(shape=[VIEWS,len(ix),160,14,14],dtype='float32',views=8,seed=SEED,angles_sha256=sha(out/'angles.npy'),ids_sha256=sha(out/'ids.csv'),sha256=sha(out/'prefix.npy'),bytes=(out/'prefix.npy').stat().st_size,pretrained=WEIGHT,prefix_state_sha256=ph,manifest=MAN,split=SPL,training_folds=sorted(int(v) for v in rows.fold.unique()),policy='per-ID per-view deterministic uniform within quadrant, four unreflected and four reflected views; original RGB256 bicubic rotation about center (128,128), fixed canvas, median 8-pixel border fill, then bicubic RGB224 and original normalization; finite bank, no stochastic online angle resampling',replay_max_abs=max(errs),seconds=time.perf_counter()-t,peak_xpu_mib=torch.xpu.max_memory_allocated()/2**20,source_sha256=sha(Path(__file__)))
    write_json(out/'metadata.json',report);print('BANK COMPLETE',name,report,flush=True)
def load_bank(d,name):
    out=O/name;r=read(out/'metadata.json');ids=pd.read_csv(out/'ids.csv');require(sha(out/'ids.csv')==r['ids_sha256'] and sha(out/'prefix.npy')==r['sha256'] and sha(out/'angles.npy')==r['angles_sha256'],'cache hashes')
    require(r['pretrained']==WEIGHT and r['manifest']==MAN and r['split']==SPL,'cache provenance')
    require(ids[COLS].equals(d.set_index('id').loc[ids.id].reset_index()[COLS]),'cache membership')
    a=np.load(out/'prefix.npy',mmap_mode='r');require(list(a.shape)==r['shape'] and a.dtype==np.float32,'cache shape')
    return a,{id:j for j,id in enumerate(ids.id)},r
def train(d,z,md,fold,kind,banks):
    tr=np.flatnonzero(d.fold!=fold);va=np.flatnonzero(d.fold==fold);require(set(d.iloc[tr].group).isdisjoint(d.iloc[va].group),'leakage')
    exp={'identity':'DELL-W7-001','continuous':'DELL-W7-002','d4':'DELL-W7-003-control'}[kind]
    dest=O/'runs'/f'{exp}_fold{fold}_seed42';require(not dest.exists(),'refuse overwrite');dest.mkdir(parents=True)
    m,h,opt=model(SEED);ph=prefix_hash(m);require(ph==read(O.parent/'wave5/cache_report.json')['prefix_state_sha256'],'prefix identity')
    fr,bn=frozen_hash(m),bn_hash(m);train0=statehash((k,v) for k,v in m.named_parameters() if v.requires_grad)
    ids=d.id.to_numpy();lookup={}
    for a,mapping,r in banks:
        require(r['prefix_state_sha256']==ph,'bank model')
        for k,v in mapping.items():require(k not in lookup,'duplicate bank ID');lookup[k]=(a,v)
    if kind=='continuous':require(all(ids[i] in lookup for i in tr),'bank membership')
    steps=math.ceil(len(tr)/16);gen=torch.Generator().manual_seed(SEED);vrng=np.random.default_rng(SEED+700)
    cfg=dict(experiment=exp,kind=kind,fold=fold,seed=SEED,epochs=12,batch=16,optimizer_updates=12*steps,head_lr=.001,backbone_lr=3e-5,weight_decay=.01,dropout=.3,clip=5.,precision='BF16 train FP32 eval',pretrained=WEIGHT,manifest=MAN,split=SPL,train_count=len(tr),evaluation_count=len(va),prefix_state_sha256=ph,clean_cache_sha256=md['sha256'],banks=[r for _,_,r in banks] if kind=='continuous' else [],view_sampling='independent uniform view index 0..7 per image exposure; separate RNG seed742' if kind!='identity' else 'identity only',evaluation='D4 mean probabilities',source_sha256=sha(Path(__file__)),class_order=list(range(10)))
    write_json(dest/'config.json',cfg);d.iloc[tr][COLS].to_csv(dest/'train_ids.csv',index=False);yall=torch.tensor(d.label.to_numpy());hist=[];updates=seen=0;t=time.perf_counter();torch.xpu.reset_peak_memory_stats()
    for ep in range(1,13):
        e0=time.perf_counter();m.eval();h.train();factor=min(1.,ep/2)*(.1+.9*(1+math.cos(math.pi*(ep-1)/11))/2)
        for pg,lr in zip(opt.param_groups,[.001,3e-5]):pg['lr']=lr*factor
        total=0.;n=0
        for jj in torch.randperm(len(tr),generator=gen).split(16):
            ii=tr[jj.numpy()];views=vrng.integers(0,8,len(ii)) if kind!='identity' else np.zeros(len(ii),dtype=int)
            if kind=='continuous':
                x=np.stack([lookup[ids[i]][0][v,lookup[ids[i]][1]] for i,v in zip(ii,views)])
            else:x=np.array(z[views,ii],copy=True)
            x=torch.from_numpy(x).to(DEV);y=yall[ii].to(DEV);opt.zero_grad(set_to_none=True)
            with torch.autocast(DEV,dtype=torch.bfloat16):loss=F.cross_entropy(logits(h,tail(m,x)),y)
            require(torch.isfinite(loss).item(),'nonfinite loss');loss.backward();torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']],5,error_if_nonfinite=True);opt.step()
            n+=len(ii);total+=loss.item()*len(ii);updates+=1
        seen+=n;hist.append(dict(epoch=ep,updates=updates,exposure=n,loss=total/n,lr_factor=factor,seconds=time.perf_counter()-e0));pd.DataFrame(hist).to_csv(dest/'history.csv',index=False);print(exp,fold,hist[-1],flush=True)
    sync();duration=time.perf_counter()-t
    require(updates==12*steps and seen==12*len(tr) and fr==frozen_hash(m) and bn==bn_hash(m) and train0!=statehash((k,v) for k,v in m.named_parameters() if v.requires_grad),'matched exposure/frozen state')
    torch.save(dict(epoch=12,state={k:v.detach().cpu() for k,v in m.named_parameters() if v.requires_grad},head=h.state_dict(),config=cfg,history=hist),dest/'final.tmp');(dest/'final.tmp').rename(dest/'final.pt')
    p,_=evaluate(m,h,z,va);save_probs(dest/'predictions.csv',d.iloc[va][COLS],p)
    r=dict(**metrics(d.iloc[va],p),training_seconds=duration,peak_xpu_mib=torch.xpu.max_memory_allocated()/2**20,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,optimizer_updates=updates,clean_exposure=seen,checkpoint_sha256=sha(dest/'final.pt'),prediction_sha256=sha(dest/'predictions.csv'),frozen_bn_unchanged=True)
    write_json(dest/'metrics.json',r);print('COMPLETE',exp,fold,r['weighted_f1'],r['macro_f1'],flush=True)
    return p
def fold_results(d,fold,ps):
    va=d[d.fold==fold].reset_index(drop=True);h=checked_probs(O/'hp4_development/hp4.csv',d.id,d)[d.fold==fold];x=checked_probs(G/'x58.csv',d.id,d)[d.fold==fold];ds=checked_probs(G/'dell.csv',d.id,d)[d.fold==fold]
    allp={**ps,**{f'ensemble_{k}':.6*h+.2*x+.2*p for k,p in ps.items()},'ensemble_dell3':.6*h+.2*x+.2*ds}
    a,b,c=compare(va,{k:allp[k] for k in ('d4','continuous','identity')},'d4')
    e,f,g=compare(va,{k:allp[k] for k in ('ensemble_d4','ensemble_continuous','ensemble_identity','ensemble_dell3')},'ensemble_d4')
    out=O/f'fold{fold}_rotation_comparison';out.mkdir()
    pd.DataFrame(a+e).to_csv(out/'comparison.csv',index=False);write_json(out/'details.json',{**b,**f})
    for k,p in allp.items():save_probs(out/f'{k}.csv',va,p)
    return {r['name']:r for r in a+e}
def pipeline():
    torch.set_num_threads(4);n=verify_pins();d=clean().query('fold != 0').reset_index(drop=True);z,md=clean_cache(d);tr=np.flatnonzero(d.fold!=4)
    # The Wave6 baseline is identity-only and thus not a matched finite-view
    # control. Refit all three arms with identical new loop and seed.
    # Inspect only training-image border statistics, not evaluation pixels.
    sample=[]
    for i in tr[:16]:
        with Image.open(ROOT/'data/train'/f'{d.id.iloc[i]}.png') as im:
            a=np.asarray(im.convert('RGB'),np.float32);edge=np.concatenate([a[:8].reshape(-1,3),a[-8:].reshape(-1,3),a[8:-8,:8].reshape(-1,3),a[8:-8,-8:].reshape(-1,3)])
            sample.append(dict(id=d.id.iloc[i],border_median=np.median(edge,axis=0).tolist(),border_mad=np.median(abs(edge-np.median(edge,axis=0)),axis=0).tolist()))
    write_json(O/'training_only_border_audit.json',sample)
    build_bank(d,tr,'continuous_bank_folds123');banks=[load_bank(d,'continuous_bank_folds123')]
    ps={k:train(d,z,md,4,k,banks) for k in ('identity','d4','continuous')}
    r=fold_results(d,4,ps);s=r['continuous'];b=r['d4'];e=r['ensemble_continuous'];eb=r['ensemble_d4']
    # Conservative screen against the matched D4 control and identity reference:
    # the identity check prevents promotion merely for undoing D4 regression.
    standalone=(s['weighted_f1']-b['weighted_f1']>=.010 and s['macro_f1']>=b['macro_f1'] and s['weighted_f1']>=r['identity']['weighted_f1'] and e['weighted_f1']>=eb['weighted_f1']-.002)
    ensemble=(e['weighted_f1']-eb['weighted_f1']>=.005 and e['macro_f1']>=eb['macro_f1'] and e['weighted_f1']>=r['ensemble_identity']['weighted_f1'])
    promote=bool(standalone or ensemble);write_json(O/'augmentation_promotion.json',dict(promoted=promote,standalone_gate=bool(standalone),ensemble_gate=bool(ensemble),standalone_delta=s['delta'],ensemble_delta=e['delta'],rule='against matched finite D4: +.010 standalone and macro nondecrease, ensemble decline <=.002; or +.005 ensemble and macro nondecrease; must also not underperform identity on corresponding metric; nominal screening'))
    if promote:
        # Only now can fold4 images enter augmentation bank for training other folds.
        build_bank(d,np.flatnonzero(d.fold==4),'continuous_bank_fold4_for_confirmation');banks.append(load_bank(d,'continuous_bank_fold4_for_confirmation'))
        for fold in (1,2,3):
            fold_results(d,fold,{k:train(d,z,md,fold,k,banks) for k in ('identity','d4','continuous')})
        for subset in ([1,2,3],[1,2,3,4]):
            dd=d[d.fold.isin(subset)].reset_index(drop=True);allp={}
            for k in ('identity','d4','continuous','ensemble_identity','ensemble_d4','ensemble_continuous','ensemble_dell3'):
                a=pd.concat([pd.read_csv(O/f'fold{f}_rotation_comparison/{k}.csv') for f in subset]).set_index('id').loc[dd.id].reset_index();require(a[COLS].equals(dd[COLS]),'pooled IDs');allp[k]=a[PC].to_numpy()
            ss=compare(dd,{k:allp[k] for k in ('d4','continuous','identity')},'d4');ee=compare(dd,{k:allp[k] for k in ('ensemble_d4','ensemble_continuous','ensemble_identity','ensemble_dell3')},'ensemble_d4')
            name='confirmation_folds123' if len(subset)==3 else 'complete_four_folds';write_json(O/(name+'.json'),dict(standalone=ss[0],ensemble=ee[0],details={**ss[1],**ee[1]},perfold=ss[2]+ee[2]))
    require(verify_pins()==n,'protected files changed');write_json(O/'augmentation_complete.json',dict(promoted=promote,protected_count=n,no_test=True,no_fold0=True,no_upload=True))
if __name__=='__main__':pipeline()
