"""Fixed-budget regularized/rotation and corruption fine-tuning, development only.
All image transforms are represented by their actual frozen-prefix features.
No validation-selected checkpoints. Sequential XPU execution.
"""
import argparse,json,time,math,os,resource
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from PIL import Image
from sklearn.preprocessing import StandardScaler
from dell_wave2_finetune import ROOT,OUT,MAN,SPL,NAME,DEV,init,head,combine,prefix,tail,getdata,arr,sha,ac,score
from dell_wave3_rotation import view,make_cache,C
from dell_wave3_ensemble import ref,write,save
W=OUT/'wave3'; W2=OUT/'wave2'
def cache_corruption(d,fold):
    path=W/f'corruption_cache_fold{fold}';path.mkdir(exist_ok=True)
    gp=W2/'grey_pair_audit_v2/grey_corrections_v2.csv';assert sha(gp)=='34120ad241f6f008acbf76f4607fb373861cb6520c1f963289cbc2d8da9a97b1'
    g=pd.read_csv(gp);g=g[g.accepted].reset_index(drop=True); assert len(g)==721 and (g.fold!=0).all()
    clean=d.set_index('id');assert all(clean.loc[r.clean_id,'fold']==r.fold and clean.loc[r.clean_id,'group']==r.group and clean.loc[r.clean_id,'label']==r.proposed_label for r in g.itertuples())
    gt=g[g.fold!=fold].reset_index(drop=True);va=d[d.fold==fold].reset_index(drop=True)
    p=path/'prefix.npz'; meta=path/'metadata.json'
    if meta.exists():
        md=json.loads(meta.read_text());assert md['sha256']==sha(p);z=np.load(p,allow_pickle=False);assert np.array_equal(z['grey_ids'],g.grey_id.to_numpy(dtype=str)) and np.array_equal(z['synthetic_train_source'],gt.clean_id.to_numpy(dtype=str)) and np.array_equal(z['synthetic_val_ids'],va.id.to_numpy(dtype=str));return g,gt,va,z
    m,c=init();m=m.to(DEV).eval();mean=np.array(c['mean'],np.float32);std=np.array(c['std'],np.float32);rng=np.random.default_rng(42+fold); provenance=[];t=time.perf_counter()
    def synthetic(id,r,partition):
        with Image.open(ROOT/'data/train'/f'{id}.png') as im:x=np.asarray(im.convert('RGB'),dtype=np.float32)
        gain=np.array([r.gain_r,r.gain_g,r.gain_b],np.float32);offset=np.array([r.offset_r,r.offset_g,r.offset_b],np.float32);noise=np.array([r.noise_r,r.noise_g,r.noise_b],np.float32)
        y=np.clip(x*gain+offset+rng.normal(0,noise,size=x.shape),0,255).round().astype(np.uint8)
        z=np.asarray(Image.fromarray(y).resize((224,224),Image.Resampling.BICUBIC),dtype=np.float32)/255.
        provenance.append(dict(id=id,source_photometry=r.grey_id,partition=partition))
        return torch.from_numpy(((z-mean)/std).transpose(2,0,1).copy())
    def encode(items,fn):
        rows=[]
        with torch.inference_mode():
            for j in range(0,len(items),16):rows.append(prefix(m,torch.stack([fn(r) for r in items[j:j+16]]).to(DEV)).cpu().numpy())
        return np.concatenate(rows)
    grey=encode(list(g.itertuples()),lambda r:arr(r.grey_id,mean,std))
    sy=encode(list(gt.itertuples()),lambda r:synthetic(r.clean_id,r,'train'))
    params=gt.iloc[rng.integers(0,len(gt),len(va))];sv=encode(list(zip(va.id,params.itertuples())),lambda z:synthetic(z[0],z[1],'eval'))
    np.savez(p,grey_ids=g.grey_id.to_numpy(dtype=str),grey=grey,synthetic_train_source=gt.clean_id.to_numpy(dtype=str),synthetic_train=sy,synthetic_val_ids=va.id.to_numpy(dtype=str),synthetic_val=sv)
    pd.DataFrame(provenance).to_csv(path/'synthetic_provenance.csv',index=False)
    write(meta,dict(sha256=sha(p),correction_sha256=sha(gp),manifest=MAN,split=SPL,fold=fold,seed=42+fold,seconds=time.perf_counter()-t,photometry='training fold pair fitted gain offset noise only',checkpoint=sha(OUT/'direct_weights'/f'{NAME}.safetensors')))
    return g,gt,va,np.load(p,allow_pickle=False)
def run(arm,fold,seed,epochs=12):
    assert fold in (1,2,3,4);torch.set_num_threads(4);torch.manual_seed(seed);np.random.seed(seed)
    d,phys,cols=getdata();r=ref();assert d[r.columns].equals(r)
    a=make_cache(d);tr=np.flatnonzero(d.fold.to_numpy()!=fold);va=np.flatnonzero(d.fold.to_numpy()==fold);n=len(tr);batch=16;steps=math.ceil(n/batch)
    corruption=arm in ('020','021','022','023')
    hybrid=not corruption and arm!='010i';rotate=arm in ('011','013');regular=arm in ('012','013')
    out=W/f'DELL-W3-{arm}_fold{fold}_seed{seed}_ep{epochs}';out.mkdir(exist_ok=True)
    if (out/'metrics.json').exists():return
    source=d.iloc[tr][['id','label','group','fold']].copy().reset_index(drop=True);source['kind']='clean'
    X=None;extra=None
    if corruption:
        g,gt,vd,z=cache_corruption(d,fold);gi=pd.Index(g.grey_id).get_indexer(gt.grey_id)
        if arm=='021':
            sub=np.random.default_rng(42).choice(len(gt),len(gt)//2,replace=False);sub.sort()
        elif arm in ('022','023'):sub=np.arange(len(gt))
        else:sub=np.array([],dtype=int)
        if len(sub):
            q=gt.iloc[sub]
            extra=z['synthetic_train'][sub] if arm=='023' else z['grey'][gi[sub]]
            more=pd.DataFrame(dict(id=('synthetic:'+q.grey_id if arm=='023' else q.grey_id).to_numpy(),label=q.proposed_label.to_numpy(),group=q.group.to_numpy(),fold=q.fold.to_numpy(),kind='synthetic' if arm=='023' else 'grey'))
            source=pd.concat([source,more],ignore_index=True)
        groups,inv,cnt=np.unique(source.group,return_inverse=True,return_counts=True);by=[np.flatnonzero(inv==i) for i in range(len(groups))]
        source['sampling_probability']=1/(len(groups)*cnt[inv])
    else:source['sampling_probability']=1/n
    assert not set(source.group)&set(d.iloc[va].group)
    source.to_csv(out/'train_ids.csv',index=False)
    scaler=StandardScaler().fit(phys[tr]);ph=torch.tensor(scaler.transform(phys),dtype=torch.float32);np.savez(out/'scaler.npz',mean=scaler.mean_,scale=scaler.scale_)
    # Reset after any cache construction so all matched arms start identically.
    torch.manual_seed(seed);np.random.seed(seed)
    y=torch.tensor(source.label.to_numpy());m,_=init();h=head(hybrid);m=m.to(DEV).eval();h=h.to(DEV)
    if regular:h[2].p=.4
    lr=1.5e-5 if regular else 3e-5;wd=.05 if regular else .01;smooth=.1 if regular else 0.
    opt=torch.optim.AdamW([{'params':h.parameters(),'lr':.001},{'params':[p for p in m.parameters() if p.requires_grad],'lr':lr}],weight_decay=wd)
    gen=torch.Generator().manual_seed(seed);rg=np.random.default_rng(seed);rg_group=np.random.default_rng(seed+1000);hist=[];start_ep=1
    config=dict(arm=arm,fold=fold,seed=seed,epochs=epochs,batch=batch,steps_per_epoch=steps,trainable=sum(p.numel() for p in h.parameters())+sum(p.numel() for p in m.parameters() if p.requires_grad),total=sum(p.numel() for p in h.parameters())+sum(p.numel() for p in m.parameters()),manifest=MAN,split=SPL,checkpoint=sha(OUT/'direct_weights'/f'{NAME}.safetensors'),prefix_cache=sha(C/'metadata.json'),correction_cache=sha(W/f'corruption_cache_fold{fold}/metadata.json') if corruption else None,train_count=len(source),groups=int(source.group.nunique()),hybrid=hybrid,rotation='uniform C4 per example per epoch' if rotate else 'none',weight_decay=wd,label_smoothing=smooth,head_dropout=h[2].p,backbone_lr=lr,head_lr=.001,precision='bf16',normalization='per-image layer norm; physical training-only StandardScaler; canonical original geometry descriptors',sampling='uniform group then instance, independent group/within-group RNGs, replacement, fixed steps' if corruption else 'shuffle without replacement',checkpoint_selection='fixed final epoch',git_revision='8974d6869cd7fb2311c159a487bcf09aaf72e73a',script_sha256=sha(Path(__file__)))
    write(out/'config.json',config);last=out/'last.pt'
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=True);m.load_state_dict(state['model']);h.load_state_dict(state['head']);opt.load_state_dict(state['optimizer']);gen.set_state(state['generator']);torch.set_rng_state(state['cpu_rng']);torch.xpu.set_rng_state(state['xpu_rng']);rg.bit_generator.state=json.loads(state['numpy_rng']);rg_group.bit_generator.state=json.loads(state['group_rng']);hist=state['history'];start_ep=state['epoch']+1;del state
    torch.xpu.reset_peak_memory_stats()
    for ep in range(start_ep,epochs+1):
        h.train();m.eval();factor=min(1.,ep/2)*(.1+.9*(1+math.cos(math.pi*(ep-1)/max(1,epochs-1)))/2)
        for gg,l in zip(opt.param_groups,[.001,lr]):gg['lr']=l*factor
        t=time.perf_counter();ls=0.;seen=0
        # Last batch uses the same length as the corresponding no-replacement arm.
        if corruption:
            batches=[np.array([rg.choice(by[j]) for j in rg_group.integers(len(by),size=min(batch,n-step*batch))]) for step in range(steps)]
        else:batches=[x.numpy() for x in torch.randperm(n,generator=gen).split(batch)]
        for ii in batches:
            if corruption:
                xx=np.empty((len(ii),160,14,14),dtype=np.float32);clean=ii<n;xx[clean]=a[0,tr[ii[clean]]]
                if (~clean).any():xx[~clean]=extra[ii[~clean]-n]
                p=None
            else:
                v=rg.integers(0,4,len(ii)) if rotate else np.zeros(len(ii),dtype=int)
                xx=np.array(a[v,tr[ii]],copy=True);p=ph[tr[ii]].to(DEV)
            x=torch.from_numpy(xx).to(DEV);target=y[ii].to(DEV);opt.zero_grad(set_to_none=True)
            with ac('bf16'):loss=nn.functional.cross_entropy(h(combine(tail(m,x),p,hybrid)),target,label_smoothing=smooth)
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_([p for gg in opt.param_groups for p in gg['params']],5.,error_if_nonfinite=True);opt.step();ls+=loss.item()*len(ii);seen+=len(ii)
        hist.append(dict(epoch=ep,train_loss=ls/seen,seconds=time.perf_counter()-t,lr_factor=factor))
        state=dict(model=m.state_dict(),head=h.state_dict(),optimizer=opt.state_dict(),epoch=ep,generator=gen.get_state(),cpu_rng=torch.get_rng_state(),xpu_rng=torch.xpu.get_rng_state(),numpy_rng=json.dumps(rg.bit_generator.state),group_rng=json.dumps(rg_group.bit_generator.state),history=hist)
        tmp=out/'last.tmp';torch.save(state,tmp);os.replace(tmp,last);pd.DataFrame(hist).to_csv(out/'history.csv',index=False)
        print(out.name,ep,epochs,hist[-1],flush=True)
    h.eval();m.eval()
    def predict(data,physical=None):
        pp=[]
        with torch.inference_mode():
            for j in range(0,len(data),32):
                x=torch.tensor(np.array(data[j:j+32],copy=True)).to(DEV);p=physical[j:j+32].to(DEV) if physical is not None else None
                pp.append(h(combine(tail(m,x),p,hybrid)).softmax(1).cpu().numpy())
        return np.concatenate(pp)
    vprob=np.stack([predict(a[v,va],ph[va] if hybrid else None) for v in range(4 if corruption else 8)]);single=vprob[0];c4=vprob[:4].mean(0)
    np.savez(out/'view_predictions.npz',ids=d.id.iloc[va].to_numpy(dtype=str),probabilities=vprob)
    result=dict(config=config,seconds=sum(x['seconds'] for x in hist),peak_xpu_mib=torch.xpu.max_memory_allocated()/2**20,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,single=score(d.label.to_numpy()[va],single),c4=score(d.label.to_numpy()[va],c4))
    for name,p in [('single',single),('c4',c4)]:save(out/f'{name}_predictions.csv',r.iloc[va],p)
    if not corruption:
        d4=vprob.mean(0);result['d4']=score(d.label.to_numpy()[va],d4);save(out/'d4_predictions.csv',r.iloc[va],d4)
    if corruption:
        gv=g[g.fold==fold];gvi=pd.Index(g.grey_id).get_indexer(gv.grey_id);pg=predict(z['grey'][gvi]);ps=predict(z['synthetic_val'])
        gd=gv.rename(columns={'grey_id':'id','proposed_label':'label'})[['id','label','fold','group']]
        save(out/'grey_predictions.csv',gd,pg);save(out/'synthetic_predictions.csv',r.iloc[va],ps)
        result['real_grey_diagnostic']=score(gd.label.to_numpy(),pg);result['synthetic']=score(d.label.to_numpy()[va],ps)
    write(out/'metrics.json',result);print('RESULT',out.name,result['single']['weighted_f1'],result['c4']['weighted_f1'],flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',choices=['010i','010','011','012','013','020','021','022','023'],required=True);p.add_argument('--fold',type=int,default=4);p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=12);a=p.parse_args()
    for arm in a.arms:run(arm,a.fold,a.seed,a.epochs)
if __name__=='__main__':main()
