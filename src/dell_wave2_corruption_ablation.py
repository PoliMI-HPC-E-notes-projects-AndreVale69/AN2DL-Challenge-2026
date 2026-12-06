"""Fold-4 matched frozen EfficientNet corruption screen; group-disjoint; no fold 0."""
import json,time,math,platform
from pathlib import Path
import numpy as np,pandas as pd,torch
from PIL import Image
from torch import nn
from dell_modern_cnn_direct import ROOT,OUT,MAN,SPL,sha,load_model,arr
from dell_wave2_finetune import getdata,head,combine,score
W=OUT/'wave2'; DEST=W/'corruption_fold4_seed42'; NAME='tf_efficientnetv2_s.in1k'; SEED=42; FOLD=4
def main():
    DEST.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    rng=np.random.default_rng(SEED); d,_,_=getdata(); tr=d[d.fold!=FOLD].copy(); va=d[d.fold==FOLD].copy()
    grey=pd.read_csv(W/'grey_pair_audit_v2/grey_corrections_v2.csv'); grey=grey[grey.accepted].copy()
    assert not (grey.fold==0).any()
    gt=grey[grey.fold!=FOLD].copy(); gv=grey[grey.fold==FOLD].copy()
    assert len(gt)==543 and len(gv)==178
    clean=d.set_index('id')
    for r in grey.itertuples():
        assert clean.loc[r.clean_id,'fold']==r.fold and clean.loc[r.clean_id,'group']==r.group and clean.loc[r.clean_id,'label']==r.proposed_label
    assert not set(tr.group)&set(va.group)
    cache=OUT/'DELL-002_direct_efficientnetv2_s_frozen_seed42'
    assert sha(cache/'embeddings.npz')==json.loads((cache/'extraction.json').read_text())['embedding_sha256']
    with np.load(cache/'embeddings.npz',allow_pickle=False) as z:
        ix=pd.Index(z['ids']).get_indexer(d.id); assert (ix>=0).all()
        E=z['embeddings'][ix].copy()
        for k,c in [('labels','label'),('folds','fold'),('groups','group')]:assert np.array_equal(z[k][ix],d[c].to_numpy())
    m,c=load_model(NAME); m=m.cpu().eval()
    mean=np.asarray(c['mean'],np.float32); std=np.asarray(c['std'],np.float32)
    def syn(r):
        # Same source ID and empirical fitted gain/offset/noise from training pairs only.
        with Image.open(ROOT/'data/train'/f'{r.clean_id}.png') as im:
            x=np.asarray(im.convert('RGB'),dtype=np.float32)
        gain=np.array([r.gain_r,r.gain_g,r.gain_b],np.float32)
        offset=np.array([r.offset_r,r.offset_g,r.offset_b],np.float32)
        noise=np.array([r.noise_r,r.noise_g,r.noise_b],np.float32)
        y=np.clip(x*gain+offset+rng.normal(0,noise,size=x.shape),0,255).round().astype(np.uint8)
        a=np.asarray(Image.fromarray(y).resize((224,224),Image.Resampling.BICUBIC),dtype=np.float32)/255.
        return torch.from_numpy(((a-mean)/std).transpose(2,0,1).copy())
    def enc(items,fn,label):
        start=time.perf_counter(); rows=[]
        with torch.inference_mode():
            for i in range(0,len(items),8):
                x=torch.stack([fn(r) for r in items[i:i+8]])
                rows.append(m(x).numpy())
                if i%128==0:print(label,i,len(items),flush=True)
        print(label,'seconds',time.perf_counter()-start,flush=True)
        return np.concatenate(rows)
    gr=enc(list(grey.itertuples()),lambda r:arr(r.grey_id,mean,std),'verified_grey')
    sy=enc(list(gt.itertuples()),syn,'matched_synthetic')
    np.savez(DEST/'extra_embeddings.npz',grey_ids=grey.grey_id.to_numpy(dtype=str),grey=gr,synthetic_source_ids=gt.clean_id.to_numpy(dtype=str),synthetic=sy)
    # Group-balanced sampling: sample groups uniformly, then instances uniformly within group.
    # All arms share group probabilities, number of steps and classifier hyperparameters.
    ti=np.flatnonzero(d.fold.to_numpy()!=FOLD); vi=np.flatnonzero(d.fold.to_numpy()==FOLD)
    gi=pd.Index(grey.grey_id).get_indexer(gt.grey_id); gvi=pd.Index(grey.grey_id).get_indexer(gv.grey_id)
    base=E[ti]; y=tr.label.to_numpy(); g=tr.group.to_numpy(); extra_y=gt.proposed_label.to_numpy(); extra_g=gt.group.to_numpy()
    batches=math.ceil(len(tr)/16); epochs=12; rows=[]
    config=dict(seed=SEED,fold=FOLD,epochs=epochs,steps_per_epoch=batches,batch=16,optimizer='AdamW lr .001 wd .01 cosine with 2-epoch warmup',sampler='uniform group then uniform instance, replacement, fixed update budget',synthetic='native RGB fitted per-channel gains offsets and Gaussian noise; train pairs only',manifest_sha256=MAN,split_sha256=SPL,grey_manifest_sha256=sha(W/'grey_pair_audit_v2/grey_corrections_v2.csv'),clean_cache_sha256=sha(cache/'embeddings.npz'),extra_cache_sha256=sha(DEST/'extra_embeddings.npz'),git_commit='8974d6869cd7fb2311c159a487bcf09aaf72e73a',script_sha256=sha(Path(__file__)),python=platform.python_version(),torch=torch.__version__,class_order=list(range(10)),clean_train=len(tr),clean_val=len(va),extra_train=len(gt),grey_val=len(gv))
    (DEST/'config.json').write_text(json.dumps(config,indent=2))
    for name,x,yy,gg in [('clean',base,y,g),('verified_grey',np.concatenate([base,gr[gi]]),np.r_[y,extra_y],np.r_[g,extra_g]),('synthetic',np.concatenate([base,sy]),np.r_[y,extra_y],np.r_[g,extra_g])]:
        t=time.perf_counter(); torch.manual_seed(SEED); h=head(False); opt=torch.optim.AdamW(h.parameters(),lr=.001,weight_decay=.01)
        x=torch.tensor(x); yy=torch.tensor(yy); groups=np.unique(gg); by=[np.flatnonzero(gg==g0) for g0 in groups]; rg=np.random.default_rng(SEED); hist=[]
        pth=DEST/name;pth.mkdir()
        for ep in range(1,epochs+1):
            h.train(); f=min(1.,ep/2)*(.1+.9*(1+math.cos(math.pi*(ep-1)/(epochs-1)))/2)
            for p in opt.param_groups:p['lr']=.001*f
            ls=0
            for _ in range(batches):
                ix=np.array([rg.choice(by[j]) for j in rg.integers(0,len(groups),16)])
                opt.zero_grad(); loss=nn.functional.cross_entropy(h(combine(x[ix],None,False)),yy[ix]); loss.backward(); opt.step();ls+=loss.item()
            hist.append(dict(epoch=ep,loss=ls/batches));print(name,ep,hist[-1]['loss'],flush=True)
        h.eval()
        with torch.inference_mode():
            pc=h(combine(torch.tensor(E[vi]),None,False)).softmax(1).numpy()
            pg=h(combine(torch.tensor(gr[gvi]),None,False)).softmax(1).numpy()
        for target,df,p,labels,idcol in [('clean',va,pc,va.label,'id'),('grey',gv,pg,gv.proposed_label,'grey_id')]:
            q=pd.DataFrame(dict(id=df[idcol].to_numpy(),label=labels.to_numpy(),group=df.group.to_numpy(),fold=FOLD,pred=p.argmax(1)))
            for k in range(10):q[f'p{k}']=p[:,k]
            q.to_csv(pth/f'{target}_predictions.csv',index=False)
        r=dict(arm=name,train_count=len(x),unique_groups=len(groups),seconds=time.perf_counter()-t,clean=score(va.label.to_numpy(),pc),grey=score(gv.proposed_label.to_numpy(),pg))
        (pth/'metrics.json').write_text(json.dumps(r,indent=2));pd.DataFrame(hist).to_csv(pth/'history.csv',index=False)
        torch.save(dict(head=h.state_dict(),optimizer=opt.state_dict(),epoch=epochs),pth/'last.pt')
        rows.append(dict(arm=name,train_count=len(x),groups=len(groups),clean_weighted_f1=r['clean']['weighted_f1'],clean_macro_f1=r['clean']['macro_f1'],grey_weighted_f1=r['grey']['weighted_f1'],grey_macro_f1=r['grey']['macro_f1'],seconds=r['seconds']))
        pd.DataFrame(rows).to_csv(DEST/'summary.csv',index=False);print('RESULT',rows[-1],flush=True)
if __name__=='__main__':main()
