"""Additional matched-budget fold4 corruption controls + held-out synthetic robustness."""
import json,time,math
from pathlib import Path
import numpy as np,pandas as pd,torch
from PIL import Image
from torch import nn
from dell_modern_cnn_direct import ROOT,OUT,MAN,SPL,sha,load_model
from dell_wave2_finetune import getdata,head,combine,score
W=OUT/'wave2'; BASE=W/'corruption_fold4_seed42'; DEST=W/'corruption_fold4_followup_seed42'
def main():
    DEST.mkdir(exist_ok=False); torch.set_num_threads(4); rng=np.random.default_rng(43)
    d,_,_=getdata(); tr=d[d.fold!=4].copy();va=d[d.fold==4].copy();g=pd.read_csv(W/'grey_pair_audit_v2/grey_corrections_v2.csv');g=g[g.accepted];gt=g[g.fold!=4];gv=g[g.fold==4]
    assert len(gt)==543 and len(gv)==178 and not set(tr.group)&set(va.group)
    cp=OUT/'DELL-002_direct_efficientnetv2_s_frozen_seed42'; config=json.loads((BASE/'config.json').read_text())
    assert sha(cp/'embeddings.npz')==config['clean_cache_sha256'] and sha(BASE/'extra_embeddings.npz')==config['extra_cache_sha256']
    with np.load(cp/'embeddings.npz',allow_pickle=False) as z:
        ix=pd.Index(z['ids']).get_indexer(d.id); assert (ix>=0).all()
        E=z['embeddings'][ix].copy()
    with np.load(BASE/'extra_embeddings.npz',allow_pickle=False) as z:
        assert np.array_equal(z['grey_ids'],g.grey_id.to_numpy()) and np.array_equal(z['synthetic_source_ids'],gt.clean_id.to_numpy())
        gr=z['grey'];sy=z['synthetic']
    ti=np.flatnonzero(d.fold.to_numpy()!=4);vi=np.flatnonzero(d.fold.to_numpy()==4);gi=pd.Index(g.grey_id).get_indexer(gt.grey_id);gvi=pd.Index(g.grey_id).get_indexer(gv.grey_id)
    # Robustness evaluation of all 603 clean validation images using *only* training-pair photometry.
    m,c=load_model('tf_efficientnetv2_s.in1k');m.eval();mean=np.array(c['mean'],np.float32);std=np.array(c['std'],np.float32)
    pars=gt.iloc[rng.integers(0,len(gt),len(va))].reset_index(drop=True); meta=[]
    def image(id,r):
        with Image.open(ROOT/'data/train'/f'{id}.png') as im:x=np.asarray(im.convert('RGB'),dtype=np.float32)
        a=np.array([r.gain_r,r.gain_g,r.gain_b]);b=np.array([r.offset_r,r.offset_g,r.offset_b]);n=np.array([r.noise_r,r.noise_g,r.noise_b])
        y=np.clip(x*a+b+rng.normal(0,n,size=x.shape),0,255).round().astype(np.uint8)
        y=np.asarray(Image.fromarray(y).resize((224,224),Image.Resampling.BICUBIC),np.float32)/255.
        meta.append(dict(id=id,training_photometry_grey_id=r.grey_id))
        return torch.from_numpy(((y-mean)/std).transpose(2,0,1).copy())
    t=time.perf_counter();rows=[]
    with torch.inference_mode():
        for i in range(0,len(va),8):
            x=torch.stack([image(id,r) for id,r in zip(va.id.iloc[i:i+8],pars.iloc[i:i+8].itertuples())]);rows.append(m(x).numpy())
            if i%128==0:print('synthetic evaluation',i,len(va),flush=True)
    V=np.concatenate(rows);np.savez(DEST/'synthetic_val_embeddings.npz',ids=va.id.to_numpy(dtype=str),embeddings=V);pd.DataFrame(meta).to_csv(DEST/'synthetic_val_provenance.csv',index=False)
    print('synthetic extraction seconds',time.perf_counter()-t,flush=True)
    base=E[ti];y=tr.label.to_numpy();gg=tr.group.to_numpy();ey=gt.proposed_label.to_numpy();eg=gt.group.to_numpy()
    clean_ids=tr.id.to_numpy(dtype=str); grey_ids=gt.grey_id.to_numpy(dtype=str); synthetic_ids=np.array(['synthetic:'+i for i in grey_ids])
    # Fixed 12x112 updates, batch16, same model, no validation selection.
    # Compare uniform sampling clean/grey and group-balanced combined/half.
    half=np.random.default_rng(42).choice(len(gt),len(gt)//2,replace=False);half.sort()
    arms=[('clean',[],True,True),('verified_grey',[('grey',np.arange(len(gt)))],True,True),('synthetic',[('synthetic',np.arange(len(gt)))],True,True),('uniform_clean',[],False,False),('uniform_verified_grey',[('grey',np.arange(len(gt)))],False,False),('group_combined',[('grey',np.arange(len(gt))),('synthetic',np.arange(len(gt)))],True,False),('group_verified_half',[('grey',half)],True,False)]
    result=[]
    for name,extras,balanced,reuse in arms:
        pth=DEST/name;pth.mkdir(); xx=[base];yy=[y];groups=[gg];ids=[clean_ids];kinds=[np.repeat('clean',len(y))]
        for k,j in extras:
            xx.append((gr[gi] if k=='grey' else sy)[j]);yy.append(ey[j]);groups.append(eg[j]);ids.append((grey_ids if k=='grey' else synthetic_ids)[j]);kinds.append(np.repeat(k,len(j)))
        xx=np.concatenate(xx);yy=np.concatenate(yy);groups=np.concatenate(groups);ids=np.concatenate(ids);kinds=np.concatenate(kinds)
        unique,inv,counts=np.unique(groups,return_inverse=True,return_counts=True);by=[np.flatnonzero(inv==j) for j in range(len(unique))]
        w=1/(len(unique)*counts[inv]) if balanced else np.repeat(1/len(ids),len(ids))
        pd.DataFrame(dict(id=ids,label=yy,group=groups,kind=kinds,sampling_probability=w)).to_csv(pth/'train_examples.csv',index=False)
        torch.manual_seed(42);h=head(False);opt=torch.optim.AdamW(h.parameters(),lr=.001,weight_decay=.01);hist=[];t=time.perf_counter()
        if reuse:h.load_state_dict(torch.load(BASE/name/'last.pt',map_location='cpu',weights_only=True)['head'])
        else:
            x=torch.tensor(xx);yy0=torch.tensor(yy);rg=np.random.default_rng(42);batches=math.ceil(len(tr)/16)
            for ep in range(1,13):
                h.train();f=min(1.,ep/2)*(.1+.9*(1+math.cos(math.pi*(ep-1)/11))/2);ls=0
                for p in opt.param_groups:p['lr']=.001*f
                for _ in range(batches):
                    ii=np.array([rg.choice(by[j]) for j in rg.integers(0,len(by),16)]) if balanced else rg.integers(0,len(ids),16)
                    opt.zero_grad();loss=nn.functional.cross_entropy(h(combine(x[ii],None,False)),yy0[ii]);loss.backward();opt.step();ls+=loss.item()
                hist.append(dict(epoch=ep,loss=ls/batches))
            torch.save(dict(head=h.state_dict(),optimizer=opt.state_dict(),epoch=12),pth/'last.pt');pd.DataFrame(hist).to_csv(pth/'history.csv',index=False)
        h.eval()
        with torch.inference_mode():pc=h(combine(torch.tensor(E[vi]),None,False)).softmax(1).numpy();pg=h(combine(torch.tensor(gr[gvi]),None,False)).softmax(1).numpy();ps=h(combine(torch.tensor(V),None,False)).softmax(1).numpy()
        r=dict(arm=name,balanced=balanced,reused_head=reuse,train_count=len(ids),seconds=time.perf_counter()-t)
        for target,df,p,labels,idcol in [('clean',va,pc,va.label,'id'),('grey',gv,pg,gv.proposed_label,'grey_id'),('synthetic',va,ps,va.label,'id')]:
            q=pd.DataFrame(dict(id=df[idcol].to_numpy(),label=labels.to_numpy(),group=df.group.to_numpy(),fold=4,pred=p.argmax(1)))
            for k in range(10):q[f'p{k}']=p[:,k]
            q.to_csv(pth/f'{target}_predictions.csv',index=False);sc=score(labels.to_numpy(),p)
            r[target+'_weighted_f1']=sc['weighted_f1'];r[target+'_macro_f1']=sc['macro_f1']
            (pth/f'{target}_metrics.json').write_text(json.dumps(sc,indent=2))
        result.append(r);pd.DataFrame(result).to_csv(DEST/'summary.csv',index=False);print('RESULT',r,flush=True)
    (DEST/'config.json').write_text(json.dumps(dict(base=config,synthetic_validation_seed=43,photometric_source='training-fold verified pairs only',synthetic_val_sha256=sha(DEST/'synthetic_val_embeddings.npz'),fixed_update_budget='12*ceil(1779/16)',script_sha256=sha(Path(__file__))),indent=2))
if __name__=='__main__':main()
