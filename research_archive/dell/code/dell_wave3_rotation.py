"""Build D4 frozen-prefix cache and evaluate fold-specific Wave 2 checkpoints.
Exact pixel permutations after full bicubic resize. Physical descriptors are a
canonical object-level branch (original untransformed image); not claimed
numerically invariant. Only geometric permutations, no photometric changes.
"""
import json,time,resource,os
from pathlib import Path
import numpy as np,pandas as pd,torch
from dell_wave2_finetune import ROOT,OUT,MAN,SPL,NAME,DEV,init,head,combine,prefix,tail,getdata,arr,sha
from dell_wave3_ensemble import ref,align,save,score,evaluate,write,COLS
W=OUT/'wave3'; W2=OUT/'wave2'; C=W/'d4_prefix'; T=W/'rotation_inference'
def view(x,v):
    if v>=4:x=torch.flip(x,(-1,))
    return torch.rot90(x,v%4,(-2,-1))
def make_cache(d):
    C.mkdir(exist_ok=True)
    path=C/'prefix.npy'; mp=C/'metadata.json'
    if mp.exists():
        md=json.loads(mp.read_text());assert sha(path)==md['sha256'];assert pd.read_csv(C/'ids.csv')[['id','label','fold','group']].equals(d[['id','label','fold','group']])
        return np.load(path,mmap_mode='r')
    start=time.perf_counter();m,c=init();m=m.to(DEV).eval();torch.xpu.reset_peak_memory_stats()
    a=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(8,len(d),160,14,14))
    mean=np.array(c['mean'],np.float32);std=np.array(c['std'],np.float32)
    old=np.load(W2/'efficientnet_prefix_fp32.npz',allow_pickle=False);assert sha(W2/'efficientnet_prefix_fp32.npz')==json.loads((W2/'prefix_metadata.json').read_text())['sha256'];assert np.array_equal(old['ids'],d.id.to_numpy(dtype=str));a[0]=old['prefix'];del old
    with torch.inference_mode():
        for j in range(0,len(d),16):
            x=torch.stack([arr(i,mean,std) for i in d.id.iloc[j:j+16]]).to(DEV)
            if j==0:
                check=prefix(m,x).cpu().numpy();assert np.allclose(check,a[0,:len(x)],rtol=1e-4,atol=2e-5)
            for v in range(1,8):a[v,j:j+len(x)]=prefix(m,view(x,v).contiguous()).cpu().numpy()
            if j%320==0:print('D4 prefix',j,len(d),flush=True)
    a.flush();d[['id','label','fold','group']].to_csv(C/'ids.csv',index=False)
    write(mp,dict(sha256=sha(path),ids_sha256=sha(C/'ids.csv'),shape=list(a.shape),dtype='float32',manifest=MAN,split=SPL,checkpoint=sha(OUT/'direct_weights'/f'{NAME}.safetensors'),views=['identity','r90','r180','r270','flip','flip_r90','flip_r180','flip_r270'],preprocessing='full 224 bicubic RGB .5/.5 then exact D4 pixel permutations; Wave2 identity cache reused and rechecked',seconds=time.perf_counter()-start,bytes=path.stat().st_size,peak_xpu_mib=torch.xpu.max_memory_allocated()/2**20,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    return a
def main():
    torch.set_num_threads(4);W.mkdir(exist_ok=True);d,phys,cols=getdata();a=make_cache(d)
    T.mkdir(exist_ok=True);r=ref();assert d[r.columns].equals(r); out={};provenance={};rows=[]
    for k,hybrid in [('003',False),('004',True)]:
        t=time.perf_counter();prob=np.zeros((8,len(d),10));provenance[k]={}
        for f in range(1,5):
            p=W2/f'DELL-W2-{k}_fold{f}_seed42_ep12';cfg=json.loads((p/'config.json').read_text());assert cfg['fold']==f and cfg['manifest']==MAN and cfg['split']==SPL and cfg['physical_columns']==cols
            tr=pd.read_csv(p/'train_ids.csv').sort_values('id').reset_index(drop=True);assert tr[r.columns].equals(r[r.fold!=f].reset_index(drop=True))
            m,_=init();h=head(hybrid);s=torch.load(p/'last.pt',map_location='cpu',weights_only=True);assert s['epoch']==12;m.load_state_dict(s['model']);h.load_state_dict(s['head']);del s
            m=m.to(DEV).eval();h=h.to(DEV).eval();ix=np.flatnonzero(d.fold.to_numpy()==f)
            sc=np.load(p/'scaler.npz');ph=torch.tensor((phys-sc['mean'])/sc['scale'],dtype=torch.float32)
            torch.xpu.reset_peak_memory_stats()
            with torch.inference_mode():
                for v in range(8):
                    for ii in np.array_split(ix,(len(ix)+31)//32):
                        x=torch.tensor(a[v,ii]).to(DEV);pp=ph[ii].to(DEV)
                        prob[v,ii]=h(combine(tail(m,x),pp,hybrid)).softmax(1).cpu().numpy()
            original=align(pd.read_csv(p/'predictions.csv'),r[r.fold==f].reset_index(drop=True))
            delta=float(np.max(np.abs(original-prob[0,ix])));assert delta<2e-4,delta
            provenance[k][str(f)]=dict(checkpoint=sha(p/'last.pt'),config=sha(p/'config.json'),scaler=sha(p/'scaler.npz'),identity_max_abs=delta,peak_xpu_mib=torch.xpu.max_memory_allocated()/2**20)
            print('TTA',k,'fold',f,'identity',delta,flush=True)
        nm='hybrid' if hybrid else 'image';np.savez(T/f'{nm}_views.npz',ids=d.id.to_numpy(dtype=str),probabilities=prob)
        for n,nv in [('single',1),('c4',4),('d4',8)]:
            q=prob[:nv].mean(0);name=f'{nm}_{n}';out[name]=q;save(T/f'{name}_oof.csv',r,q)
            rows.append(dict(name=name,views=nv,**score(r.label,q),total_8view_tail_seconds=time.perf_counter()-t,mean_view_abs_delta=float(np.mean(abs(prob[:nv]-prob[0]))),view_label_agreement=float(np.mean(prob[:nv].argmax(2)==prob[0].argmax(1)))))
        print(rows[-3:],flush=True)
    pd.DataFrame(rows).to_csv(T/'summary.csv',index=False)
    write(T/'config.json',dict(provenance=provenance,cache_metadata_sha256=sha(C/'metadata.json'),physical='canonical original-view object descriptors retained for exact D4 transformations; numerical invariance not assumed; separate audit',precision='FP32 evaluation, same as Wave2',manifest=MAN,split=SPL,script_sha256=sha(Path(__file__))))
    base=W/'ensemble_reference_v1'; hp=align(pd.read_csv(base/'hp_oof.csv'),r);physical=align(pd.read_csv(base/'physical_oof.csv'),r)
    out.update(hp=hp,physical=physical)
    arms={k:[k] for k in out};arms['reference']=['hp','hybrid_single','physical']
    for k in ('image_c4','image_d4','hybrid_c4','hybrid_d4'):
        arms['ensemble_'+k]=['hp',k,'physical']
    evaluate(T,r,out,arms,500,[('hybrid_single','hybrid_c4'),('hybrid_single','hybrid_d4'),('image_single','image_c4'),('image_single','image_d4'),('reference','ensemble_hybrid_c4'),('reference','ensemble_hybrid_d4'),('reference','ensemble_image_c4'),('reference','ensemble_image_d4')])
    # evaluate writes its own summary; retain detailed view timing separately.
    pd.DataFrame(rows).to_csv(T/'view_metrics.csv',index=False)
if __name__=='__main__':main()
