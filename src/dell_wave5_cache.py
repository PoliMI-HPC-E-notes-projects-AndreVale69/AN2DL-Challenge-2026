"""Wave 5 development-only frozen-prefix cache. Identity, D4 and synthetic views
are separate, hash-addressed arrays with explicit row IDs. Never read fold 0 or test.
"""
import hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from PIL import Image
from dell_wave4_contract import ROOT,MAN,SPL,COLS,require,sha,clean,write_json
from dell_wave2_finetune import init,prefix,tail,statehash
from dell_wave3_rotation import view
from dell_modern_cnn_direct import arr
O=ROOT/'outputs/runs/dell/wave5';W=O.parent/'wave3/d4_prefix'
WEIGHT='b8a4b5462df66612e3c0e63781f73f7890ccdac8bcd950b4fc0ba0c0f29bda1f'
def data():
    d=clean().query('fold != 0').reset_index(drop=True)
    p=pd.read_csv(O/'pairs_v1.csv');r=json.loads((O/'pair_manifest_report.json').read_text())
    require(sha(O/'pairs_v1.csv')==r['pairs_sha256'] and len(p)==735,'pair hash/count')
    require(p.status.eq('eligible').all() and p.fold.isin([1,2,3,4]).all() and (p.clean_fold==p.grey_fold).all(),'pair scope')
    require(p.grey_id.is_unique and set(p.clean_id)<=set(d.id),'source membership')
    x=d.set_index('id').loc[p.clean_id]
    require(np.array_equal(x.fold,p.fold) and np.array_equal(x.group,p.group) and np.array_equal(x.label,p.source_label),'pair alignment')
    return d,p
def prefix_hash(m):
    return statehash([(f'{n}.{k}',v) for n,mod in [('stem',m.conv_stem),('bn1',m.bn1),('blocks',m.blocks[:-1])] for k,v in mod.state_dict().items()])
def clean_cache(d):
    md=json.loads((W/'metadata.json').read_text());require(md['manifest']==MAN and md['split']==SPL and md['checkpoint']==WEIGHT,'clean provenance')
    require(sha(W/'prefix.npy')==md['sha256'] and sha(W/'ids.csv')==md['ids_sha256'],'clean cache SHA')
    require(pd.read_csv(W/'ids.csv')[COLS].equals(d[COLS]),'clean cache order')
    z=np.load(W/'prefix.npy',mmap_mode='r');require(z.shape==(8,len(d),160,14,14) and z.dtype==np.float32,'clean shape')
    return z,md
def image(id,c,kind):
    if kind!='synthetic':return arr(id,np.array(c['mean'],np.float32),np.array(c['std'],np.float32))
    # Fixed, predeclared artificial diagnostic stress; no estimation from evaluation images.
    # RGB uint8 gain 2, offset 3, iid Gaussian noise sigma 8, clipping before resize.
    with Image.open(ROOT/'data/train'/f'{id}.png') as im:a=np.asarray(im.convert('RGB'),np.float32)
    seed=int.from_bytes(hashlib.sha256(('wave5-synthetic-v1|'+id).encode()).digest()[:8],'little')
    noise=np.random.default_rng(seed).normal(0,8,a.shape)
    im=Image.fromarray(np.clip(np.rint(2*a+3+noise),0,255).astype(np.uint8))
    x=np.asarray(im.resize((224,224),Image.Resampling.BICUBIC),np.float32)/255
    return torch.from_numpy(((x-np.array(c['mean'],np.float32))/np.array(c['std'],np.float32)).transpose(2,0,1).copy())
def build(kind,ids,m,c,device='xpu'):
    directory=O/f'cache_{kind}';directory.mkdir(exist_ok=True)
    f=directory/'prefix.npy';meta=directory/'metadata.json';idf=directory/'ids.csv'
    expected=dict(kind=kind,manifest=MAN,split=SPL,checkpoint=WEIGHT,source_pair_sha256=sha(O/'pairs_v1.csv'),prefix_state_sha256=prefix_hash(m),shape=[8,len(ids),160,14,14],dtype='float32',views='identity,r90,r180,r270,flip,flip_r90,flip_r180,flip_r270',preprocessing='224 full bicubic RGB .5/.5; synthetic fixed gain2 offset3 sigma8' if kind=='synthetic' else '224 full bicubic RGB .5/.5',device=device)
    if meta.exists():
        md=json.loads(meta.read_text());require(all(md.get(k)==v for k,v in expected.items()),'cache config')
        require(sha(f)==md['sha256'] and sha(idf)==md['ids_sha256'] and pd.read_csv(idf).id.tolist()==list(ids),'cache IDs/hash')
        return np.load(f,mmap_mode='r'),md
    require(not f.exists() and not idf.exists(),'incomplete cache; preserve')
    tmp=directory/'prefix.tmp.npy';require(not tmp.exists(),'incomplete temporary cache')
    t=time.perf_counter();z=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=tuple(expected['shape']))
    load_s=0.;compute_s=0.;m.eval()
    with torch.inference_mode():
        for j in range(0,len(ids),16):
            t0=time.perf_counter();x=torch.stack([image(id,c,kind) for id in ids[j:j+16]]).to(device)
            if device=='xpu':torch.xpu.synchronize()
            load_s+=time.perf_counter()-t0;t0=time.perf_counter()
            for v in range(8):
                p=prefix(m,view(x,v).contiguous()).cpu().numpy();require(np.isfinite(p).all(),'prefix nonfinite');z[v,j:j+len(p)]=p
            compute_s+=time.perf_counter()-t0
            if j%256==0:print('CACHE',kind,j,len(ids),flush=True)
        x=torch.stack([image(id,c,kind) for id in ids[:16]]).to(device)
        p=prefix(m,x).cpu().numpy();delta=float(np.max(abs(p-z[0,:len(p)])));require(np.allclose(p,z[0,:len(p)],atol=1e-6,rtol=1e-5),'cache replay')
    z.flush();del z;tmp.replace(f);pd.DataFrame({'id':ids}).to_csv(idf,index=False)
    md=dict(**expected,sha256=sha(f),ids_sha256=sha(idf),seconds=time.perf_counter()-t,load_seconds=load_s,compute_seconds=compute_s,replay_max_delta=delta,bytes=f.stat().st_size)
    write_json(meta,md);return np.load(f,mmap_mode='r'),md
def main():
    torch.set_num_threads(4);d,p=data();z,md=clean_cache(d)
    m,c=init();m=m.to('xpu').eval()
    with torch.inference_mode():
        x=torch.stack([image(id,c,'clean') for id in d.id.iloc[:16]]).to('xpu');ref=prefix(m,x).cpu().numpy()
        delta=float(np.max(abs(ref-z[0,:16])));require(np.allclose(ref,z[0,:16],atol=2e-5,rtol=1e-4),'existing cache replay')
    print('CLEAN CACHE VERIFIED',delta,flush=True)
    _,g=build('grey',p.grey_id.tolist(),m,c);_,s=build('synthetic',d.id.tolist(),m,c)
    write_json(O/'cache_report.json',dict(clean=md,clean_replay_max_delta=delta,prefix_state_sha256=prefix_hash(m),grey=g,synthetic=s))
if __name__=='__main__':main()
