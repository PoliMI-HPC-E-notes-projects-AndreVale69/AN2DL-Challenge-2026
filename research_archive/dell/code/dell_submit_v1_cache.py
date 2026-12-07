"""Shared frozen identity prefix for the explicitly authorized independent Dell candidate.
No evaluation, no test reads, no new model parameters or changes to training schedule.
"""
import json,time,os
from pathlib import Path
import numpy as np,pandas as pd,torch
from dell_wave4_contract import ROOT,MAN,SPL,require,sha,write_json
from dell_wave2_finetune import prefix,tail,statehash
from dell_modern_cnn_direct import arr
WEIGHT='b8a4b5462df66612e3c0e63781f73f7890ccdac8bcd950b4fc0ba0c0f29bda1f'
def prefix_digest(m):
    return statehash([(f'{name}.{k}',v) for name,module in [('stem',m.conv_stem),('bn1',m.bn1),('blocks',m.blocks[:-1])] for k,v in module.state_dict().items()])
def get_shared(m,c,d,a):
    path=Path(a.manifest).resolve().parent/'training_prefix'
    path.mkdir(exist_ok=True)
    file=path/'prefix.npy';meta=path/'metadata.json';ids=path/'ids.csv'
    fingerprint=prefix_digest(m)
    provenance=dict(manifest_sha256=a.manifest_sha256,approval_sha256=a.approval_sha256,pretrained_sha256=WEIGHT,split_sha256=SPL,original_manifest_sha256=MAN,prefix_state_sha256=fingerprint,shape=[len(d),160,14,14],dtype='float32',preprocessing='224 full RGB bicubic, mean/std 0.5/0.5, identity',batch=16,device=a.device)
    require(len(d)==2985 and a.scope=='final','independent candidate requires all 2985 approved clean examples')
    require(c['mean']==[.5,.5,.5] or tuple(c['mean'])==(.5,.5,.5),'mean')
    require(tuple(c['std'])==(.5,.5,.5),'std')
    def get(ii):
        x=torch.stack([arr(i,np.array(c['mean'],np.float32),np.array(c['std'],np.float32)) for i in d.id.iloc[ii:ii+16]]).to(a.device)
        with torch.inference_mode():return prefix(m,x).cpu().numpy()
    if meta.exists():
        r=json.loads(meta.read_text())
        require(all(r.get(k)==v for k,v in provenance.items()),'cache provenance mismatch')
        require(sha(file)==r['sha256'] and sha(ids)==r['ids_sha256'] and pd.read_csv(ids).equals(d),'cache bytes / IDs mismatch')
        z=np.load(file,mmap_mode='r');require(list(z.shape)==provenance['shape'] and z.dtype==np.float32,'cache shape')
        actual=get(0);delta=float(np.max(abs(actual-z[:len(actual)])))
        require(np.array_equal(actual,z[:len(actual)]) or np.allclose(actual,z[:len(actual)],atol=1e-6,rtol=1e-5),'seed prefix replay mismatch')
        print('REUSED verified training prefix',r['sha256'],'seed',a.seed,'replay_max_delta',delta,flush=True)
        return z,r,delta
    require(not file.exists() and not ids.exists(),'incomplete prior cache; refuse overwrite')
    t=time.perf_counter();tmp=path/'prefix.tmp.npy'
    require(not tmp.exists(),'incomplete prefix cache exists')
    z=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=tuple(provenance['shape']))
    for j in range(0,len(d),16):
        q=get(j);require(np.isfinite(q).all(),'nonfinite cache');z[j:j+len(q)]=q
        if j%320==0:print('TRAIN PREFIX',j+len(q),len(d),flush=True)
    z.flush()
    # Recompute the first actual batch independently and compare to the written cache.
    actual=get(0);delta=float(np.max(abs(actual-z[:len(actual)])));require(np.allclose(actual,z[:len(actual)],atol=1e-6,rtol=1e-5),'prefix replay')
    # Cross-check earlier development prefix on exact matching image identifiers; no held-out scoring.
    old=ROOT/'outputs/runs/dell/wave2/efficientnet_prefix_fp32.npz';om=json.loads((old.parent/'prefix_metadata.json').read_text());require(sha(old)==om['sha256'] and om['checkpoint_sha256']==WEIGHT,'old prefix hash')
    with np.load(old,allow_pickle=False) as f:
        oldids=f['ids'];oldp=f['prefix'];lookup={v:i for i,v in enumerate(d.id)};ix=np.linspace(0,len(oldids)-1,16,dtype=int)
        ref=oldp[ix];now=np.asarray(z[[lookup[oldids[i]] for i in ix]])
        olddelta=float(np.max(abs(ref-now)));require(np.allclose(ref,now,atol=2e-5,rtol=1e-4),'Wave2 prefix mismatch')
    del z;tmp.replace(file);d.to_csv(ids,index=False)
    provenance.update(sha256=sha(file),ids_sha256=sha(ids),seconds=time.perf_counter()-t,replay_max_delta=delta,wave2_comparison_max_delta=olddelta,bytes=file.stat().st_size)
    write_json(meta,provenance)
    print('BUILT verified training prefix',provenance,flush=True)
    return np.load(file,mmap_mode='r'),provenance,delta
