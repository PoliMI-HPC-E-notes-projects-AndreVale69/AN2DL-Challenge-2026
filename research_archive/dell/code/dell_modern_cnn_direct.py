"""Frozen modern CNN screening on folds 1–4, never fold 0.
Use explicit local safetensors downloaded at a pinned HF revision; no external images.
Each model's documented RGB normalization is retained, with uncropped 224px resize.
Run with isolated PYTHONPATH=outputs/runs/dell/direct_deps, uv run --locked --no-sync.
"""
import argparse, hashlib, json, time, platform, resource, contextlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch, timm, torchvision
from torch import nn
from safetensors.torch import load_file
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/runs/dell'
WEIGHTS=OUT/'direct_weights'
MODELS={'convnext_tiny.fb_in1k':'DELL-001_direct_convnext_tiny_frozen_seed42','tf_efficientnetv2_s.in1k':'DELL-002_direct_efficientnetv2_s_frozen_seed42'}
MAN='99caedaf0b40c0588842b82c819d60d6e68b7edadf8b255e5c3b00b7721655b9'
SPL='bad273c3a8f3e6e651359f2450c9636250bc3a6f0c0ec7e555d650e46e63c9db'
def sha(p): return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def sync(device):
    if device=='xpu': torch.xpu.synchronize()
def ctx(device,dtype):
    return torch.autocast(device_type=device,dtype=dtype) if dtype else contextlib.nullcontext()
def arr(id,mean,std):
    with Image.open(ROOT/'data/train'/f'{id}.png') as im:
        a=np.asarray(im.convert('RGB').resize((224,224),Image.Resampling.BICUBIC),dtype=np.float32)/255.
    return torch.from_numpy(((a-mean)/std).transpose(2,0,1).copy())
def load_model(name):
    cfg=json.loads((WEIGHTS/f'{name}.config.json').read_text())
    model=timm.create_model(name,pretrained=False)
    model.load_state_dict(load_file(WEIGHTS/f'{name}.safetensors'),strict=True)
    model.reset_classifier(0)
    return model.eval(),cfg['pretrained_cfg']
def benchmark(model,x,device):
    results=[]
    model=model.to(device)
    with torch.inference_mode():
        for bs in (4,8,16):
            if bs>len(x): continue
            batch=x[:bs].to(device)
            for label,dtype in ([('fp32',None),('bf16',torch.bfloat16),('fp16',torch.float16)] if device=='xpu' else [('fp32',None)]):
                try:
                    if device=='xpu': torch.xpu.reset_peak_memory_stats()
                    with ctx(device,dtype): out=model(batch)
                    sync(device)
                    t=time.perf_counter()
                    for _ in range(2):
                        with ctx(device,dtype): out=model(batch)
                    sync(device)
                    sec=(time.perf_counter()-t)/2
                    assert torch.isfinite(out).all()
                    row=dict(device=device,precision=label,batch=bs,images_per_second=bs/sec,seconds_per_batch=sec,peak_allocated_mib=torch.xpu.max_memory_allocated()/2**20 if device=='xpu' else None)
                    results.append(row); print('benchmark',row,flush=True)
                except (RuntimeError,AssertionError) as exc:
                    results.append(dict(device=device,precision=label,batch=bs,error=str(exc)))
    return results
def metrics(y,p):
    q=p.argmax(1)
    return dict(weighted_f1=f1_score(y,q,average='weighted',zero_division=0),macro_f1=f1_score(y,q,labels=np.arange(10),average='macro',zero_division=0),accuracy=accuracy_score(y,q),classification_report=classification_report(y,q,labels=np.arange(10),output_dict=True,zero_division=0),confusion_matrix=confusion_matrix(y,q,labels=np.arange(10)).tolist())
def run(name,bs):
    torch.set_num_threads(4); torch.manual_seed(42); np.random.seed(42)
    mpath=ROOT/'outputs/manifests/data_manifest_v1.csv'; spath=ROOT/'outputs/splits/split_v1.csv'
    assert sha(mpath)==MAN and sha(spath)==SPL
    m=pd.read_csv(mpath); assert m.groupby('group').fold.nunique().max()==1
    dev=m[(m.fold!=0)&(~m.grey)&(~m.blank)&(m.overlay_decision=='clean')].sort_values('id')
    assert len(dev)==2382
    ids=dev.id.to_numpy(dtype=str); y=dev.label.to_numpy(); folds=dev.fold.to_numpy()
    out=OUT/MODELS[name]; out.mkdir(exist_ok=True)
    model,cfg=load_model(name)
    n=sum(p.numel() for p in model.parameters())
    mean=np.asarray(cfg['mean'],dtype=np.float32); std=np.asarray(cfg['std'],dtype=np.float32)
    device='xpu' if torch.xpu.is_available() else 'cpu'
    revision=(WEIGHTS/f'{name}.revision').read_text().strip()
    metadata=dict(model=name,checkpoint_url=f'https://huggingface.co/timm/{name}/resolve/{revision}/model.safetensors',checkpoint_sha256=sha(WEIGHTS/f'{name}.safetensors'),revision=revision,license_code='Apache-2.0 (timm)',license_weights='Apache-2.0 (timm registry)',pretraining='ImageNet-1k supervised',normalization=cfg,actual_resolution=224,geometry='full bicubic resize, no crop',views=1,device=device,precision='float32',batch=bs,seed=42,encoder_parameters=n,manifest_sha256=MAN,split_sha256=SPL,git_commit='8974d6869cd7fb2311c159a487bcf09aaf72e73a',script_sha256=sha(Path(__file__)),python=platform.python_version(),torch=torch.__version__,torchvision=torchvision.__version__,timm=timm.__version__,class_order=list(range(10)),feature_dim=model.num_features)
    (out/'config.json').write_text(json.dumps(metadata,indent=2))
    if not (out/'benchmark.json').exists():
        x=torch.stack([arr(i,mean,std) for i in ids[:16]])
        bench=benchmark(model,x,device)
        if device=='xpu': bench+=benchmark(model,x[:4],'cpu')[:1]
        (out/'benchmark.json').write_text(json.dumps(bench,indent=2))
    model=model.to(device).eval()
    # Actual forward/backward and optimizer update on a two-image batch; check checkpoint restore.
    if not (out/'training_smoke.json').exists():
        head=nn.Linear(model.num_features,10).to(device)
        opt=torch.optim.AdamW(head.parameters(),lr=.001)
        x=torch.stack([arr(i,mean,std) for i in ids[:2]]).to(device)
        target=torch.as_tensor(y[:2],device=device)
        before=head.weight.detach().clone()
        with torch.no_grad(): emb=model(x)
        loss=nn.functional.cross_entropy(head(emb),target); loss.backward(); opt.step(); sync(device)
        assert torch.isfinite(loss) and not torch.equal(before,head.weight)
        smoke=out/'smoke_checkpoint.pt'
        torch.save(dict(model=head.state_dict(),optimizer=opt.state_dict()),smoke)
        state=torch.load(smoke,map_location=device,weights_only=True)
        head2=nn.Linear(model.num_features,10).to(device);head2.load_state_dict(state['model'])
        opt2=torch.optim.AdamW(head2.parameters(),lr=.001);opt2.load_state_dict(state['optimizer'])
        assert torch.equal(head.weight,head2.weight)
        (out/'training_smoke.json').write_text(json.dumps(dict(loss=loss.item(),update=True,resume=True,scope='frozen backbone, trainable linear head')))
    cache=out/'embeddings.npz'
    if cache.exists():
        with np.load(cache,allow_pickle=False) as z:
            assert np.array_equal(z['ids'],ids); X=z['embeddings']
    else:
        # Chunks persist so interrupted extraction can resume.
        chunks=out/'chunks';chunks.mkdir(exist_ok=True)
        start=time.perf_counter(); features=[]
        with torch.inference_mode():
            for i in range(0,len(ids),bs):
                path=chunks/f'{i:05}.npz'; part=ids[i:i+bs]
                if path.exists():
                    with np.load(path,allow_pickle=False) as z:
                        assert np.array_equal(z['ids'],part); emb=z['embeddings']
                else:
                    x=torch.stack([arr(j,mean,std) for j in part]).to(device)
                    emb=model(x).float().cpu().numpy()
                    assert np.isfinite(emb).all()
                    np.savez(path,ids=part,embeddings=emb)
                features.append(emb)
                if (i//bs)%20==0: print(name,'extraction',min(i+bs,len(ids)),'/',len(ids),flush=True)
        sync(device); X=np.concatenate(features)
        np.savez(cache,ids=ids,embeddings=X,labels=y,folds=folds,groups=dev.group.to_numpy())
        elapsed=time.perf_counter()-start
        (out/'extraction.json').write_text(json.dumps(dict(seconds=elapsed,images_per_second=len(ids)/elapsed,embedding_sha256=sha(cache),shape=list(X.shape),peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))
    del model
    if device=='xpu': torch.xpu.empty_cache()
    f=pd.read_csv(ROOT/'outputs/features/features_v1_plain.csv').set_index('id')
    assert f.index.is_unique
    cols=[c for c in f if not c.startswith(('psd_','hog_'))];assert len(cols)==36
    phys=f.loc[ids,cols].to_numpy(dtype=np.float32); assert np.isfinite(phys).all()
    tr=folds!=4; va=~tr
    summaries=[]
    for rep,features in [('image',X),('hybrid',np.concatenate([X,phys],axis=1))]:
      scaler=StandardScaler().fit(features[tr]); z=scaler.transform(features).astype(np.float32)
      for kind in ['linear','mlp']:
        t=time.perf_counter();torch.manual_seed(42)
        head=nn.Linear(z.shape[1],10) if kind=='linear' else nn.Sequential(nn.Linear(z.shape[1],128),nn.GELU(),nn.Dropout(.3),nn.Linear(128,10))
        opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
        xtr=torch.tensor(z[tr]);ytr=torch.tensor(y[tr]);xva=torch.tensor(z[va])
        rng=torch.Generator().manual_seed(42); hist=[]; best=-1
        dest=out/f'{rep}_{kind}';dest.mkdir(exist_ok=True)
        for epoch in range(1,41):
            head.train();loss_sum=0.
            for batch in torch.randperm(len(xtr),generator=rng).split(64):
                opt.zero_grad(); loss=nn.functional.cross_entropy(head(xtr[batch]),ytr[batch]);loss.backward();opt.step();loss_sum+=loss.item()*len(batch)
            head.eval()
            with torch.inference_mode(): p=head(xva).softmax(1).numpy()
            f1=f1_score(y[va],p.argmax(1),average='weighted',zero_division=0)
            hist.append(dict(epoch=epoch,train_loss=loss_sum/len(xtr),validation_weighted_f1=f1))
            if f1>best:
                best=f1;best_epoch=epoch;best_p=p.copy()
                torch.save(dict(model=head.state_dict(),optimizer=opt.state_dict(),epoch=epoch),dest/'best.pt')
        np.savez(dest/'scaler.npz',mean=scaler.mean_,scale=scaler.scale_)
        torch.save(dict(model=head.state_dict(),optimizer=opt.state_dict(),epoch=40,rng=rng.get_state()),dest/'last.pt')
        pd.DataFrame(hist).to_csv(dest/'history.csv',index=False)
        pdf=pd.DataFrame(dict(id=ids[va],label=y[va],fold=4,group=dev.group.to_numpy()[va],pred=best_p.argmax(1)))
        for c in range(10):pdf[f'p{c}']=best_p[:,c]
        pdf.to_csv(dest/'predictions.csv',index=False)
        result=dict(rep=rep,head=kind,encoder_parameters=n,trainable_parameters=sum(p.numel() for p in head.parameters()),dimension=z.shape[1],epoch=best_epoch,seconds=time.perf_counter()-t,**metrics(y[va],best_p))
        (dest/'metrics.json').write_text(json.dumps(result,indent=2))
        summaries.append({k:v for k,v in result.items() if k not in ('classification_report','confusion_matrix')})
        pd.DataFrame(summaries).to_csv(out/'summary.csv',index=False)
        print(name,rep,kind,'weighted F1',result['weighted_f1'],'macro',result['macro_f1'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--batch',type=int,default=8);a=p.parse_args();run(a.model,a.batch)
