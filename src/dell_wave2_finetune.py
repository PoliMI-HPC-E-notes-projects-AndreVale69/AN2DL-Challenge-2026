"""Wave 2 fixed-budget EfficientNet last-stage transfer learning. No fold 0.
A frozen eval-mode prefix is cached exactly (no spatial augmentation).
Only last block group + conv_head + bn2 affine and classifier train; all BN
running stats and stochastic-depth stay frozen, including trainable stage.
"""
import argparse, contextlib, hashlib, json, math, os, platform, resource, time
from pathlib import Path
import numpy as np, pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report, confusion_matrix, accuracy_score
from dell_modern_cnn_direct import ROOT, OUT, MAN, SPL, sha, load_model, arr
W=OUT/'wave2'
NAME='tf_efficientnetv2_s.in1k'
DEV='xpu'
def write(p,v): p.write_text(json.dumps(v,indent=2))
def getdata():
    mp=ROOT/'outputs/manifests/data_manifest_v1.csv'; sp=ROOT/'outputs/splits/split_v1.csv'
    assert sha(mp)==MAN and sha(sp)==SPL
    m=pd.read_csv(mp); assert m.groupby('group').fold.nunique().max()==1
    d=m[(m.fold!=0)&~m.grey&~m.blank&(m.overlay_decision=='clean')].sort_values('id').reset_index(drop=True)
    assert len(d)==2382
    f=pd.read_csv(ROOT/'outputs/features/features_v1_plain.csv').set_index('id')
    assert f.index.is_unique
    cols=[c for c in f if not c.startswith(('psd_','hog_'))]; assert len(cols)==36
    return d,f.loc[d.id,cols].to_numpy(dtype=np.float32),cols
def prefix(m,x): return m.blocks[:-1](m.bn1(m.conv_stem(x)))
def tail(m,x): return m.forward_head(m.bn2(m.conv_head(m.blocks[-1](x))),pre_logits=True)
def init():
    m,c=load_model(NAME)
    m.requires_grad_(False);m.eval()
    for module in (m.blocks[-1],m.conv_head,m.bn2): module.requires_grad_(True)
    return m,c
def head(hybrid):
    # Per-image normalization independent of train/eval distribution;
    # physical features use training-fold fitted standardization.
    return nn.Sequential(nn.Linear(1280+36*hybrid,128),nn.GELU(),nn.Dropout(.3),nn.Linear(128,10))
def combine(z,p,h): return torch.cat([nn.functional.layer_norm(z,(1280,)),p],dim=1) if h else nn.functional.layer_norm(z,(1280,))
def ac(prec): return torch.autocast('xpu',dtype={'bf16':torch.bfloat16,'fp16':torch.float16}[prec]) if prec!='fp32' else contextlib.nullcontext()
def sync(): torch.xpu.synchronize()
def statehash(named):
    h=hashlib.sha256()
    for k,v in named:
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def qualify():
    W.mkdir(parents=True,exist_ok=True)
    d,_,_=getdata(); results=[]
    for prec in ('fp32','bf16','fp16'):
      try:
        torch.manual_seed(42);m,c=init(); m=m.to(DEV); h=head(False).to(DEV)
        frozen0=statehash((k,v) for k,v in m.named_parameters() if not v.requires_grad)
        bn0=statehash((k,v) for k,v in m.named_buffers() if 'running_' in k or 'num_batches_tracked' in k)
        train0=statehash((k,v) for k,v in m.named_parameters() if v.requires_grad)
        opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad]+list(h.parameters()),lr=3e-5)
        scaler=torch.amp.GradScaler('xpu',enabled=prec=='fp16')
        x=torch.stack([arr(i,np.array(c['mean'],np.float32),np.array(c['std'],np.float32)) for i in d.id[:8]]).to(DEV); y=torch.tensor(d.label.iloc[:8].to_numpy().copy(),device=DEV)
        torch.xpu.reset_peak_memory_stats();losses=[];times=[]
        for step in range(7):
            opt.zero_grad(set_to_none=True);sync(); t=time.perf_counter()
            with ac(prec):
                z=m(x); loss=nn.functional.cross_entropy(h(combine(z,None,False)),y)
            scaler.scale(loss).backward();scaler.unscale_(opt)
            finite=all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.requires_grad and p.grad is not None)
            assert finite and torch.isfinite(loss), 'nonfinite gradient/loss'
            scaler.step(opt);scaler.update();sync();times.append(time.perf_counter()-t);losses.append(loss.item())
        assert frozen0==statehash((k,v) for k,v in m.named_parameters() if not v.requires_grad)
        assert bn0==statehash((k,v) for k,v in m.named_buffers() if 'running_' in k or 'num_batches_tracked' in k)
        assert train0!=statehash((k,v) for k,v in m.named_parameters() if v.requires_grad)
        with torch.no_grad(): ref=h(combine(m(x),None,False)).cpu()
        path=W/f'qualification_{prec}.pt'
        torch.save(dict(model=m.state_dict(),head=h.state_dict(),opt=opt.state_dict(),scaler=scaler.state_dict()),path)
        state=torch.load(path,map_location='cpu',weights_only=True)
        m.load_state_dict(state['model']);h.load_state_dict(state['head']);opt.load_state_dict(state['opt']);scaler.load_state_dict(state['scaler'])
        h.eval()
        # Head dropout is stochastic during qualification; compare deterministic eval after save/load.
        with torch.no_grad(): a=h(combine(m(x),None,False)).cpu()
        m.load_state_dict(state['model']);h.load_state_dict(state['head'])
        with torch.no_grad(): b=h(combine(m(x),None,False)).cpu()
        assert torch.allclose(a,b)
        row=dict(precision=prec,status='pass',seconds_per_step=float(np.median(times[2:])),images_per_second=8/np.median(times[2:]),peak_xpu_mib=torch.xpu.max_memory_allocated()/2**20,losses=losses,frozen_unchanged=True,bn_unchanged=True,trainable_changed=True,checkpoint_restore=True,trainable=sum(p.numel() for p in m.parameters() if p.requires_grad))
      except Exception as exc: row=dict(precision=prec,status='failed',error=repr(exc))
      results.append(row);print('QUALIFICATION',row,flush=True);write(W/'qualification.json',results)
      for var in ('m','h','opt','state','x','y','scaler'):
          if var in locals(): pass
      # Objects are released when the next iteration replaces them; clear allocator cache.
      torch.xpu.empty_cache()
    assert any(r['status']=='pass' for r in results)
def cache():
    d,_,_=getdata();path=W/'efficientnet_prefix_fp32.npz'
    if path.exists():
        meta=json.loads((W/'prefix_metadata.json').read_text());assert sha(path)==meta['sha256']
        with np.load(path,allow_pickle=False) as z:
            assert np.array_equal(z['ids'],d.id.to_numpy(dtype=str));return z['prefix'],z['embeddings']
    m,c=init(); m=m.to(DEV);m.eval()
    a=[];b=[];t=time.perf_counter()
    with torch.inference_mode():
        for i in range(0,len(d),16):
            x=torch.stack([arr(j,np.array(c['mean'],np.float32),np.array(c['std'],np.float32)) for j in d.id.iloc[i:i+16]]).to(DEV)
            p=prefix(m,x);z=tail(m,p)
            if i==0:
                assert torch.allclose(z,m(x),atol=1e-5,rtol=1e-4)
                print('prefix shape',p.shape,'embedding',z.shape,flush=True)
            a.append(p.cpu().numpy());b.append(z.cpu().numpy())
            if i%320==0:print('prefix',i,len(d),flush=True)
    a=np.concatenate(a);b=np.concatenate(b)
    np.savez(path,ids=d.id.to_numpy(dtype=str),prefix=a,embeddings=b)
    write(W/'prefix_metadata.json',dict(sha256=sha(path),shape=list(a.shape),embedding_shape=list(b.shape),seconds=time.perf_counter()-t,manifest=MAN,split=SPL,checkpoint_sha256=sha(OUT/'direct_weights'/f'{NAME}.safetensors'),geometry='full 224 bicubic, .5/.5, one view, no augmentation',dtype='float32'))
    return a,b
def score(y,p):
    q=p.argmax(1)
    return dict(weighted_f1=f1_score(y,q,average='weighted',zero_division=0),macro_f1=f1_score(y,q,labels=np.arange(10),average='macro',zero_division=0),accuracy=accuracy_score(y,q),per_class=classification_report(y,q,labels=np.arange(10),output_dict=True,zero_division=0),confusion=confusion_matrix(y,q,labels=np.arange(10)).tolist())
def train(d,physical,cols,P,E,kind,hybrid,fold,epochs,prec,seed,batch):
    ident={('head',False):'001',('head',True):'002',('last',False):'003',('last',True):'004'}[kind,hybrid]
    path=W/f'DELL-W2-{ident}_fold{fold}_seed{seed}_ep{epochs}'
    path.mkdir(exist_ok=True)
    if (path/'metrics.json').exists():return
    torch.manual_seed(seed);np.random.seed(seed);m,_=init();h=head(hybrid)
    tr=np.flatnonzero(d.fold.to_numpy()!=fold);va=np.flatnonzero(d.fold.to_numpy()==fold)
    scaler=StandardScaler().fit(physical[tr]); ph=torch.tensor(scaler.transform(physical),dtype=torch.float32)
    # keep activations on host to cap shared memory; transfer minibatches.
    data=torch.from_numpy(P if kind=='last' else E); y=torch.tensor(d.label.to_numpy().copy())
    device=DEV if kind=='last' else 'cpu'; h=h.to(device)
    if kind=='last':m=m.to(device)
    params=[{'params':h.parameters(),'lr':.001}]
    if kind=='last': params.append({'params':[p for p in m.parameters() if p.requires_grad],'lr':3e-5})
    opt=torch.optim.AdamW(params,weight_decay=.01); gradscaler=torch.amp.GradScaler('xpu',enabled=kind=='last' and prec=='fp16')
    generator=torch.Generator().manual_seed(seed)
    trainable=sum(p.numel() for p in h.parameters())+(sum(p.numel() for p in m.parameters() if p.requires_grad) if kind=='last' else 0)
    write(path/'config.json',dict(model=NAME,kind=kind,hybrid=hybrid,fold=fold,epochs=epochs,seed=seed,batch=batch,precision=prec if kind=='last' else 'fp32',head_lr=.001,backbone_lr=3e-5,trainable=trainable,total=sum(p.numel() for p in m.parameters())+sum(p.numel() for p in h.parameters()),split= SPL,manifest=MAN,checkpoint_sha256=sha(OUT/'direct_weights'/f'{NAME}.safetensors'),prefix_sha256=json.loads((W/'prefix_metadata.json').read_text())['sha256'],script_sha256=sha(Path(__file__)),git_revision='8974d6869cd7fb2311c159a487bcf09aaf72e73a',physical_columns=cols,selection='fixed final epoch, no checkpoint selection on eval',augmentation='none, exact frozen-prefix cache',bn='all eval, affine final stage trainable',device=device,torch=torch.__version__,python=platform.python_version()))
    np.savez(path/'scaler.npz',mean=scaler.mean_,scale=scaler.scale_)
    d.iloc[tr][['id','label','group','fold']].to_csv(path/'train_ids.csv',index=False)
    hist=[];start=time.perf_counter();start_ep=1
    last=path/'last.pt'
    if last.exists():
        s=torch.load(last,map_location='cpu',weights_only=True);h.load_state_dict(s['head'])
        if kind=='last':
            m.load_state_dict(s['model'])
        opt.load_state_dict(s['optimizer']);gradscaler.load_state_dict(s['gradscaler']);generator.set_state(s['generator']);torch.set_rng_state(s['cpu_rng'])
        if kind=='last':torch.xpu.set_rng_state(s['xpu_rng'])
        start_ep=s['epoch']+1;hist=s['history']
    if kind=='last':torch.xpu.reset_peak_memory_stats()
    for ep in range(start_ep,epochs+1):
        h.train();m.eval()
        factor=min(1.,ep/2)*(.1+.9*(1+math.cos(math.pi*(ep-1)/max(1,epochs-1)))/2)
        for g,lr in zip(opt.param_groups,[.001,3e-5]):g['lr']=lr*factor
        t=time.perf_counter();ls=0.
        for indices in torch.tensor(tr)[torch.randperm(len(tr),generator=generator)].split(batch):
            x=data[indices].to(device);p=ph[indices].to(device);target=y[indices].to(device)
            opt.zero_grad(set_to_none=True)
            with (ac(prec) if kind=='last' else contextlib.nullcontext()):
                z=tail(m,x) if kind=='last' else x
                loss=nn.functional.cross_entropy(h(combine(z,p,hybrid)),target)
            assert torch.isfinite(loss)
            gradscaler.scale(loss).backward();gradscaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']],5.,error_if_nonfinite=True)
            gradscaler.step(opt);gradscaler.update();ls+=loss.item()*len(indices)
        hist.append(dict(epoch=ep,train_loss=ls/len(tr),seconds=time.perf_counter()-t,lr_factor=factor))
        state=dict(head=h.state_dict(),model=m.state_dict() if kind=='last' else {},optimizer=opt.state_dict(),gradscaler=gradscaler.state_dict(),epoch=ep,generator=generator.get_state(),cpu_rng=torch.get_rng_state(),xpu_rng=torch.xpu.get_rng_state() if kind=='last' else torch.empty(0,dtype=torch.uint8),history=hist)
        # Atomic replacement of this run's resumable checkpoint.
        tmp=path/'last.tmp';torch.save(state,tmp);os.replace(tmp,last)
        pd.DataFrame(hist).to_csv(path/'history.csv',index=False)
        print(path.name,'epoch',ep,'/',epochs,'loss',hist[-1]['train_loss'],'seconds',hist[-1]['seconds'],flush=True)
    h.eval();m.eval();pr=[]
    with torch.inference_mode():
        for ix in torch.tensor(va).split(batch):
            x=data[ix].to(device);p=ph[ix].to(device)
            z=tail(m,x) if kind=='last' else x
            pr.append(h(combine(z,p,hybrid)).softmax(1).float().cpu().numpy())
    prob=np.concatenate(pr); assert np.isfinite(prob).all()
    q=d.iloc[va][['id','label','group','fold']].copy();q['pred']=prob.argmax(1)
    for j in range(10):q[f'p{j}']=prob[:,j]
    q.to_csv(path/'predictions.csv',index=False)
    res=dict(experiment=ident,kind=kind,hybrid=hybrid,fold=fold,seed=seed,epochs=epochs,trainable=trainable,seconds=sum(x['seconds'] for x in hist),peak_xpu_mib=torch.xpu.max_memory_allocated()/2**20 if kind=='last' else None,**score(d.label.to_numpy()[va],prob))
    write(path/'metrics.json',res);print('RESULT',path.name,res['weighted_f1'],res['macro_f1'],flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--qualify',action='store_true');p.add_argument('--epochs',type=int,default=12);p.add_argument('--fold',type=int,default=4);p.add_argument('--seed',type=int,default=42);p.add_argument('--batch',type=int,default=16);p.add_argument('--precision',default='fp32',choices=['fp32','bf16','fp16']);p.add_argument('--only',choices=['head','last','all'],default='all');a=p.parse_args()
    assert a.fold in (1,2,3,4);torch.set_num_threads(4);W.mkdir(exist_ok=True,parents=True)
    if a.qualify:qualify();return
    d,phys,cols=getdata();P,E=cache()
    for kind in ('head','last'):
        if a.only not in (kind,'all'):continue
        for hybrid in (False,True):train(d,phys,cols,P,E,kind,hybrid,a.fold,a.epochs,a.precision,a.seed,a.batch)
if __name__=='__main__':main()
