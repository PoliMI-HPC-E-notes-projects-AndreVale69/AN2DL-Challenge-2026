"""Run on HP's existing native research worktree with its verified DINOv2 modules.
Copy this file and dell_wave4_contract.py to that worktree's src directory.
No network downloads, no outer or test images unless explicitly authorized.
"""
import argparse,math,time,json,resource
from pathlib import Path
import numpy as np,pandas as pd,torch
from PIL import Image
from torch import nn
from dell_wave4_contract import ROOT,MAN,SPL,PC,clean,approval,selection,template,require,sha,write_json
WEIGHT='0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73'
def image(id,scope,mean,std):
    with Image.open(ROOT/'data'/('test' if scope=='test' else 'train')/f'{id}.png') as im:
        a=np.asarray(im.convert('RGB').resize((224,224),Image.Resampling.BICUBIC),np.float32)/255
    return torch.from_numpy(((a-mean)/std).transpose(2,0,1).copy())
from dell_gate_smoke_contract import smoke_config,smoke_rows
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['train','infer','smoke']);p.add_argument('--scope',required=True,choices=['development','outer','final','test']);p.add_argument('--approval',required=True);p.add_argument('--approval-sha256',required=True);p.add_argument('--manifest');p.add_argument('--manifest-sha256');p.add_argument('--seed',type=int,default=42);p.add_argument('--device',choices=['cpu','cuda','xpu'],default='cuda');p.add_argument('--batch',type=int,default=16);p.add_argument('--checkpoints',nargs='+');p.add_argument('--output',required=True);a=p.parse_args()
    smoke=a.action=='smoke';require(not smoke or (a.scope=='development' and a.device=='cpu'),'smoke CPU development only')
    cfg=smoke_config(a.approval,a.approval_sha256) if smoke else approval(a.approval,a.approval_sha256,a.scope);mc=cfg['models']['hp'];require(mc['checkpoint_sha256']==WEIGHT and mc['epochs']==20 and mc['blocks'] in (1,2) and mc['pooling']=='cls' and mc['views']==4 and mc['aggregation']=='prob','unsupported HP config')
    out=Path(a.output);require(not out.exists(),'refuse overwrite')
    # Import native vetted implementation only after the authorization gate.
    from hp_foundation import MEAN,STD
    from hp_wave2 import backbone,prefix,seed_all
    from hp_wave2_train import frozen_digest
    from hp_wave3_train import AdaptedClassifier
    torch.set_num_threads(1 if smoke else 4)
    def new():
        m,meta=backbone('base');require(meta['checkpoint_sha256']==WEIGHT,'checkpoint identity')
        return AdaptedClassifier(m,'cls',mc['blocks']).to(a.device),meta
    def get(ids,scope,vs):
        return torch.stack([torch.rot90(image(id,scope,MEAN,STD),int(v),(-2,-1)) for id,v in zip(ids,vs)]).to(a.device)
    def sync():
        if a.device!='cpu':getattr(torch,a.device).synchronize()
    if a.action in ('train','smoke'):
        require((smoke or a.scope in ('outer','final')) and (a.scope!='final' or 'hp' in cfg['weights']) and a.seed in mc['seeds'] and 32%a.batch==0,'training settings')
        if smoke:d,va=smoke_rows()
        else:
            require(a.manifest_sha256==cfg['training_manifest_sha256'][a.scope],'manifest not approved')
            d=selection(a.manifest,a.manifest_sha256,a.scope)
        seed_all(a.seed);net,base=new()
        trainable=[q for b in net.model.blocks[-mc['blocks']:] for q in b.parameters()]
        opt=torch.optim.AdamW([{'params':trainable,'lr':3e-5},{'params':net.head.parameters(),'lr':.001}],weight_decay=.01)
        accum=32//a.batch;updates=math.ceil(math.ceil(len(d)/a.batch)/accum);warm=max(1,2*updates);total=20*updates
        def scale(step):return (step+1)/warm if step<warm else .5*(1+math.cos(math.pi*min(1,(step-warm)/max(1,total-warm))))
        sched=torch.optim.lr_scheduler.LambdaLR(opt,scale);frozen=frozen_digest(net)
        out.mkdir(parents=True);d.to_csv(out/'train_ids.csv',index=False);hist=[]
        c=dict(member='hp',scope=a.scope,seed=a.seed,epochs=1 if smoke else 20,smoke_only=smoke,blocks=mc['blocks'],pooling='cls',training_manifest_sha256=a.manifest_sha256,approval_sha256=a.approval_sha256,pretrained_sha256=WEIGHT,model=base,split_sha256=SPL,manifest_sha256=MAN,training_views='random C4',inference='C4 probability',checkpoint_policy='fixed final epoch, no validation selection',batch=a.batch,accum=accum,precision='float32')
        write_json(out/'config.json',c)
        # Cache all exact C4 frozen tokens on CPU-backed memmap once per training set.
        cache=np.lib.format.open_memmap(out/'prefix.npy',mode='w+',dtype='float32',shape=(len(d),4,257,768))
        net.eval()
        with torch.no_grad():
            for j in range(0,len(d),a.batch):
                ids=d.id.iloc[j:j+a.batch].tolist()
                for v in range(4):cache[j:j+len(ids),v]=prefix(net.model,get(ids,'train',[v]*len(ids)),mc['blocks']).cpu().numpy()
        cache.flush();write_json(out/'prefix_metadata.json',dict(sha256=sha(out/'prefix.npy'),training_manifest_sha256=a.manifest_sha256,model=WEIGHT,blocks=mc['blocks'],views=4))
        y=d.label.to_numpy()
        initial=net.train_state()
        for ep in range(1 if smoke else 20):
            seed_all(a.seed+ep+1000);rng=np.random.default_rng(a.seed+ep+1000);ix=rng.permutation(len(d));views=rng.integers(0,4,len(ix));net.train();opt.zero_grad(set_to_none=True);t=time.perf_counter();loss_sum=0.
            batches=math.ceil(len(ix)/a.batch)
            for j,st in enumerate(range(0,len(ix),a.batch)):
                ii=ix[st:st+a.batch];z=torch.from_numpy(np.array(cache[ii,views[st:st+a.batch]],copy=True)).to(a.device);target=torch.from_numpy(y[ii]).long().to(a.device)
                loss=nn.functional.cross_entropy(net(z),target,reduction='sum');require(torch.isfinite(loss).item(),'nonfinite loss');n=min(32,len(ix)-(j//accum)*accum*a.batch);(loss/n).backward();loss_sum+=float(loss.detach())
                if (j+1)%accum==0 or j+1==batches:nn.utils.clip_grad_norm_([q for q in net.parameters() if q.requires_grad],1,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);sched.step()
            sync();hist.append(dict(epoch=ep+1,train_loss=loss_sum/len(d),seconds=time.perf_counter()-t));write_json(out/'history.json',hist)
            torch.save(dict(state=net.train_state(),epoch=ep+1,config=c,optimizer=opt.state_dict(),scheduler=sched.state_dict()),out/'last.tmp');(out/'last.tmp').replace(out/'last.pt');print(hist[-1],flush=True)
        require(frozen==frozen_digest(net),'frozen parameter change')
        torch.save(dict(state=net.train_state(),epoch=1 if smoke else 20,config=c),out/'final.pt')
        if smoke:
            require(any(not torch.equal(v,initial[k]) for k,v in net.train_state().items()),'no update')
            net.eval();restored,_=new();ck=torch.load(out/'final.pt',map_location='cpu',weights_only=True);restored.restore(ck['state']);restored.eval()
            require(frozen==frozen_digest(restored),'frozen prefix mismatch')
            direct=[];shared=[];raw=[]
            with torch.inference_mode():
                for v in range(4):
                    x=get(va.id.tolist(),'development',[v]*len(va));z=prefix(net.model,x,mc['blocks']);direct.append(net(z).softmax(1).numpy());shared.append(restored(z).softmax(1).numpy());raw.append(restored.images(x).softmax(1).numpy())
            q=np.mean(shared,axis=0);delta=float(np.max(abs(np.mean(direct,axis=0)-q)));reuse=float(np.max(abs(np.mean(raw,axis=0)-q)));require(delta<1e-6 and reuse<1e-6,'restore/reuse failure')
            va[PC]=q;va.to_csv(out/'probabilities.csv',index=False);write_json(out/'smoke_result.json',dict(smoke_only=True,actual_optimizer_updates=1,train_rows=len(d),eval_rows=len(va),frozen_unchanged=True,restoration_max_delta=delta,shared_prefix_max_delta=reuse,checkpoint_sha256=sha(out/'final.pt'),probabilities_sha256=sha(out/'probabilities.csv')))
        return
    require(a.scope in ('outer','test'),'inference scope');paths=list(map(Path,a.checkpoints or []));require(len(paths)==len(mc['seeds']),'checkpoint count')
    train_scope='outer' if a.scope=='outer' else 'final';expected=cfg['training_manifest_sha256'][train_scope];nets=[];seeds=[]
    for path in paths:
        s=torch.load(path,map_location='cpu',weights_only=True);c=s['config'];require(s['epoch']==20 and c['approval_sha256']==cfg.get('training_approval_sha256',{}).get(train_scope,a.approval_sha256) and c['training_manifest_sha256']==expected and c['scope']==train_scope and c['pretrained_sha256']==WEIGHT and c['blocks']==mc['blocks'] and c['pooling']==mc['pooling'] and not c.get('smoke_only'),'checkpoint provenance')
        net,_=new();net.restore(s['state']);nets.append(net.eval());seeds.append(c['seed'])
    require(sorted(seeds)==sorted(mc['seeds']),'seed mismatch')
    require(len({frozen_digest(n) for n in nets})==1,'incompatible frozen backbone')
    d=template()[['id']] if a.scope=='test' else clean().query('fold == 0').reset_index(drop=True)
    pp=[];sync();t=time.perf_counter()
    with torch.inference_mode():
        for j in range(0,len(d),a.batch):
            ids=d.id.iloc[j:j+a.batch].tolist();q=[]
            for v in range(4):
                z=prefix(nets[0].model,get(ids,a.scope,[v]*len(ids)),mc['blocks'])
                q.extend([n(z).softmax(1).cpu().numpy() for n in nets])
            pp.append(np.mean(q,axis=0))
    sync();d[PC]=np.concatenate(pp);out.mkdir(parents=True);d.to_csv(out/'probabilities.csv',index=False)
    write_json(out/'provenance.json',dict(member='hp',scope=a.scope,approval_sha256=a.approval_sha256,training_manifest_sha256=expected,checkpoint_sha256s=[sha(p) for p in paths],probabilities_sha256=sha(out/'probabilities.csv'),seconds=time.perf_counter()-t,shared_prefix=True))
if __name__=='__main__':main()
