"""Native Dell final-stage training and multi-seed D4 inference.
No outer/test access without a matching team-approved configuration.
Uses actual transformed inputs; one shared frozen prefix per view.
"""
import argparse,contextlib,json,time,math,resource
from pathlib import Path
import numpy as np,pandas as pd,torch
from PIL import Image
from torch import nn
from dell_wave4_contract import ROOT,MAN,SPL,PC,clean,approval,selection,template,require,sha,write_json
from dell_wave2_finetune import NAME,init,head,combine,prefix,tail,statehash
from dell_wave3_rotation import view
W=ROOT/'outputs/runs/dell/wave4'; W3=W.parent/'wave3'
WEIGHT='b8a4b5462df66612e3c0e63781f73f7890ccdac8bcd950b4fc0ba0c0f29bda1f'
def device_sync(dev):
    if dev!='cpu':getattr(torch,dev).synchronize()
def load_image(id,scope,c):
    with Image.open(ROOT/'data'/('test' if scope=='test' else 'train')/f'{id}.png') as im:
        a=np.asarray(im.convert('RGB').resize((224,224),Image.Resampling.BICUBIC),dtype=np.float32)/255
    return torch.tensor(((a-np.array(c['mean'],np.float32))/np.array(c['std'],np.float32)).transpose(2,0,1).copy())
def configure():
    require(sha(W.parent/'direct_weights'/f'{NAME}.safetensors')==WEIGHT,'pretrained hash mismatch')
    return init()
from dell_gate_smoke_contract import smoke_config,smoke_rows
from dell_submit_v1_cache import get_shared,prefix_digest
def fit(a):
    smoke=a.action=="smoke"
    require(not smoke or a.scope=="development","smoke scope")
    cfg=smoke_config(a.approval,a.approval_sha256) if smoke else approval(a.approval,a.approval_sha256,a.scope);mc=cfg['models']['dell']
    require((a.scope!='final' or 'dell' in cfg['weights']) and mc['checkpoint_sha256']==WEIGHT and a.seed in mc['seeds'] and mc['epochs']==12 and mc['views']==8,'unapproved Dell schedule')
    if smoke:d,va=smoke_rows()
    else:
        require(cfg['training_manifest_sha256'][a.scope]==a.manifest_sha256,'manifest not approved')
        d=selection(a.manifest,a.manifest_sha256,a.scope)
    out=Path(a.output);require(not out.exists(),'refuse overwrite')
    torch.manual_seed(a.seed);np.random.seed(a.seed);m,c=configure();h=head(False);m=m.to(a.device).eval();h=h.to(a.device)
    # Cache identity prefix once for approved training selection, not evaluation data.
    require(not smoke and a.scope=='final','independent training adapter final only')
    z,cache,cache_delta=get_shared(m,c,d,a)
    out.mkdir(parents=True);d.to_csv(out/'train_ids.csv',index=False)
    opt=torch.optim.AdamW([{'params':h.parameters(),'lr':.001},{'params':[p for p in m.parameters() if p.requires_grad],'lr':3e-5}],weight_decay=.01)
    g=torch.Generator().manual_seed(a.seed);y=torch.tensor(d.label.to_numpy());hist=[]
    frozen=statehash((k,v) for k,v in m.named_parameters() if not v.requires_grad)
    config=dict(member='dell',scope=a.scope,seed=a.seed,epochs=1 if smoke else 12,smoke_only=smoke,training_manifest_sha256=a.manifest_sha256,approval_sha256=a.approval_sha256,pretrained_sha256=WEIGHT,split_sha256=SPL,manifest_sha256=MAN,training='fixed 12 epochs, no evaluation checkpoint selection',precision='bf16' if a.device!='cpu' else 'fp32',device=a.device,model=NAME,training_rows=len(d),prefix_cache_sha256=cache['sha256'],prefix_state_sha256=cache['prefix_state_sha256'],prefix_cache_replay_max_delta=cache_delta,script_sha256=sha(Path(__file__)),training_policy='all original conservative clean 2985; no corrected greys',class_order=list(range(10)),batch=16,head_lr=.001,backbone_lr=3e-5,weight_decay=.01,dropout=.3,gradient_clip=5.,label_smoothing=0.,inference='D4 probability average, equal seeds',seed_weight=1/3)
    write_json(out/'config.json',config)
    initial=statehash((k,v) for k,v in m.named_parameters() if v.requires_grad);h_initial=statehash(h.named_parameters())
    start=time.perf_counter();torch.xpu.reset_peak_memory_stats() if a.device=='xpu' else None
    for ep in range(1,2 if smoke else 13):
        t=time.perf_counter();h.train();m.eval();factor=min(1,ep/2)*(.1+.9*(1+math.cos(math.pi*(ep-1)/11))/2)
        for group,lr in zip(opt.param_groups,[.001,3e-5]):group['lr']=lr*factor
        loss_sum=0
        for ii in torch.randperm(len(d),generator=g).split(16):
            x=torch.tensor(np.array(z[ii.numpy()],copy=True)).to(a.device);target=y[ii].to(a.device);opt.zero_grad(set_to_none=True)
            with (torch.autocast(a.device,dtype=torch.bfloat16) if a.device!='cpu' else contextlib.nullcontext()):
                loss=nn.functional.cross_entropy(h(combine(tail(m,x),None,False)),target)
            require(torch.isfinite(loss).item(),'nonfinite loss');loss.backward();nn.utils.clip_grad_norm_([p for gg in opt.param_groups for p in gg['params']],5,error_if_nonfinite=True);opt.step();loss_sum+=loss.item()*len(ii)
        hist.append(dict(epoch=ep,train_loss=loss_sum/len(d),seconds=time.perf_counter()-t,lr_factor=factor));pd.DataFrame(hist).to_csv(out/'history.csv',index=False)
        torch.save(dict(epoch=ep,model=m.state_dict(),head=h.state_dict(),config=config,optimizer=opt.state_dict()),out/'last.tmp');(out/'last.tmp').replace(out/'last.pt')
        print(hist[-1],flush=True)
    require(frozen==statehash((k,v) for k,v in m.named_parameters() if not v.requires_grad),'frozen parameter change')
    require(initial!=statehash((k,v) for k,v in m.named_parameters() if v.requires_grad) and h_initial!=statehash(h.named_parameters()),'no parameter update')
    require(prefix_digest(m)==cache['prefix_state_sha256'],'frozen prefix changed')
    write_json(out/'training_complete.json',dict(seed=a.seed,epoch=12,seconds=time.perf_counter()-start,history_sha256=sha(out/'history.csv'),checkpoint_sha256=sha(out/'last.pt'),config_sha256=sha(out/'config.json'),train_ids_sha256=sha(out/'train_ids.csv'),frozen_unchanged=True,prefix_cache_sha256=cache['sha256'],peak_allocated_mib=torch.xpu.max_memory_allocated()/2**20 if a.device=='xpu' else None))
    if smoke:
        require(initial!=statehash((k,v) for k,v in m.named_parameters() if v.requires_grad) and h_initial!=statehash(h.named_parameters()),'no update')
        q,_,rt=predict(va.id.tolist(),[out/'last.pt'],a.device,4,'development',expected_epoch=1)
        m.eval();h.eval();xx=torch.stack([load_image(i,'development',c) for i in va.id]).to(a.device)
        with torch.inference_mode():direct=np.mean([h(combine(tail(m,prefix(m,view(xx,v).contiguous())),None,False)).softmax(1).cpu().numpy() for v in range(8)],axis=0)
        require(np.allclose(q,direct,atol=1e-6),'restoration mismatch')
        va[PC]=q;va.to_csv(out/'probabilities.csv',index=False);write_json(out/'smoke_result.json',dict(smoke_only=True,actual_optimizer_updates=1,train_rows=len(d),eval_rows=len(va),frozen_unchanged=True,restoration_max_delta=float(np.max(abs(q-direct))),checkpoint_sha256=sha(out/'last.pt'),probabilities_sha256=sha(out/'probabilities.csv'),runtime=rt))
def checkpoint_paths(fold):
    return [W.parent/'wave2'/f'DELL-W2-003_fold{fold}_seed42_ep12/last.pt']+[W3/f'DELL-W3-010i_fold{fold}_seed{s}_ep12/last.pt' for s in (43,44)]
def predict(ids,paths,dev,batch,scope,expected_epoch=12):
    require(expected_epoch==12 or (expected_epoch==1 and scope=="development"),"smoke checkpoint only in development")
    models=[];heads=[];configs=[];t=time.perf_counter()
    for p in paths:
        m,c=configure();h=head(False);s=torch.load(p,map_location='cpu',weights_only=True);require(s['epoch']==expected_epoch,'not expected epoch');m.load_state_dict(s['model']);h.load_state_dict(s['head']);models.append(m.to(dev).eval());heads.append(h.to(dev).eval());configs.append(dict(path=str(p),sha256=sha(p)))
    # Verify exact equality of all frozen prefixes; otherwise reuse would be invalid.
    def prefix_digest(m):
        return statehash([(f'{name}.{k}',v) for name,module in [('stem',m.conv_stem),('bn1',m.bn1),('blocks',m.blocks[:-1])] for k,v in module.state_dict().items()])
    require(len({prefix_digest(m) for m in models})==1,'incompatible prefix weights')
    device_sync(dev);setup=time.perf_counter()-t;start=time.perf_counter();prefix_s=0;tail_s=0;load_s=0;probs=[];single=[]
    if dev!='cpu':getattr(torch,dev).reset_peak_memory_stats()
    with torch.inference_mode():
        for j in range(0,len(ids),batch):
            if j%512==0:print('INFERENCE',j,len(ids),flush=True)
            t=time.perf_counter();x=torch.stack([load_image(id,scope,c) for id in ids[j:j+batch]]).to(dev);device_sync(dev);load_s+=time.perf_counter()-t
            views=[]
            for v in range(8):
                t=time.perf_counter();z=prefix(models[0],view(x,v).contiguous());device_sync(dev);prefix_s+=time.perf_counter()-t
                t=time.perf_counter();q=[h(combine(tail(m,z),None,False)).softmax(1).cpu().numpy() for m,h in zip(models,heads)];device_sync(dev);tail_s+=time.perf_counter()-t;views.append(q)
            probs.append(np.asarray(views).mean(axis=(0,1)));single.append(np.asarray(views).mean(axis=0))
    return np.concatenate(probs),np.concatenate(single,axis=1),dict(setup_seconds=setup,seconds=time.perf_counter()-start,prefix_seconds=prefix_s,tail_seconds=tail_s,load_seconds=load_s,peak_allocated_mib=getattr(torch,dev).max_memory_allocated()/2**20 if dev!='cpu' else None,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,checkpoints=configs,shared_prefix=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['benchmark','train','infer','smoke']);p.add_argument('--scope',choices=['development','outer','final','test'],default='development');p.add_argument('--approval');p.add_argument('--approval-sha256');p.add_argument('--manifest');p.add_argument('--manifest-sha256');p.add_argument('--seed',type=int,default=42);p.add_argument('--device',choices=['cpu','xpu','cuda'],default='xpu');p.add_argument('--checkpoints',nargs='+');p.add_argument('--batch',type=int,default=16);p.add_argument('--limit',type=int,default=64);p.add_argument('--output',required=True);a=p.parse_args();torch.set_num_threads(4)
    if a.action=='smoke':require(a.scope=='development','smoke scope');fit(a);return
    if a.action=='train':require(a.scope in ('outer','final'),'training scope');fit(a);return
    out=Path(a.output);require(not out.exists(),'refuse overwrite')
    if a.action=='benchmark':
        require(a.scope=='development','benchmark scope');d=clean().query('fold == 4').iloc[:a.limit].reset_index(drop=True);paths=checkpoint_paths(4)
    else:
        require(a.scope in ('outer','test'),'inference scope');cfg=approval(a.approval,a.approval_sha256,a.scope);paths=list(map(Path,a.checkpoints or []));require(len(paths)==len(cfg['models']['dell']['seeds']),'checkpoint count')
        train_scope='outer' if a.scope=='outer' else 'final'
        expected=cfg['training_manifest_sha256'][train_scope];seeds=[]
        for p in paths:
            s=torch.load(p,map_location='cpu',weights_only=True);c=s['config'];require(c['approval_sha256']==cfg.get('training_approval_sha256',{}).get(train_scope,a.approval_sha256) and c['training_manifest_sha256']==expected and c['scope']==train_scope and c['pretrained_sha256']==WEIGHT,'checkpoint provenance');seeds.append(c['seed'])
        require(sorted(seeds)==sorted(cfg['models']['dell']['seeds']),'seed mismatch')
        d=template()[['id']] if a.scope=='test' else clean().query('fold == 0').reset_index(drop=True)
    q,each,rt=predict(d.id.tolist(),paths,a.device,a.batch,a.scope)
    out.mkdir(parents=True);d[PC]=q;d.to_csv(out/'probabilities.csv',index=False)
    if a.scope=='test':
        require(each.shape==(3,len(d),10) and np.allclose(q,each.mean(0),atol=1e-6),'seed aggregation mismatch')
        np.savez_compressed(out/'per_seed_probabilities.npz',ids=d.id.to_numpy(dtype=str),seeds=np.array(seeds),class_order=np.arange(10),probabilities=each)
    if a.action=='benchmark':
        ref=pd.read_csv(W3/'adaptive_confirmation/seed_mean_oof.csv').set_index('id').loc[d.id,PC].to_numpy()
        rt['max_probability_delta']=float(np.max(abs(ref-q)));require(np.allclose(q,ref,atol=2e-4),'development replay mismatch');rt['estimated_14736_seconds']=rt['seconds']*14736/len(d)
    else:
        rt.update(member='dell',scope=a.scope,approval_sha256=a.approval_sha256,training_manifest_sha256=expected,checkpoint_sha256s=[sha(p) for p in paths],probabilities_sha256=sha(out/'probabilities.csv'),per_seed_probabilities_sha256=sha(out/'per_seed_probabilities.npz') if a.scope=='test' else None,class_order=list(range(10)),seeds=seeds)
    write_json(out/'provenance.json',rt);print(json.dumps(rt,indent=2),flush=True)
if __name__=='__main__':main()
