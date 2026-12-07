"""Native X58 Shared C4 release adapter; uses original architecture and augmentation.
Smoke mode runs on CPU, four development training and four held-out examples only.
Full fitting and outer/test image inference require separately approved config.
"""
import argparse,math,time,random,json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from PIL import Image
from dell_wave4_contract import ROOT,MAN,SPL,PC,clean,approval,selection,template,require,sha,write_json
from dell_gate_smoke_contract import smoke_config,smoke_rows
sys.path.insert(0,str(ROOT/'src/x58/wave2'))
from predict_release import preprocess,predict_batch,make,train

def raw(ids,scope):
    frames=[]
    for id in ids:
        with Image.open(ROOT/'data'/('test' if scope=='test' else 'train')/f'{id}.png') as im:frames.append(preprocess(im))
    return torch.from_numpy(np.stack(frames))
def sync(dev):
    if dev!='cpu':getattr(torch,dev).synchronize()
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','train','infer']);p.add_argument('--scope',required=True,choices=['development','outer','final','test']);p.add_argument('--approval',required=True);p.add_argument('--approval-sha256',required=True);p.add_argument('--manifest');p.add_argument('--manifest-sha256');p.add_argument('--seed',type=int,default=42);p.add_argument('--device',choices=['cpu','cuda','xpu'],default='cuda');p.add_argument('--checkpoints',nargs='+');p.add_argument('--output',required=True);a=p.parse_args()
    smoke=a.action=='smoke';require(not smoke or (a.scope=='development' and a.device=='cpu'),'smoke restricted to CPU development')
    cfg=smoke_config(a.approval,a.approval_sha256) if smoke else approval(a.approval,a.approval_sha256,a.scope)
    c=cfg['models']['x58'];require(c['arch']=='multiview' and c['epochs']==80 and c['size']==128 and c['policy']=='ordinary' and c['views']==4 and c['effective_batch']==64 and c['micro']==16,'unsupported X58 config')
    out=Path(a.output);require(not out.exists(),'refuse overwrite');torch.set_num_threads(1 if smoke else 4)
    if a.action in ('smoke','train'):
        require((smoke or a.scope in ('outer','final')) and a.seed in c['seeds'] and (a.scope!='final' or 'x58' in cfg['weights']),'train config')
        if smoke:d,va=smoke_rows()
        else:
            require(cfg['training_manifest_sha256'][a.scope]==a.manifest_sha256,'manifest not approved');d=selection(a.manifest,a.manifest_sha256,a.scope)
        random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);m=make('multiview').to(a.device);require(sum(v.numel() for v in m.parameters())==584170,'architecture identity')
        x=raw(d.id,'train');y=torch.tensor(d.label.to_numpy(),dtype=torch.long);g=torch.Generator().manual_seed(a.seed)
        opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001);steps=math.ceil(len(d)/64);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:train.lr_at(s,80*steps,3*steps));initial=train.cpu_state(m);hist=[]
        out.mkdir(parents=True);d.to_csv(out/'train_ids.csv',index=False)
        conf=dict(member='x58',arch='multiview',epochs=1 if smoke else 80,scope=a.scope,smoke_only=smoke,seed=a.seed,approval_sha256=a.approval_sha256,training_manifest_sha256=a.manifest_sha256,manifest_sha256=MAN,split_sha256=SPL,class_order=list(range(10)),preprocessing='noise normalization, asinh(/3), 2x box mean',policy='ordinary; four internal C4 views',source_hashes={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'src/x58/models.py',ROOT/'src/x58/train.py',ROOT/'src/x58/architectures/symmetry.py',ROOT/'src/x58/architectures/run_variant.py',ROOT/'src/galaxy_features.py')})
        write_json(out/'config.json',conf)
        for ep in range(1,2 if smoke else 81):
            m.train();t=time.perf_counter();perm=torch.randperm(len(d),generator=g);ls=0.
            for j in range(0,len(d),64):
                ids=perm[j:j+64];opt.zero_grad();xb=train.augment(x[ids],8);yb=y[ids]
                for k in range(0,len(ids),16):
                    xx=xb[k:k+16].to(a.device);yy=yb[k:k+16].to(a.device);loss=torch.nn.functional.cross_entropy(m(xx),yy,label_smoothing=.1)
                    require(torch.isfinite(loss).item(),'nonfinite loss');(loss*len(yy)/len(ids)).backward();ls+=loss.item()*len(yy)
                opt.step();sched.step()
            sync(a.device);hist.append(dict(epoch=ep,loss=ls/len(d),seconds=time.perf_counter()-t));write_json(out/'history.json',hist);train.save(out/'last.pt',dict(model=train.cpu_state(m),config=conf,epoch=ep,optimizer=opt.state_dict(),scheduler=sched.state_dict(),history=hist));print(hist[-1],flush=True)
        if smoke:
            require(any(not torch.equal(v,initial[k]) for k,v in train.cpu_state(m).items() if v.is_floating_point()),'no parameter change')
            m.eval();restored=make('multiview').to(a.device);ck=torch.load(out/'last.pt',map_location='cpu',weights_only=True);restored.load_state_dict(ck['model']);restored.eval()
            xx=raw(va.id,'development').to(a.device);q=predict_batch(restored,xx,'ordinary',True).cpu().numpy();direct=predict_batch(m,xx,'ordinary',True).cpu().numpy();rot=predict_batch(restored,torch.rot90(xx,1,(-2,-1)),'ordinary',True).cpu().numpy()
            delta=float(np.max(abs(q-direct)));invariance=float(np.max(abs(q-rot)));require(delta<1e-6 and invariance<1e-5,'restore/invariance mismatch')
            # Also replay original fixed epoch-80 held-out fold4 checkpoint from native worktree.
            orig=ROOT/'outputs/runs/x58/X58-010_shared_c4_128_seed42/last.pt';require(sha(orig)=='8c3db2a845dc902e821728f5bb1fbb760649bde55cd1e7f0e56e20e3384199bc','legacy checkpoint digest')
            # Only allow NumPy numeric metadata from the known, verified local checkpoint.
            allowed=[np.ndarray,np.dtype,np._core.multiarray._reconstruct]+[type(np.dtype(k)) for k in ('float16','float32','float64','int8','int16','int32','int64','uint8','uint16','uint32','uint64','bool')]
            with torch.serialization.safe_globals(allowed):old=torch.load(orig,map_location='cpu',weights_only=True)
            require(old['epoch']==80,'old checkpoint epoch')
            restored.load_state_dict(old['model']);replay=predict_batch(restored,xx,'ordinary',True).cpu().numpy()
            va[PC]=q;va.to_csv(out/'probabilities.csv',index=False);va[PC]=replay;va.to_csv(out/'original_replay.csv',index=False)
            write_json(out/'smoke_result.json',dict(smoke_only=True,actual_optimizer_updates=1,train_rows=len(d),eval_rows=len(va),restoration_max_delta=delta,c4_max_delta=invariance,checkpoint_sha256=sha(out/'last.pt'),probabilities_sha256=sha(out/'probabilities.csv'),original_checkpoint_sha256=sha(orig)))
        return
    require(a.scope in ('outer','test'),'inference scope');train_scope='outer' if a.scope=='outer' else 'final';expected=cfg['training_manifest_sha256'][train_scope];paths=list(map(Path,a.checkpoints or []));require(len(paths)==len(c['seeds']),'checkpoint count')
    d=template()[['id']] if a.scope=='test' else clean().query('fold == 0').reset_index(drop=True)
    models=[];seeds=[]
    for pth in paths:
        ck=torch.load(pth,map_location='cpu',weights_only=True);m=make('multiview').to(a.device);m.load_state_dict(ck['model']);m.eval();k=ck['config']
        require(ck['epoch']==80 and not k.get('smoke_only') and k['scope']==train_scope and k['approval_sha256']==cfg.get('training_approval_sha256',{}).get(train_scope,a.approval_sha256) and k['training_manifest_sha256']==expected and k['class_order']==list(range(10)),'checkpoint provenance')
        for rel,h in k['source_hashes'].items():require(sha(ROOT/rel)==h,'source mismatch')
        seeds.append(k['seed']);models.append(m)
    require(sorted(seeds)==sorted(c['seeds']),'seed mismatch');pp=[];t=time.perf_counter()
    for j in range(0,len(d),16):
        x=raw(d.id.iloc[j:j+16],a.scope).to(a.device);pp.append(torch.stack([predict_batch(m,x,'ordinary',True) for m in models]).mean(0).cpu().numpy())
    sync(a.device);d[PC]=np.concatenate(pp);out.mkdir(parents=True);d.to_csv(out/'probabilities.csv',index=False);write_json(out/'provenance.json',dict(member='x58',scope=a.scope,approval_sha256=a.approval_sha256,training_manifest_sha256=expected,checkpoint_sha256s=[sha(p) for p in paths],probabilities_sha256=sha(out/'probabilities.csv'),seconds=time.perf_counter()-t))
if __name__=='__main__':main()
