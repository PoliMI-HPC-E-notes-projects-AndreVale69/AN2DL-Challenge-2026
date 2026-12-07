"""Evaluate only final epoch checkpoints on their held-out development fold.
No training, no fold 0, no test inference. External C4/D4 transformations are
probability averages; shared C4 already pools four views inside its encoder.
"""
import sys, json, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import precision_recall_fscore_support
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'architectures'))
from run_variant import factory, train, models, SharedViewCNN

ROOT=train.ROOT
W2=train.OUT/'wave2'

def make(arch):
    if arch=='small_shared':
        return SharedViewCNN(models.SmallCNN(widths=(28,56,112,104)).features,channels=104,views=4)
    return factory(arch)

@torch.inference_mode()
def infer(m,x,device,bs,policy):
    """Each policy returns probabilities, wall seconds and numerical consistency."""
    views={'ordinary':[(0,False)],'c4':[(k,False) for k in range(4)],
           'd4':[(k,f) for k in range(4) for f in (False,True)],
           'reflection_prob':[(0,False),(0,True)],'reflection_logit':[(0,False),(0,True)]}[policy]
    out=[]; max_delta=0.; agree=0; n=0; train.sync(device); t=time.perf_counter()
    for i in range(0,len(x),bs):
        xb=train.batch(x,slice(i,i+bs)).to(device)
        z=torch.stack([m(train.dihedral(xb,k,f)).float() for k,f in views])
        probs=F.softmax(z,dim=-1)
        p=F.softmax(z.mean(0),dim=-1) if policy=='reflection_logit' else probs.mean(0)
        max_delta=max(max_delta,float((probs-probs[:1]).abs().max()))
        agree+=int((probs.argmax(-1)==probs[:1].argmax(-1)).sum()); n+=probs.shape[0]*probs.shape[1]
        out.append(p.cpu().numpy())
    train.sync(device)
    return np.concatenate(out),time.perf_counter()-t,dict(max_probability_delta=max_delta,view_argmax_agreement=agree/n)

def export(run,output):
    cfg=json.loads((run/'config.json').read_text())
    assert cfg['inner'] in [1,2,3,4] and cfg['epochs']==80 and cfg['manifest_hashes']==train.HASHES
    assert cfg['train_folds']==[f for f in range(1,5) if f!=cfg['inner']]
    for f,h in cfg['code_hashes'].items(): assert train.digest(Path(train.__file__).parent/f)==h
    if (run/'architecture_source.json').exists():
        for f,h in json.loads((run/'architecture_source.json').read_text()).items():
            assert train.digest(Path(__file__).resolve().parents[1]/'architectures'/f)==h
    ckpath=run/'last.pt'; ck=torch.load(ckpath,map_location='cpu',weights_only=False)
    assert ck['epoch']==80
    tr,va=train.selection(cfg['inner']); assert len(tr)==cfg['train_n'] and len(va)==cfg['inner_n']
    x=train.cache(va,cfg['size'],cfg['inner'],'val')
    device=torch.device('cuda'); m=make(cfg['arch']).to(device); m.load_state_dict(ck['model']); m.eval()
    output.mkdir(parents=True,exist_ok=True)
    meta=dict(config=cfg,checkpoint_epoch=80,checkpoint_sha256=train.digest(ckpath),checkpoint_source=str(ckpath.relative_to(ROOT)),selection_policy='fixed epoch 80; no evaluation-selected checkpoint',manifest_hashes=train.HASHES,preprocessing='Wave 1 noise normalization, asinh(/3), 2x box mean at 128',source_hashes={str(p.relative_to(ROOT)):train.digest(p) for p in [Path(__file__),Path(train.__file__),Path(models.__file__),Path(__file__).resolve().parents[1]/'architectures'/'symmetry.py']},parameters=sum(p.numel() for p in m.parameters()),training_elapsed_s=ck['elapsed_s'],peak_gpu_mib=max(r['peak_gpu_mib'] for r in ck['history']),policies={})
    shared=cfg['arch'] in ['multiview','small_shared']
    policies=['ordinary','c4','d4']+(['reflection_prob','reflection_logit'] if shared else [])
    y=va.label.to_numpy()
    for policy in policies:
        p,s,cons=infer(m,x,device,min(cfg['micro'],64),policy)
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5)
        met=train.metrics(y,p)
        if policy=='ordinary':
            expected=ck['history'][-1]['inner_weighted_f1']
            assert abs(met['weighted_f1']-expected)<1e-8,(met['weighted_f1'],expected)
            meta['history_score_verified']=expected
        pr,re,f1,support=precision_recall_fscore_support(y,p.argmax(1),labels=list(range(10)),zero_division=0)
        met['per_class']=[dict(label=i,precision=float(pr[i]),recall=float(re[i]),f1=float(f1[i]),support=int(support[i])) for i in range(10)]
        frame=va[['id','label','fold','group']].copy()
        for i in range(10): frame[f'p{i}']=p[:,i]
        path=output/f'{policy}.csv'; frame.to_csv(path,index=False)
        meta['policies'][policy]=dict(metrics=met,inference_s=s,images_s=len(y)/s,sha256=train.digest(path),**cons)
        print(cfg['id'],policy,met['weighted_f1'],s,flush=True)
    if shared:
        meta['ordinary_internal_views']=4
        # All four external rotations must yield the same probabilities in eval.
        assert meta['policies']['c4']['max_probability_delta']<1e-4
    train.dump(output/'metadata.json',meta)
    return meta

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('run',type=Path); p.add_argument('output',type=Path); a=p.parse_args()
    torch.set_num_threads(4); export(a.run.resolve(),a.output.resolve())
