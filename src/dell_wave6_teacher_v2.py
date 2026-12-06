"""Fold-safe offline teacher targets from the exact HP-W3-011 final checkpoint.
Only original clean student training IDs are rendered. HP GPU is not used.
C4 mean of per-view softmax(logits/T) is the primary economical pilot.
"""
import os
os.environ['XFORMERS_DISABLED']='1'
import argparse,hashlib,json,sys,time,resource
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn.attention import sdpa_kernel,SDPBackend
from PIL import Image
from dell_wave4_contract import ROOT,MAN,SPL,COLS,clean,require,sha,write_json
O=ROOT/'outputs/runs/dell/wave6'
G=ROOT/'outputs/runs/dell/wave4/final_gate/hp_complete_priority'
V=O/'teacher_vendor/outputs/runs/hp/vendor'
WEIGHT='0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73'
REV='7764ea0f912e53c92e82eb78a2a1631e92725fc8'
T=4.
def ids_hash(d):return hashlib.sha256('\n'.join(d.id).encode()).hexdigest()
def scope(fold,config,d):
    require(fold in (1,2,3,4),'fold must be 1-4')
    require(set(d.fold)=={1,2,3,4} and len(d)==2382 and d.group.nunique()==2370,'dev scope')
    train=d[d.fold!=fold].reset_index(drop=True);val=d[d.fold==fold].reset_index(drop=True)
    require(config['fold']==fold and config['experiment']=='HP-W3-011' and config['blocks']==2 and config['pooling']=='cls' and config['seed']==42 and config['epochs']==20,'teacher configuration')
    require(config['manifest_sha256']==MAN and config['split_sha256']==SPL and config['model']['checkpoint_sha256']==WEIGHT and config['model']['revision']==REV,'teacher provenance')
    require(config['train_count']==len(train) and config['val_count']==len(val) and ids_hash(train)==config['train_ids_sha256'] and ids_hash(val)==config['validation_ids_sha256'],'exact teacher membership')
    require(set(train.id).isdisjoint(val.id) and set(train.group).isdisjoint(val.group),'teacher/eval leakage')
    require(set(train.fold)==({1,2,3,4}-{fold}),'teacher training folds')
    return train,val
def targets(logits,T=4.):
    require(T>0 and logits.ndim==3 and logits.shape[1:]==(4,10) and np.isfinite(logits).all(),'teacher view logits')
    # The mean of the softened probability vectors is not softmax(mean logits/T).
    x=np.asarray(logits,np.float64)/T;x-=x.max(-1,keepdims=True);e=np.exp(x);p=e/e.sum(-1,keepdims=True);return p.mean(1)
def verify_targets(ids,p,train,val):
    require(np.array_equal(ids,train.id.to_numpy(dtype=str)) and len(set(ids))==len(train),'target exact membership/order')
    require(set(ids).isdisjoint(val.id),'target contains evaluation IDs')
    require(p.shape==(len(train),10) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-7),'target probabilities')
def provenance(fold):
    d=clean().query('fold != 0').reset_index(drop=True)
    path=G/f'outputs/runs/hp/wave3/train/HP-W3-011_b2_cls_fold{fold}_seed42'
    c=json.loads((path/'config.json').read_text());tr,va=scope(fold,c,d)
    s=json.loads((path/'metrics.json').read_text())
    audited=json.loads((O/'complete_artifact_provenance.json').read_text())['hp']['hp_two_block'][str(fold)]
    require(sha(path/'final.pt')==s['checkpoint_sha256']==audited['checkpoint_sha256'] and sha(path/'config.json')==audited['config_sha256'],'teacher audited checkpoint')
    require(sha(G/'src/hp_wave3_train.py')==c['script_sha256'],'teacher source')
    return path,c,tr,va
def build_teacher(fold):
    path,c,tr,va=provenance(fold)
    require(sha(V/'dinov2_vitb14_pretrain.pth')==WEIGHT,'vendor weights')
    v=json.loads((O/'teacher_vendor_provenance.json').read_text());require(v['revision']==REV and v['weight_sha256']==WEIGHT,'vendor provenance')
    receipt=json.loads((O/'teacher_vendor/receipt.json').read_text())
    # Original transfer receipt is checked again by the common bundle verifier below.
    from dell_wave6_audit_complete import verify_bundle
    verify_bundle(O/'teacher_vendor')
    sys.path.insert(0,str(V/'dinov2'))
    from dinov2.hub.backbones import dinov2_vitb14
    m=dinov2_vitb14(pretrained=False);m.load_state_dict(torch.load(V/'dinov2_vitb14_pretrain.pth',map_location='cpu',weights_only=True),strict=True)
    require(len(m.blocks)==12 and not m.chunked_blocks and m.num_register_tokens==0,'backbone shape')
    class Teacher(nn.Module):
        def __init__(self,m):
            super().__init__();self.model=m
            self.head=nn.Sequential(nn.LayerNorm(768,elementwise_affine=False),nn.Dropout(.1),nn.Linear(768,10))
        def forward(self,x):
            # Exact HP CLS representation: all twelve blocks and the frozen norm.
            with sdpa_kernel(SDPBackend.MATH):
                return self.head(self.model.forward_features(x)['x_norm_clstoken'])
    net=Teacher(m);ck=torch.load(path/'final.pt',map_location='cpu',weights_only=True)
    require(ck['epoch']==20 and ck['config']==c,'actual checkpoint')
    expected={k for k,_ in net.named_parameters() if k.startswith(('model.blocks.10.','model.blocks.11.','head.'))}
    require(set(ck['state'])==expected and sum(v.numel() for v in ck['state'].values())==c['trainable_parameters'],'trainable checkpoint keys')
    with torch.no_grad():
        for k,p in net.named_parameters():
            if k in expected:p.copy_(ck['state'][k])
    return net.eval().requires_grad_(False),c,tr,va,path
def image(id):
    with Image.open(ROOT/'data/train'/f'{id}.png') as im:
        require(im.size==(256,256) and im.mode=='RGB','image geometry')
        a=np.asarray(im.resize((224,224),Image.Resampling.BICUBIC),np.float32)/255
    return torch.from_numpy(((a-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)).transpose(2,0,1).copy())
def generate(fold,device='xpu'):
    out=O/f'teacher_fold{fold}';require(not out.exists(),'refuse overwriting teacher targets');out.mkdir()
    t=time.perf_counter();net,c,tr,va,path=build_teacher(fold)
    tr[COLS].to_csv(out/'teacher_train_ids.csv',index=False);va[COLS].to_csv(out/'student_evaluation_ids.csv',index=False)
    # CPU versus accelerator qualification uses only permitted training examples.
    x=torch.stack([image(i) for i in tr.id.iloc[:2]])
    with torch.inference_mode():ref=net(x).numpy();net=net.to(device);q=net(x.to(device)).cpu().numpy()
    delta=float(np.max(np.abs(q-ref)));require(np.allclose(q,ref,atol=2e-4,rtol=2e-4),'CPU/accelerator logit replay')
    setup=time.perf_counter()-t
    print('TEACHER QUALIFIED',fold,device,delta,flush=True)
    if device=='xpu':torch.xpu.reset_peak_memory_stats()
    t=time.perf_counter();parts=[];batch=8
    with torch.inference_mode():
        for j in range(0,len(tr),batch):
            x=torch.stack([image(i) for i in tr.id.iloc[j:j+batch]]).to(device)
            l=np.stack([net(torch.rot90(x,v,(-2,-1)).contiguous()).float().cpu().numpy() for v in range(4)],1)
            require(np.isfinite(l).all(),'teacher nonfinite')
            parts.append(l)
            if j%128==0:print('TEACHER',fold,j,len(tr),flush=True)
    l=np.concatenate(parts);p=targets(l,T);ids=tr.id.to_numpy(dtype=str);verify_targets(ids,p,tr,va)
    logitsmean=l.astype(np.float64).mean(1)/T;logitsmean-=logitsmean.max(1,keepdims=True);e=np.exp(logitsmean);alternative=e/e.sum(1,keepdims=True)
    f=out/'teacher_targets.npz';np.savez_compressed(f,ids=ids,class_order=np.arange(10),view_logits=l,probabilities_T4=p,temperature=T)
    report=dict(fold=fold,teacher='HP-W3-011 b2 CLS seed42 final20',checkpoint_sha256=sha(path/'final.pt'),config_sha256=sha(path/'config.json'),pretrained_sha256=WEIGHT,vendor_revision=REV,teacher_train_ids_sha256=ids_hash(tr),teacher_train_csv_sha256=sha(out/'teacher_train_ids.csv'),evaluation_ids_sha256=ids_hash(va),evaluation_csv_sha256=sha(out/'student_evaluation_ids.csv'),train_count=len(tr),eval_count=len(va),teacher_train_folds=sorted(int(f) for f in tr.fold.unique()),group_disjoint=True,temperature=T,aggregation='mean of C4 per-view softmax(logits / 4); not softmax(mean logits / 4)',views=[0,90,180,270],targets_sha256=sha(f),source_sha256=sha(Path(__file__)),cpu_xpu_logit_max_delta=delta,mean_probability_vs_logit_aggregation_abs_difference=float(np.mean(abs(p-alternative))),max_probability_vs_logit_aggregation_abs_difference=float(np.max(abs(p-alternative))),device=device,attention_backend='PyTorch SDPA math (no fused XPU primitive)',precision='FP32',setup_seconds=setup,extraction_seconds=time.perf_counter()-t,peak_xpu_mib=torch.xpu.max_memory_allocated()/2**20 if device=='xpu' else None,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,no_student_eval_targets=True)
    write_json(out/'provenance.json',report);print('TEACHER TARGETS COMPLETE',json.dumps(report),flush=True)
def load_targets(fold):
    path,c,tr,va=provenance(fold);out=O/f'teacher_fold{fold}';r=json.loads((out/'provenance.json').read_text());f=out/'teacher_targets.npz'
    require(r['fold']==fold and r['checkpoint_sha256']==sha(path/'final.pt') and r['config_sha256']==sha(path/'config.json') and r['pretrained_sha256']==WEIGHT and r['teacher_train_ids_sha256']==ids_hash(tr) and r['evaluation_ids_sha256']==ids_hash(va),'target teacher provenance')
    require(sha(out/'teacher_train_ids.csv')==r['teacher_train_csv_sha256'] and pd.read_csv(out/'teacher_train_ids.csv')[COLS].equals(tr[COLS]),'teacher train CSV')
    require(sha(out/'student_evaluation_ids.csv')==r['evaluation_csv_sha256'] and pd.read_csv(out/'student_evaluation_ids.csv')[COLS].equals(va[COLS]),'teacher evaluation CSV')
    require(sha(f)==r['targets_sha256'],'target file hash')
    with np.load(f,allow_pickle=False) as a:
        ids=a['ids'];p=a['probabilities_T4'];l=a['view_logits'];require(np.array_equal(a['class_order'],np.arange(10)) and float(a['temperature'])==T,'target classes/T')
    verify_targets(ids,p,tr,va);require(np.allclose(p,targets(l,T),atol=1e-12),'target recomputation');return p,r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--fold',type=int,default=4);a.add_argument('--device',default='xpu',choices=['cpu','xpu']);x=a.parse_args()
    torch.set_num_threads(4);generate(x.fold,x.device)
