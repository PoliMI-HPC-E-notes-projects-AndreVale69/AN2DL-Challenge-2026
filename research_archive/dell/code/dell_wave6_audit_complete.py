"""Audit completed incremental bundles without treating partial OOF as complete.
No fold0 images or test pixels. Fixed candidate weights only.
"""
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
from dell_wave4_contract import ROOT,MAN,SPL,PC,clean,checked_probs,require,sha,write_json
from dell_wave4_integrate import evaluate
W=ROOT/'outputs/runs/dell/wave4';G=W/'final_gate'
def verify_bundle(p):
    m=json.loads((p/'transfer_manifest.json').read_text());r=json.loads((p/'receipt.json').read_text());require(len(m)==r['verified_files'],'incomplete receipt')
    for f,h in m.items():require(sha(p/f)==h,f)
    return m
def sm(x):
    e=np.exp(x-x.max(-1,keepdims=True));return e/e.sum(-1,keepdims=True)
def hp_audit(d,p=None,experiment='HP-W3-010',blocks=1,pool='cls',seed=43):
    p=Path(p) if p is not None else G/'hp_seed43_complete';m=verify_bundle(p);base=p/'outputs/runs/hp/wave3';parts=[];records={}
    for f in range(1,5):
        q=base/f'train/{experiment}_b{blocks}_{pool}_fold{f}_seed{seed}';c=json.loads((q/'config.json').read_text());s=json.loads((q/'metrics.json').read_text())
        require(c['fold']==f and c['seed']==seed and c['experiment']==experiment and c['epochs']==20 and c['blocks']==blocks and c['pooling']==pool and c['manifest_sha256']==MAN and c['split_sha256']==SPL and c['model']['checkpoint_sha256']=='0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73','HP config')
        require(c['checkpoint_policy']=='predetermined final epoch only; held-out fold evaluated once after training' and c['inference']=='C4 probability' and c['training_views']=='random C4','HP protocol')
        tr=d[d.fold!=f];va=d[d.fold==f].reset_index(drop=True)
        for a,k in [(tr,'train_ids_sha256'),(va,'validation_ids_sha256')]:require(hashlib.sha256('\n'.join(a.id).encode()).hexdigest()==c[k],k)
        require(len(tr)==c['train_count'] and len(va)==c['val_count'] and not set(tr.group)&set(va.group),'train/eval membership')
        require(c['script_sha256']==sha(p/'src/hp_wave3_train.py'),'training source hash')
        ck=torch.load(q/'final.pt',map_location='cpu',weights_only=True);require(ck['epoch']==20 and ck['config']==c and sha(q/'final.pt')==s['checkpoint_sha256'],'actual checkpoint')
        hist=json.loads((q/'history.json').read_text());require(len(hist)==20 and [r['epoch'] for r in hist]==list(range(1,21)),'history')
        require(all(torch.isfinite(v).all().item() for v in ck['state'].values()),'checkpoint finite')
        with np.load(q/'logits.npz',allow_pickle=False) as z:
            require(np.array_equal(z['ids'],va.id.to_numpy(dtype=str)) and z['c4'].shape==(len(va),4,10) and np.isfinite(z['c4']).all(),'logits')
            expected=sm(z['c4']).mean(1)
        a=pd.read_csv(q/'probabilities.csv');pr=checked_probs(q/'probabilities.csv',va.id,va);require(np.allclose(pr,expected,atol=1e-6),'view aggregation');parts.append(a)
        records[str(f)]=dict(checkpoint_sha256=sha(q/'final.pt'),config_sha256=sha(q/'config.json'),training_ids_sha256=c['train_ids_sha256'],eval_ids_sha256=c['validation_ids_sha256'],train_count=len(tr),eval_count=len(va))
    pooled=pd.concat(parts).set_index('id').loc[d.id,PC].to_numpy();path=base/f'train_oof/{experiment}_b{blocks}_{pool}_seed{seed}/probabilities.csv';pr=checked_probs(path,d.id,d);require(np.allclose(pooled,pr,atol=1e-8),'pool mismatch')
    return pr,records
def x58_audit(d,complete=False):
    p4=G/'x58_native_fold4';p12=G/'x58_completed_folds12';verify_bundle(p4);verify_bundle(p12)
    p3=G/'x58_completed_fold3';
    if complete:verify_bundle(p3)
    out={}
    for f in ((1,2,3,4) if complete else (1,2,4)):
        if f==4:
            base=p4/'outputs/runs/x58/X58-010_shared_c4_128_seed42';b=ROOT.parent/'AN2DL-Challenge-2026/outputs/runs/x58/received_wave1_fixed_schedule_20261125/fold4/X58-010_shared_c4_128_seed42'
        else:
            q=p3 if f==3 else p12
            base=q/f'outputs/runs/x58/wave2/raw/shared_fold{f}_seed42';b=q/f'outputs/runs/x58/wave2/fixed/shared_fold{f}_seed42'
        c=json.loads((base/'config.json').read_text());m=json.loads((b/'metadata.json').read_text());require(c==m['config'] and c['class_order']==list(range(10)) and c['manifest_hashes']=={'outputs/splits/split_v1.csv':SPL,'outputs/manifests/data_manifest_v1.csv':MAN},'X58 config')
        require(c['inner']==f and c['train_folds']==[i for i in range(1,5) if i!=f] and c['epochs']==m['checkpoint_epoch']==80 and m['selection_policy']=='fixed epoch 80; no evaluation-selected checkpoint','X58 fixed protocol')
        va=d[d.fold==f].reset_index(drop=True);tr=d[d.fold!=f];require(c['train_n']==len(tr) and c['inner_n']==len(va) and not set(tr.group)&set(va.group),'X58 membership')
        require(sha(base/'last.pt')==m['checkpoint_sha256'],'X58 checkpoint hash')
        for n,h in m['source_hashes'].items():
            src=p12/n if (p12/n).is_file() else p4/n;require(src.is_file() and sha(src)==h,n)
        for n,h in c['code_hashes'].items():require(sha(p4/'src/x58'/n)==h,n)
        if (base/'architecture_source.json').exists():
            for n,h in json.loads((base/'architecture_source.json').read_text()).items():require(sha((p12 if (p12/'src/x58/architectures'/n).exists() else p4)/'src/x58/architectures'/n)==h,n)
        allowed=[np.ndarray,np.dtype,np._core.multiarray._reconstruct]+[type(np.dtype(k)) for k in ('float16','float32','float64','int8','int16','int32','int64','uint8','uint16','uint32','uint64','bool')]
        with torch.serialization.safe_globals(allowed):ck=torch.load(base/'last.pt',map_location='cpu',weights_only=True)
        require(ck['epoch']==80 and len(ck['history'])==80,'X58 actual checkpoint')
        require(ck.get('config',c)==c,'embedded config mismatch')
        require(ck['history']==json.loads((base/'history.json').read_text()),'checkpoint/external history mismatch')
        require(np.isclose(ck['history'][-1]['inner_weighted_f1'],m['history_score_verified']),'checkpoint final history score')
        require(all(torch.isfinite(v).all().item() for v in ck['model'].values()),'finite state')
        require(sha(b/'ordinary.csv')==m['policies']['ordinary']['sha256'],'X58 probability hash');q=checked_probs(b/'ordinary.csv',va.id,va)
        from sklearn.metrics import f1_score
        value=f1_score(va.label,q.argmax(1),average='weighted');require(np.isclose(value,m['history_score_verified']),'X58 score')
        out[str(f)]=dict(checkpoint_sha256=m['checkpoint_sha256'],source_hashes=m['source_hashes'],fold_f1=value,train_folds=c['train_folds'],train_count=len(tr),eval_count=len(va),limitation='training memberships reconstructed from fixed native selection source and counts; legacy checkpoint has no embedded config or training ID list, verified separate config and history')
    return out
def main():
    torch.set_num_threads(2);d=clean().query('fold != 0').reset_index(drop=True)
    h43,hprov=hp_audit(d)
    hp=checked_probs(W/'oof_v1/hp2.csv',d.id,d);de=checked_probs(W/'oof_v1/dell.csv',d.id,d);phy=checked_probs(W/'oof_v1/physical.csv',d.id,d)
    probs=dict(hp42=hp,hp43=h43,hp2seed=(hp+h43)/2,dell=de,physical=phy)
    arms={n:{n:1.} for n in probs};arms.update(hp42_dell70={'hp42':.7,'dell':.3},hp2seed_dell70={'hp2seed':.7,'dell':.3},hp2seed_dell_physical80={'hp2seed':.8,'dell':.1,'physical':.1})
    if not (G/'hp_incremental_oof').exists():evaluate(G/'hp_incremental_oof',d,probs,arms,'hp42',reps=2000)
    xp=x58_audit(d)
    write_json(G/'incremental_model_provenance.json',dict(hp_seed43=hprov,x58_completed_folds=xp,scope='HP seed43 full development; X58 folds1,2,4 only; no partial pooled score'))
    print('X58 complete folds',[(k,v['fold_f1']) for k,v in xp.items()])
if __name__=='__main__':main()
