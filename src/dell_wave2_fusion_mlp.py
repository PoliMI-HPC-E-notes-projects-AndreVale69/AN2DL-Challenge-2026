"""Wave 2 matched four-fold fixed frozen CNN/DINOv2 fusion logistic probes.
No outer-fold predictions or tuning. Reuse HP caches; no image extraction.
Run from repository root with uv run --locked --no-sync python src/dell_hp_fusion_screen.py.
"""
import hashlib, json, time, platform, resource
from pathlib import Path
import numpy as np
import torch
from torch import nn
import math
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/runs/dell/wave2/frozen_cross_backbone_mlp_oof'
HP=ROOT/'outputs/runs/hp/received_wave1_20261125'
CLASSES=np.arange(10)
SPLIT_HASH='bad273c3a8f3e6e651359f2450c9636250bc3a6f0c0ec7e555d650e46e63c9db'
MANIFEST_HASH='99caedaf0b40c0588842b82c819d60d6e68b7edadf8b255e5c3b00b7721655b9'
def sha(p):
    return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def scores(y,p):
    return dict(weighted_f1=f1_score(y,p,average='weighted',zero_division=0),macro_f1=f1_score(y,p,labels=CLASSES,average='macro',zero_division=0),accuracy=accuracy_score(y,p))
def main():
    OUT.mkdir(parents=True,exist_ok=False)
    manifest=ROOT/'outputs/manifests/data_manifest_v1.csv'
    split=ROOT/'outputs/splits/split_v1.csv'
    assert sha(manifest)==MANIFEST_HASH and sha(split)==SPLIT_HASH
    m=pd.read_csv(manifest).set_index('id',verify_integrity=True)
    s=pd.read_csv(split).set_index('id',verify_integrity=True).loc[m.index]
    for col in ['fold','group','label','grey']:
        assert np.array_equal(m[col],s[col])
    assert m.groupby('group').fold.nunique().max()==1
    clean=m.loc[~m.grey & ~m.blank & (m.overlay_decision=='clean')]
    dev=clean[clean.fold!=0].sort_index()
    assert len(clean)==2985 and len(dev)==2382
    feat_path=ROOT/'outputs/features/features_v1_plain.csv'
    f=pd.read_csv(feat_path).set_index('id',verify_integrity=True)
    scalar=[c for c in f if not c.startswith(('psd_','hog_'))]
    assert len(scalar)==36
    morph=f.loc[dev.index,scalar].to_numpy(dtype=np.float64)
    assert np.isfinite(morph).all()
    y=dev.label.to_numpy()
    folds=dev.fold.to_numpy()
    groups=dev.group.to_numpy()
    reps={'physical':morph}
    provenance={}
    cache=HP/'cache_base_224_1view'
    md=json.loads((cache/'metadata.json').read_text())
    assert md['split_sha256']==SPLIT_HASH and md['manifest_sha256']==MANIFEST_HASH
    assert sha(cache/'embeddings.npz')==md['embedding_sha256']
    with np.load(cache/'embeddings.npz',allow_pickle=False) as z:
        ids=pd.Index(z['ids'])
        assert ids.is_unique and set(ids)==set(clean.index)
        ix=ids.get_indexer(dev.index); assert (ix>=0).all()
        for key,col in [('labels','label'),('fold','fold'),('groups','group')]:
            assert np.array_equal(z[key][ix],dev[col].to_numpy())
        radial=z['radial'][ix].astype(np.float64)
    provenance['dino_base']=md
    for name,folder in [('efficientnet','DELL-002_direct_efficientnetv2_s_frozen_seed42'),('convnext','DELL-001_direct_convnext_tiny_frozen_seed42')]:
        cache=ROOT/'outputs/runs/dell'/folder
        md=json.loads((cache/'extraction.json').read_text())
        assert sha(cache/'embeddings.npz')==md['embedding_sha256']
        with np.load(cache/'embeddings.npz',allow_pickle=False) as z:
            ids=pd.Index(z['ids']); assert ids.is_unique and set(ids)==set(dev.index)
            ix=ids.get_indexer(dev.index); assert (ix>=0).all()
            for key,col in [('labels','label'),('folds','fold'),('groups','group')]:
                assert np.array_equal(z[key][ix],dev[col].to_numpy())
            reps[name]=z['embeddings'][ix].astype(np.float64)
        provenance[name]=dict(extraction=md,config=json.loads((cache/'config.json').read_text()))
    reps['dino_radial']=radial
    reps['efficientnet_physical']=np.concatenate([reps['efficientnet'],morph],axis=1)
    reps['dino_radial_physical']=np.concatenate([radial,morph],axis=1)
    reps['dino_radial_efficientnet']=np.concatenate([radial,reps['efficientnet']],axis=1)
    reps['dino_radial_efficientnet_physical']=np.concatenate([radial,reps['efficientnet'],morph],axis=1)
    reps['dino_radial_convnext']=np.concatenate([radial,reps['convnext']],axis=1)
    reps['dino_radial_convnext_physical']=np.concatenate([radial,reps['convnext'],morph],axis=1)
    assert all(np.isfinite(x).all() for x in reps.values())
    torch.set_num_threads(2)
    reps={k:reps[k] for k in ('efficientnet','efficientnet_physical','dino_radial','dino_radial_efficientnet','dino_radial_efficientnet_physical')}
    (OUT/'config.json').write_text(json.dumps(dict(seed=42,model='128-unit GELU dropout .3 MLP',epochs=30,batch=64,optimizer='AdamW lr .001 wd .01 warmup cosine',selection='fixed final epoch',standardization='each feature, train fold only',split_sha256=SPLIT_HASH,manifest_sha256=MANIFEST_HASH,features_sha256=sha(feat_path),scalar_columns=scalar,hp=provenance,python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,class_order=CLASSES.tolist(),script_sha256=sha(Path(__file__)),git_commit='8974d6869cd7fb2311c159a487bcf09aaf72e73a',device='CPU',precision='float32'),indent=2))
    rows=[]; predictions={}
    for name,x in reps.items():
        t=time.perf_counter()
        path=OUT/name;path.mkdir()
        prob=np.zeros((len(dev),10)); fr=[]
        for fold in (1,2,3,4):
            tr=folds!=fold; va=~tr
            scaler=StandardScaler().fit(x[tr])
            torch.manual_seed(42); gen=torch.Generator().manual_seed(42)
            trainx=torch.tensor(scaler.transform(x[tr]),dtype=torch.float32); trainy=torch.tensor(y[tr])
            testx=torch.tensor(scaler.transform(x[va]),dtype=torch.float32)
            clf=nn.Sequential(nn.Linear(x.shape[1],128),nn.GELU(),nn.Dropout(.3),nn.Linear(128,10))
            opt=torch.optim.AdamW(clf.parameters(),lr=.001,weight_decay=.01); hist=[]
            for ep in range(1,31):
                clf.train(); factor=min(1.,ep/2)*(.1+.9*(1+math.cos(math.pi*(ep-1)/29))/2); loss_sum=0.
                for g in opt.param_groups:g['lr']=.001*factor
                for ii in torch.randperm(len(trainx),generator=gen).split(64):
                    opt.zero_grad();loss=nn.functional.cross_entropy(clf(trainx[ii]),trainy[ii]);loss.backward();opt.step();loss_sum+=loss.item()*len(ii)
                hist.append(dict(epoch=ep,train_loss=loss_sum/len(trainx)))
            clf.eval()
            with torch.inference_mode():prob[va]=clf(testx).softmax(1).numpy()
            pred=prob[va].argmax(1);fr.append(dict(fold=fold,**scores(y[va],pred)))
            torch.save(dict(head=clf.state_dict(),optimizer=opt.state_dict(),epoch=30),path/f'fold{fold}_checkpoint.pt')
            np.savez(path/f'fold{fold}_scaler.npz',mean=scaler.mean_,scale=scaler.scale_)
            pd.DataFrame(hist).to_csv(path/f'fold{fold}_history.csv',index=False)
        assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1)
        pred=prob.argmax(1); predictions[name]=pred
        result=scores(y,pred)
        pd.DataFrame(fr).to_csv(path/'fold_metrics.csv',index=False)
        pdf=pd.DataFrame(dict(id=dev.index,fold=folds,group=groups,label=y,pred=pred))
        for i in CLASSES: pdf[f'p{i}']=prob[:,i]
        pdf.to_csv(path/'oof.csv',index=False)
        elapsed=time.perf_counter()-t
        row=dict(representation=name,dimensions=x.shape[1],trainable_parameters=128*(x.shape[1]+1)+1290,**result,mean_fold_weighted_f1=np.mean([a['weighted_f1'] for a in fr]),std_fold_weighted_f1=np.std([a['weighted_f1'] for a in fr]),seconds=elapsed,peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        (path/'metrics.json').write_text(json.dumps(dict(**row,classification_report=classification_report(y,pred,labels=CLASSES,output_dict=True,zero_division=0),confusion_matrix=confusion_matrix(y,pred,labels=CLASSES).tolist()),indent=2))
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
        print(name,json.dumps(row),flush=True)
    # Paired group bootstrap of pooled OOF F1; conditional on fitted models, not retraining uncertainty.
    rng=np.random.default_rng(42); unique=np.unique(groups)
    members=[np.flatnonzero(groups==g) for g in unique]
    deltas={k:[] for k in predictions if k.endswith('_physical')}
    for _ in range(500):
        idx=np.concatenate([members[i] for i in rng.integers(0,len(members),len(members))])
        for k in deltas:
            a=f1_score(y[idx],predictions[k][idx],average='weighted',zero_division=0)
            b=f1_score(y[idx],predictions[k.removesuffix('_physical')][idx],average='weighted',zero_division=0)
            deltas[k].append(a-b)
    intervals={k:dict(delta=scores(y,predictions[k])['weighted_f1']-scores(y,predictions[k.removesuffix('_physical')])['weighted_f1'],low=float(np.quantile(v,.025)),high=float(np.quantile(v,.975))) for k,v in deltas.items()}
    (OUT/'paired_group_bootstrap.json').write_text(json.dumps(intervals,indent=2))
    print('paired bootstrap',intervals,flush=True)
if __name__=='__main__': main()
