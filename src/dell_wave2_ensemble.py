"""Fixed equal-weight OOF ensembles; no fitted weights or fold 0."""
import json,time,hashlib
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import f1_score,accuracy_score,classification_report,confusion_matrix
ROOT=Path(__file__).resolve().parents[1]; W=ROOT/'outputs/runs/dell/wave2'; F=W/'frozen_cross_backbone_oof'; O=W/'fixed_ensemble_oof'
def sha(p): return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
    O.mkdir(exist_ok=False); names=['dino_radial','efficientnet','physical','convnext','dino_radial_efficientnet_physical']
    cols=[f'p{k}' for k in range(10)]; data={}; probs={}; t=time.perf_counter()
    for n in names:
        p=F/n/'oof.csv'; d=pd.read_csv(p).sort_values('id').reset_index(drop=True)
        assert len(d)==2382 and d.id.is_unique and set(d.fold)=={1,2,3,4}
        if data: assert d[['id','label','fold','group']].equals(next(iter(data.values()))[['id','label','fold','group']])
        data[n]=d; probs[n]=d[cols].to_numpy();assert np.allclose(probs[n].sum(1),1)
    d=data[names[0]];y=d.label.to_numpy();g=d.group.to_numpy()
    arms={'dino_eff_equal':['dino_radial','efficientnet'],'dino_eff_physical_equal':['dino_radial','efficientnet','physical'],'dino_eff_convnext_equal':['dino_radial','efficientnet','convnext']}
    predictions={}; rows=[]; cls={}
    for k,ns in arms.items():
        p=np.mean([probs[n] for n in ns],axis=0); pred=p.argmax(1); predictions[k]=pred
        q=d[['id','label','group','fold']].copy();q['pred']=pred
        for j,col in enumerate(cols):q[col]=p[:,j]
        q.to_csv(O/f'{k}_oof.csv',index=False)
        fr=[f1_score(y[d.fold==f],pred[d.fold==f],average='weighted',zero_division=0) for f in (1,2,3,4)]
        rows.append(dict(ensemble=k,weighted_f1=f1_score(y,pred,average='weighted'),macro_f1=f1_score(y,pred,average='macro'),accuracy=accuracy_score(y,pred),mean_fold_f1=np.mean(fr),std_fold_f1=np.std(fr)))
        cls[k]=dict(classification_report=classification_report(y,pred,output_dict=True,zero_division=0),confusion=confusion_matrix(y,pred).tolist(),fold_scores=fr)
    base=probs['dino_radial'].argmax(1); eff=probs['efficientnet'].argmax(1); fusion=probs['dino_radial_efficientnet_physical'].argmax(1)
    rng=np.random.default_rng(42); gg=np.unique(g); idx=[np.flatnonzero(g==q) for q in gg]; differences={k:[] for k in [*predictions,'triple_concat_vs_dino']}
    for _ in range(500):
        ii=np.concatenate([idx[j] for j in rng.integers(0,len(idx),len(idx))]); b=f1_score(y[ii],base[ii],average='weighted',zero_division=0)
        for k,pred in {**predictions,'triple_concat_vs_dino':fusion}.items():differences[k].append(f1_score(y[ii],pred[ii],average='weighted',zero_division=0)-b)
    ci={k:dict(low=float(np.quantile(v,.025)),high=float(np.quantile(v,.975))) for k,v in differences.items()}
    e1=base!=y;e2=eff!=y
    complement=dict(disagreement=float(np.mean(base!=eff)),both_wrong=int(np.sum(e1&e2)),dino_wrong_eff_correct=int(np.sum(e1&~e2)),eff_wrong_dino_correct=int(np.sum(e2&~e1)),error_corr=float(np.corrcoef(e1,e2)[0,1]),by_class={str(c):dict(dino_wrong_eff_correct=int(np.sum((y==c)&e1&~e2)),eff_wrong_dino_correct=int(np.sum((y==c)&e2&~e1))) for c in range(10)})
    pd.DataFrame(rows).to_csv(O/'summary.csv',index=False);(O/'metrics.json').write_text(json.dumps(cls,indent=2));(O/'bootstrap.json').write_text(json.dumps(ci,indent=2));(O/'complementarity.json').write_text(json.dumps(complement,indent=2))
    (O/'config.json').write_text(json.dumps(dict(seed=42,method='fixed equal probability mean; no fitting',sources={n:sha(F/n/'oof.csv') for n in names},class_order=list(range(10)),runtime=time.perf_counter()-t),indent=2))
    print(pd.DataFrame(rows).to_string(index=False),ci,complement,sep='\n')
if __name__=='__main__':main()
