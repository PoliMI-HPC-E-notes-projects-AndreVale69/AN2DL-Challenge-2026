"""Consolidate measured HP wave-1 results; no training or outer-fold tuning here."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from hp_foundation import OUT, rows, sha, CLASSES, dump

def grouped_ci(frame, groups, seed=42, n=2000):
    """Resample independent galaxy groups, keeping all examples in a sampled group."""
    ids, inverse=np.unique(groups,return_inverse=True)
    y=frame.label.to_numpy(); p=frame.prediction.to_numpy()
    # Each group contributes a 10x10 confusion matrix; group resampling is equivalent
    # to resampling the original examples with replacement by group.
    cm=np.zeros((len(ids),10,10),dtype=np.int32)
    np.add.at(cm,(inverse,y,p),1)
    rng=np.random.default_rng(seed); vals=[]
    for _ in range(n):
        c=cm[rng.integers(len(ids),size=len(ids))].sum(0)
        support=c.sum(1); denom=support+c.sum(0)
        scores=np.divide(2*np.diag(c),denom,out=np.zeros(10),where=denom!=0)
        vals.append((scores*support).sum()/support.sum())
    return np.quantile(vals,[.025,.975]).tolist()

def summarize():
    data=[]; manifest=rows().set_index("id")
    for file in sorted(OUT.glob("HP-*/metrics.json")):
        m=json.loads(file.read_text())
        if m.get("fold") not in (1,2,3,4): continue
        p=pd.read_csv(file.parent/"predictions.csv")
        assert p.id.is_unique and set(p.id)==set(manifest.index[manifest.fold.eq(m["fold"])])
        assert np.array_equal(p.label.to_numpy(),manifest.loc[p.id,"label"].to_numpy())
        prob=p[[f"p{i}" for i in CLASSES]].to_numpy()
        assert np.allclose(prob.sum(1),1) and np.array_equal(prob.argmax(1),p.prediction)
        assert np.isclose(f1_score(p.label,p.prediction,average="weighted"),m["weighted_f1"])
        data.append(dict(experiment=m["experiment"],backbone=m["backbone"],rep=m["rep"],classifier=m["classifier"],fold=m["fold"],seed=m["seed"],trainable_parameters=m["trainable_parameters"],weighted_f1=m["weighted_f1"],macro_f1=m["macro_f1"],accuracy=m["accuracy"],seconds=m["seconds"],peak_vram_mib=m["peak_vram_mib"],cache_seconds=m["cache"]["seconds"],cache_peak_vram_mib=m["cache"]["peak_vram_mib"],file=str(file.parent)))
    df=pd.DataFrame(data)
    df.to_csv(OUT/"wave1_all_runs.csv",index=False)
    summary=[]
    for keys,g in df.groupby(["experiment","backbone","rep","classifier","seed"]):
        if set(g.fold)!={1,2,3,4}: continue
        p=pd.concat([pd.read_csv(Path(f)/"predictions.csv") for f in g.file]).sort_values("id")
        assert p.id.is_unique and len(p)==2382
        ci=grouped_ci(p,manifest.loc[p.id,"group"].to_numpy())
        summary.append(dict(zip(["experiment","backbone","rep","classifier","seed"],keys),mean_weighted_f1=g.weighted_f1.mean(),std_weighted_f1=g.weighted_f1.std(),mean_macro_f1=g.macro_f1.mean(),pooled_oof_weighted_f1=f1_score(p.label,p.prediction,average="weighted"),pooled_oof_macro_f1=f1_score(p.label,p.prediction,average="macro",labels=CLASSES),ci_low=ci[0],ci_high=ci[1],seconds=g.seconds.sum()))
        p.to_csv(OUT/f"oof_{keys[0]}_{keys[1]}_seed{keys[-1]}.csv",index=False)
    cv=pd.DataFrame(summary).sort_values("mean_weighted_f1",ascending=False)
    cv.to_csv(OUT/"wave1_development_cv.csv",index=False)
    print(cv.to_string(index=False),flush=True)
    return df,cv

if __name__=="__main__": summarize()
