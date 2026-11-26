"""Development-only audit, paired group bootstrap and adaptive selection for Wave 2."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="4"
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from hp_wave2 import W2, dev, atomic_json
from hp_foundation import OUT, ROOT, CLASSES, sha
from hp_wave1_summary import grouped_ci

def group_counts(frame,groups):
    unique,g=np.unique(groups,return_inverse=True)
    c=np.zeros((len(unique),10,10),dtype=np.int32)
    np.add.at(c,(g,frame.label.to_numpy(),frame.prediction.to_numpy()),1)
    return c
def confusion_f1(c):
    t=c.sum(1); denom=t+c.sum(0)
    return float((np.divide(2*np.diag(c),denom,out=np.zeros(10),where=denom!=0)*t).sum()/t.sum())
def paired(candidate,reference,manifest,seed=42,reps=2000):
    a=candidate.set_index("id").sort_index().reset_index(); b=reference.set_index("id").sort_index().reset_index()
    assert a.id.equals(b.id) and a.label.equals(b.label)
    g=manifest.loc[a.id,"group"].to_numpy()
    ca=group_counts(a,g); cb=group_counts(b,g); rng=np.random.default_rng(seed)
    diffs=[]
    for _ in range(reps):
        ix=rng.integers(len(ca),size=len(ca))
        diffs.append(confusion_f1(ca[ix].sum(0))-confusion_f1(cb[ix].sum(0)))
    return dict(delta=confusion_f1(ca.sum(0))-confusion_f1(cb.sum(0)),ci95=np.quantile(diffs,[.025,.975]).tolist(),n_images=len(a),n_groups=len(ca),reps=reps)
def checked(path,manifest,fold):
    p=pd.read_csv(path); assert p.id.is_unique and set(p.id)==set(manifest.index[manifest.fold.eq(fold)])
    assert np.array_equal(p.label,manifest.loc[p.id,"label"])
    probs=p[[f"p{k}" for k in CLASSES]].to_numpy()
    assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1,atol=1e-5) and np.array_equal(probs.argmax(1),p.prediction)
    return p
def summarize():
    manifest=dev().set_index("id"); rows=[]; predictions={}
    for stage in ("rotation","finetune","preprocess"):
        for path in sorted((W2/stage).glob("*/metrics.json")):
            m=json.loads(path.read_text()); f=m["fold"]; assert f in (1,2,3,4)
            p=checked(path.parent/"predictions.csv",manifest,f)
            score=f1_score(p.label,p.prediction,average="weighted",labels=CLASSES)
            assert abs(score-m["weighted_f1"])<1e-8
            key=(m["experiment"],m.get("backbone","base"),m.get("pooling",m.get("representation")),m.get("seed",42))
            predictions.setdefault(key,[]).append(p)
            rows.append(dict(stage=stage,experiment=key[0],backbone=key[1],pooling=key[2],seed=key[3],fold=f,trainable_blocks=m.get("trainable_blocks",0),weighted_f1=score,macro_f1=m["macro_f1"],parameters=m["trainable_parameters"],seconds=m["seconds"],peak_vram_mib=m.get("peak_vram_mib"),best_epoch=m.get("best_epoch"),class0=m["per_class"]["0"]["f1-score"],class4=m["per_class"]["4"]["f1-score"],class5=m["per_class"]["5"]["f1-score"],class6=m["per_class"]["6"]["f1-score"],class7=m["per_class"]["7"]["f1-score"]))
    if not rows: print("No completed full development runs yet"); return
    table=pd.DataFrame(rows); table.to_csv(W2/"completed_runs.csv",index=False)
    full=[]; oof={}
    for key,pp in predictions.items():
        g=table[(table.experiment==key[0])&(table.backbone==key[1])&(table.pooling==key[2])&(table.seed==key[3])]
        if set(g.fold)!={1,2,3,4}: continue
        p=pd.concat(pp).sort_values("id"); assert p.id.is_unique and len(p)==2382
        ci=grouped_ci(p,manifest.loc[p.id,"group"].to_numpy())
        full.append(dict(experiment=key[0],backbone=key[1],pooling=key[2],seed=key[3],mean_weighted_f1=g.weighted_f1.mean(),fold_sd=g.weighted_f1.std(),mean_macro_f1=g.macro_f1.mean(),pooled_oof_weighted_f1=f1_score(p.label,p.prediction,average="weighted",labels=CLASSES),pooled_oof_macro_f1=f1_score(p.label,p.prediction,average="macro",labels=CLASSES),ci_low=ci[0],ci_high=ci[1],seconds=g.seconds.sum()))
        oof[key]=p; p.to_csv(W2/f"oof_{key[0]}_{key[1]}_{key[2]}_seed{key[3]}.csv",index=False)
    if full: pd.DataFrame(full).sort_values("mean_weighted_f1",ascending=False).to_csv(W2/"development_cv.csv",index=False)
    ref=next((p for key,p in oof.items() if key[0]=="HP-W2-001"),None)
    if ref is not None:
        checks=[]
        for key,p in oof.items():
            if key[0]=="HP-W2-001": continue
            checks.append(dict(experiment=key[0],backbone=key[1],pooling=key[2],seed=key[3],reference="HP-W2-001",**paired(p,ref,manifest)))
        # Matched head-only comparison, when both candidates have full CV.
        for key,p in oof.items():
            if key[0] not in ("HP-W2-014","HP-W2-015","HP-W2-011","HP-W2-012"): continue
            control_id={"HP-W2-014":"HP-W2-013c","HP-W2-015":"HP-W2-013","HP-W2-011":"HP-W2-010c","HP-W2-012":"HP-W2-010"}[key[0]]
            other=next((r for k,r in oof.items() if k[0]==control_id and k[1:]==key[1:]),None)
            if other is not None: checks.append(dict(experiment=key[0],backbone=key[1],pooling=key[2],seed=key[3],reference=control_id,**paired(p,other,manifest)))
        atomic_json(W2/"paired_comparisons.json",checks)
    print(table.to_string(index=False),flush=True)
    if full: print(pd.DataFrame(full).sort_values("mean_weighted_f1",ascending=False).to_string(index=False),flush=True)

def refresh_documentation():
    """Refresh only the marked Wave 2 section; Wave 1 bytes are never rewritten semantically."""
    marker=b"<!-- HP-W2-AUTO-RESULTS -->"
    log=ROOT/"src/RESEARCH_LOG_HP.md"
    original=log.read_bytes()
    if marker not in original: return
    prefix=original.split(marker,1)[0]
    parts=["<!-- HP-W2-AUTO-RESULTS -->", "", "### Wave 2 measured results (generated snapshot)", "", "Only completed development fits appear below; ongoing work is not counted as a completed result.", ""]
    table=W2/"completed_runs.csv"
    if table.exists():
        t=pd.read_csv(table)
        cols=["experiment","backbone","pooling","fold","trainable_blocks","weighted_f1","macro_f1","parameters","seconds","peak_vram_mib","best_epoch"]
        parts += ["\x60\x60\x60", t[cols].round(4).to_string(index=False), "\x60\x60\x60", ""]
    cv=W2/"development_cv.csv"
    if cv.exists():
        parts += ["Four-fold development CV (fold mean and pooled OOF are distinct):", "\x60\x60\x60", pd.read_csv(cv).round(4).to_string(index=False), "\x60\x60\x60", ""]
    paired_path=W2/"paired_comparisons.json"
    if paired_path.exists():
        parts += ["Paired group-bootstrap comparisons:", "\x60\x60\x60", json.dumps(json.loads(paired_path.read_text()),indent=2), "\x60\x60\x60", ""]
    state=W2/"pipeline_status.json"
    if state.exists(): parts += ["Pipeline snapshot: "+json.dumps(json.loads(state.read_text())), ""]
    temp=log.with_suffix(".md.tmp"); temp.write_bytes(prefix+"\n".join(parts).encode());temp.replace(log)
    nb=ROOT/"src/hp_02_foundation_model_wave2.ipynb"
    if nb.exists():
        import nbformat
        from nbclient import NotebookClient
        n=nbformat.read(nb,as_version=4)
        NotebookClient(n,timeout=600,kernel_name="python3",resources={"metadata":{"path":str(ROOT)}}).execute()
        nbformat.validate(n); tmp=nb.with_suffix(".ipynb.tmp");nbformat.write(n,tmp);tmp.replace(nb)
        print("Wave 2 notebook refreshed",flush=True)

if __name__=="__main__":
    summarize()
    refresh_documentation()
