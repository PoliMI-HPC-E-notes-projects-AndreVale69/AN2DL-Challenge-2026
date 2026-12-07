"""A single locked outer assessment, only after development selection.
The selected head is refit on folds 1–3, matching the original CNN training set.
No outer scores are produced for alternate configurations.
"""
import argparse,json,time
import numpy as np
import pandas as pd
import torch,joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from hp_foundation import OUT, rows, sha, dump, metrics, torch_probe, CLASSES
from hp_wave1_summary import grouped_ci

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--kind",choices=["small","base"],required=True)
    p.add_argument("--rep",choices=["cls","cls_mean","radial"],required=True)
    p.add_argument("--classifier",choices=["logreg","mlp","svm"],required=True)
    a=p.parse_args()
    out=OUT/"HP-W1_locked_outer_single_seed42"
    assert not out.exists(), "Outer assessment already locked; do not rerun or select another candidate."
    cv=OUT/"wave1_development_cv.csv"
    cache=OUT/f"cache_{a.kind}_224_1view"
    meta=json.loads((cache/"metadata.json").read_text())
    assert sha(cache/"embeddings.npz")==meta["embedding_sha256"]
    selection=dict(kind=a.kind,rep=a.rep,classifier=a.classifier,seed=42,train_folds=[1,2,3],outer_fold=0,selection_evidence_sha256=sha(cv),protocol="Choose architecture and head by development CV; refit fixed configuration using original CNN training folds, one outer evaluation, no TTA or test inference.")
    dump(out/"locked_selection.json",selection)
    z=np.load(cache/"embeddings.npz",allow_pickle=False); df=rows()
    assert np.array_equal(z["ids"],df.id.to_numpy(dtype=str))
    y=z["labels"]; fold=z["fold"]; tr=np.isin(fold,[1,2,3]); va=fold==0
    assert tr.sum()==1779 and va.sum()==603
    assert not set(z["groups"][tr])&set(z["groups"][va])
    x=np.concatenate([z["cls"],z["mean"]],1) if a.rep=="cls_mean" else z[a.rep]
    t=time.perf_counter()
    if a.classifier=="mlp":
        probs,obj,n,hist=torch_probe(x[tr],y[tr],x[va],y[va],"mlp",42)
        torch.save(obj,out/"classifier.pt")
    else:
        head=LogisticRegression(C=1,max_iter=2000,random_state=42) if a.classifier=="logreg" else SVC(C=3,probability=True,random_state=42)
        clf=make_pipeline(StandardScaler(),head)
        clf.fit(x[tr],y[tr]); assert list(clf.classes_)==CLASSES
        probs=clf.predict_proba(x[va]); joblib.dump(clf,out/"classifier.joblib")
        n=int(head.coef_.size+head.intercept_.size) if a.classifier=="logreg" else None
        hist=[]
    frame=pd.DataFrame(dict(id=z["ids"][va],label=y[va],prediction=probs.argmax(1),**{f"p{i}":probs[:,i] for i in CLASSES}))
    frame.to_csv(out/"predictions.csv",index=False)
    m=dict(**selection,backbone=meta["model"],trainable_parameters=n,backbone_parameters=meta["parameters"],train_count=int(tr.sum()),val_count=int(va.sum()),seconds=time.perf_counter()-t,peak_vram_mib=0,cache=meta,classes=CLASSES,history=hist,**metrics(y[va],probs),weighted_f1_ci95=grouped_ci(frame,z["groups"][va]))
    dump(out/"metrics.json",m); print({k:m[k] for k in ["kind","rep","classifier","weighted_f1","macro_f1","accuracy","weighted_f1_ci95","seconds"]},flush=True)
if __name__=="__main__":main()
