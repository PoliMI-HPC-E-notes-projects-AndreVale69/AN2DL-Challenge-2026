"""Independent fixed-protocol HP frozen C4 logistic reconstruction.
Not a substitute for absent original HP training manifest/checkpoint.
"""
import time,json
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from dell_wave3_ensemble import W,HP,ref,align,sha,score,save,write
def main():
    p=W/'hp_c4_source_matched_reconstruction';p.mkdir(exist_ok=False);d=ref();t=time.perf_counter()
    cache=HP/'prefix_base_224_c4/rotation_embeddings.npz';md=json.loads((cache.parent/'metadata.json').read_text());assert sha(cache)==md['compact_sha256']
    with np.load(cache,allow_pickle=False) as z:
        ix=pd.Index(z['ids']).get_indexer(d.id);assert (ix>=0).all()
        for k,c in [('labels','label'),('fold','fold'),('groups','group')]:assert np.array_equal(z[k][ix],d[c])
        X=z['radial_views'][ix]
    y=d.label.to_numpy();pr=np.zeros((len(d),10));reference=align(pd.read_csv(HP/'oof_HP-W2-004_base_radial_views_seed42.csv'),d);rows=[]
    for f in (1,2,3,4):
        tr=d.fold!=f;va=~tr;x=X[tr].reshape(-1,2304); yy=np.repeat(y[tr],4)
        scaler=StandardScaler().fit(x);clf=LogisticRegression(C=1.,solver='lbfgs',max_iter=2000,random_state=42)
        clf.fit(scaler.transform(x),yy);assert np.array_equal(clf.classes_,np.arange(10))
        q=clf.predict_proba(scaler.transform(X[va].reshape(-1,2304))).reshape(-1,4,10).mean(1);pr[va]=q
        r=dict(fold=f,**score(y[va],q),mean_abs_delta=float(np.mean(np.abs(q-reference[va]))),max_abs_delta=float(np.max(np.abs(q-reference[va]))),agreement=float(np.mean(q.argmax(1)==reference[va].argmax(1))));rows.append(r);print(r,flush=True)
        d[tr].to_csv(p/f'fold{f}_train_ids.csv',index=False);np.savez(p/f'fold{f}_head.npz',mean=scaler.mean_,scale=scaler.scale_,coef=clf.coef_,intercept=clf.intercept_,classes=clf.classes_)
    save(p/'oof.csv',d,pr);pd.DataFrame(rows).to_csv(p/'fold_metrics.csv',index=False)
    res=dict(**score(y,pr),mean_abs_delta=float(np.mean(np.abs(pr-reference))),max_abs_delta=float(np.max(np.abs(pr-reference))),agreement=float(np.mean(pr.argmax(1)==reference.argmax(1))),seconds=time.perf_counter()-t,cache_sha256=sha(cache),method='independent train-fold standard scaler + L2 logistic C1 on all 4 views, average held-out probabilities; matches received HP source float32 input and max_iter=2000; cross-environment solver differences possible')
    write(p/'metrics.json',res);print(res,flush=True)
if __name__=='__main__':main()
