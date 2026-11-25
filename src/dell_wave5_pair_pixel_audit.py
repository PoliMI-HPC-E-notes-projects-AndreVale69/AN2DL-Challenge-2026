"""Recompute the Opus pair scores directly from eligible development PNGs only.
No full-dataset scan or v2 fold reassignment. Scores use the T07 convention.
"""
import time,json
from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from dell_wave4_contract import ROOT,sha,require,write_json
O=ROOT/'outputs/runs/dell/wave5'
def dih(a,t):
    a=np.rot90(a,t%4);return a[:,::-1] if t>=4 else a
def norm(a):
    x=a-a.mean();return x/max(np.linalg.norm(x),1e-6)
def fields(id):
    with Image.open(ROOT/'data/train'/f'{id}.png') as im:
        g=np.asarray(im.convert('RGB'),np.float32).mean(2)
    require(g.shape==(256,256),'raw shape')
    ring=np.concatenate([g[:8].ravel(),g[-8:].ravel(),g[:,:8].ravel(),g[:,-8:].ravel()])
    th=np.arcsinh((g-np.median(ring))/(ring.std()+1e-3)).reshape(32,8,32,8).mean((1,3))
    band=gaussian_filter(g,1.5)-gaussian_filter(g,6)
    return g,norm(th),norm(band)
def main():
    p=pd.read_csv(O/'pairs_v1.csv');r=json.loads((O/'pair_manifest_report.json').read_text())
    require(sha(O/'pairs_v1.csv')==r['pairs_sha256'] and p.fold.isin([1,2,3,4]).all(),'pair provenance')
    t=time.perf_counter();records=[]
    for row in p.itertuples():
        # Reproduce lexicographic source order in T07, not a presumed grey/clean order.
        a,b=sorted((row.clean_id,row.grey_id));g,x,u=fields(a);h,y,v=fields(b)
        s1=max(float((x*dih(y,k)).sum()) for k in range(8))
        vs=[float((u*dih(v,k)).sum()) for k in range(8)];k=int(np.argmax(vs));s2=vs[k]
        a=g.ravel();b=dih(h,k).ravel().copy()
        if np.median(a)<np.median(b):a,b=b,a
        mat=np.stack([b,np.ones_like(b)],1);coef,*_=np.linalg.lstsq(mat,a,rcond=None);res=a-mat@coef;ok=(a<250)&(a>0)
        r2=float(1-res[ok].var()/a[ok].var());require(s1>=.95 and s2>.6,'pixel audit failure '+row.relationship_id)
        records.append(dict(relationship_id=row.relationship_id,clean_id=row.clean_id,grey_id=row.grey_id,fold=row.fold,new_vs_v1=row.new_vs_v1,geometry=s1,dog_band=s2,affine_r2=r2,geometry_delta=abs(s1-row.geometry_similarity),band_delta=abs(s2-row.dog_band_similarity),r2_delta=abs(r2-row.photometric_similarity),best_d4=k,review_best_d4=row.best_d4))
    q=pd.DataFrame(records);require(q[['geometry_delta','band_delta','r2_delta']].to_numpy().max()<2e-4,'review score mismatch')
    q.to_csv(O/'pair_pixel_audit.csv',index=False)
    report=dict(rows=len(q),new_rows=int(q.new_vs_v1.sum()),all_pass=True,seconds=time.perf_counter()-t,geometry_min=float(q.geometry.min()),band_min=float(q.dog_band.min()),affine_r2_min=float(q.affine_r2.min()),max_score_deltas=q[['geometry_delta','band_delta','r2_delta']].max().to_dict(),best_d4_agreement=int((q.best_d4==q.review_best_d4).sum()),audit_sha256=sha(O/'pair_pixel_audit.csv'))
    write_json(O/'pair_pixel_audit_report.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
