"""Measure finite-grid deviations of morphology descriptors under exact D4.
Canonical descriptors are used as object-level measurements, not assumed
numerically identical to recomputed descriptors.
"""
import json,time,sys
from pathlib import Path
import pandas as pd,numpy as np
from PIL import Image
from galaxy_features import extract_features
from dell_wave3_ensemble import ROOT,W,ref,sha
def main():
    t=time.perf_counter();d=ref();f=pd.read_csv(ROOT/'outputs/features/features_v1_plain.csv').set_index('id')
    cols=[c for c in f if not c.startswith(('hog_','psd_'))];assert len(cols)==36
    # Training folds only; deterministic stratified-by-class sample.
    tr=d[d.fold!=4];sel=tr.groupby('label',group_keys=False).sample(n=4,random_state=42)
    scale=f.loc[tr.id,cols].std().replace(0,1).to_numpy();rows=[]
    for r in sel.itertuples():
        with Image.open(ROOT/'data/train'/f'{r.id}.png') as im:x=np.array(im.convert('RGB'))
        a=extract_features(x);base=np.array([a[c] for c in cols]);cache=f.loc[r.id,cols].to_numpy(dtype=float)
        for v in range(8):
            z=np.rot90(x[:,::-1] if v>=4 else x,v%4).copy();b=extract_features(z);b=np.array([b[c] for c in cols])
            for j,c in enumerate(cols):rows.append(dict(id=r.id,fold=r.fold,view=v,feature=c,abs_delta=abs(b[j]-base[j]),std_units=abs(b[j]-base[j])/scale[j],identity_cache_delta=abs(base[j]-cache[j])))
    p=W/'descriptor_d4_audit';p.mkdir(exist_ok=False);a=pd.DataFrame(rows);a.to_csv(p/'per_image.csv',index=False)
    s=a[a.view!=0].groupby('feature').agg(median_std=('std_units','median'),p95_std=('std_units',lambda x:np.quantile(x,.95)),max_std=('std_units','max'),max_abs=('abs_delta','max'),identity_cache_delta=('identity_cache_delta','max')).sort_values('p95_std',ascending=False)
    s.to_csv(p/'summary.csv');(p/'config.json').write_text(json.dumps(dict(n=len(sel),seed=42,selection='four per class folds1-3 only',seconds=time.perf_counter()-t,source_features_sha=sha(ROOT/'outputs/features/features_v1_plain.csv'),interpretation='Canonical original-image descriptors remain valid object-level measurements under exact D4. Discrete implementation may differ; do not assume numerical invariance. No brightness/noise transforms in hybrid experiments.'),indent=2));print(s.to_string(),flush=True)
if __name__=='__main__':main()
