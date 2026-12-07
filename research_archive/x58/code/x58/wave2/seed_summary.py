"""Fold-4 seed stability and equal-weight probability ensemble; never pooled OOF."""
import sys,json
import numpy as np
import pandas as pd
from export_fixed import train,W2
from aggregate import bootstrap
arch=sys.argv[1]
if arch=='shared':
    paths=[W2/'fold4'/'X58-010_shared_c4_128_seed42']+[W2/'fixed'/f'shared_fold4_seed{s}' for s in (43,44)]
else:
    assert arch=='small_shared'
    paths=[W2/'fixed'/f'small_shared_fold4_seed{s}' for s in (42,43,44)]
a=[]; meta=[]
for seed,d in zip((42,43,44),paths):
    m=json.loads((d/'metadata.json').read_text()); assert m['config']['seed']==seed and m['config']['inner']==4 and m['checkpoint_epoch']==80
    p=d/'ordinary.csv'; assert train.digest(p)==m['policies']['ordinary']['sha256']
    a.append(pd.read_csv(p).sort_values('id').reset_index(drop=True)); meta.append(m)
for f in a[1:]: assert f[['id','label','fold','group']].equals(a[0][['id','label','fold','group']])
cols=[f'p{i}' for i in range(10)]; prob=np.stack([f[cols].to_numpy() for f in a]); pred=prob.argmax(2)
frame=a[0].copy(); frame[cols]=prob.mean(0); y=frame.label.to_numpy()
scores=[m['policies']['ordinary']['metrics']['weighted_f1'] for m in meta]
d=W2/'seeds'/arch; d.mkdir(parents=True,exist_ok=True); file=d/'ensemble_fold4.csv'; frame.to_csv(file,index=False)
out=dict(scope='fold4 only, not OOF',architecture=arch,seeds=[42,43,44],individual_f1=scores,mean=float(np.mean(scores)),std=float(np.std(scores,ddof=1)),argmax_agreement={f'{i+42}-{j+42}':float((pred[i]==pred[j]).mean()) for i in range(3) for j in range(i+1,3)},ensemble=train.metrics(y,prob.mean(0)),ensemble_group_bootstrap_ci95=np.quantile(bootstrap(frame),[.025,.975]).tolist(),sha256=train.digest(file),fold_metadata=meta)
train.dump(d/'metadata.json',out); print('SEED SUMMARY',arch,scores,out['ensemble']['weighted_f1'],flush=True)
