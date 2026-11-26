"""Exploratory paired group-bootstrap comparisons on the recovered fold-4 exports."""
import json
import numpy as np
import pandas as pd
from aggregate import bootstrap
from export_fixed import train,W2
rows=train.selection(4)[1][['id','label','fold','group']].sort_values('id').reset_index(drop=True)
samples={}; results={}
for d in sorted((W2/'fold4').iterdir()):
    m=json.loads((d/'metadata.json').read_text())
    for policy,meta in m['policies'].items():
        p=d/f'{policy}.csv'; assert train.digest(p)==meta['sha256']
        a=pd.read_csv(p).sort_values('id').reset_index(drop=True)
        assert a[['id','label','fold','group']].equals(rows)
        key=m['config']['arch']+':'+policy
        samples[key]=bootstrap(a)
        results[key]={'f1':meta['metrics']['weighted_f1'],'ci95':np.quantile(samples[key],[.025,.975]).tolist()}
ref='multiview:ordinary'
pairs={k:{'delta':results[ref]['f1']-v['f1'],'ci95':np.quantile(samples[ref]-samples[k],[.025,.975]).tolist()} for k,v in results.items() if k!=ref}
# Verify reflection-only and full D4 probabilities, not just their scores.
d=W2/'fold4'/'X58-010_shared_c4_128_seed42'
a=pd.read_csv(d/'reflection_prob.csv'); b=pd.read_csv(d/'d4.csv')
assert a.id.equals(b.id)
diff=float(np.max(np.abs(a[[f'p{i}' for i in range(10)]].to_numpy()-b[[f'p{i}' for i in range(10)]].to_numpy())))
out={'scope':'fold 4 only; exploratory since architecture selected on fold 4','n':len(rows),'groups':rows.group.nunique(),'bootstrap_draws':2000,'results':results,'paired_shared_minus_other':pairs,'reflection_full_d4_max_probability_difference':diff}
train.dump(W2/'fold4_bootstrap.json',out)
print(json.dumps({'groups':out['groups'],'shared':results[ref],'paired_baseline':pairs['baseline:ordinary'],'paired_baseline_d4':pairs['baseline:d4'],'paired_matched':pairs['c4_matched:ordinary'],'paired_reflection':pairs['multiview:reflection_prob'],'reflection_full_d4_max_probability_difference':diff},indent=2))
