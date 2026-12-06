from itertools import combinations
from shared import *
p=core(); anchor=.6*p['H']+.2*p['X']+.2*p['D']
rows=[]
for size in [1,2,3]:
    for seeds in combinations([42,43,44],size):
        a=np.mean([p['D'+str(seed)] for seed in seeds],axis=0)
        q=.6*p['H']+.2*p['X']+.2*a
        for f in range(5):
            ix=(fold==f) if f else np.ones(len(y),bool)
            stats=metric(y[ix],q[ix])
            rows.append(dict(seeds='/'.join(map(str,seeds)),scope=f or 'pooled',dell_f1=f1_score(y[ix],a[ix].argmax(1),average='weighted'),blend_f1=stats['weighted'],blend_nll=stats['nll'],changed_vs_three=(q[ix].argmax(1)!=anchor[ix].argmax(1)).sum(),class0_f1=f1_score(y[ix]==0,q[ix].argmax(1)==0)))
save('dell_seed_cost',rows)
