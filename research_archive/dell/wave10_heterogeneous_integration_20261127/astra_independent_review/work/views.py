from shared import *
from scipy.special import softmax,xlogy
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
p=core()
paths=[(HP/'train'/name/f'fold{f}',f) for name in ['hp4_control','hp4_cls_radial','six_block'] for f in range(1,5)]
paths += [(X/'wave4_baseline'/f'baseline_seed43_fold{f}',f) for f in range(1,5)]
paths += [(X/'runs'/f'{name}_seed43_fold4',4) for name in ['perm','permblur','mild']]
audit=[]
for folder,f in paths:
    for fname,sub in [('training_membership.csv',m[m.fold!=f]),('evaluation_membership.csv',m[m.fold==f])]:
        path=folder/fname
        a=pd.read_csv(path).set_index('id',verify_integrity=True)
        assert set(a.index)==set(sub.index)
        a=a.loc[sub.index]
        assert np.array_equal(a.get('safety_guard',a.group),sub.group) and np.array_equal(a[['fold','label']],sub[['fold','label']])
        audit.append(dict(path=str(path.relative_to(I)),n=len(sub),sha256=sha(path)))
logits=np.zeros((len(m),4,10))
for f in range(1,5):
    path=HP/'train/six_block'/f'fold{f}/view_logits.npz'
    with np.load(path) as data:
        ids=data['ids'];assert set(ids)==set(m.index[fold==f]) and len(set(ids))==len(ids)
        assert np.array_equal(data['rotation_degrees'],[0,90,180,270]) and np.array_equal(data['class_order'],range(10))
        logits[m.index.get_indexer(ids)]=data['logits']
    audit.append(dict(path=str(path.relative_to(I)),n=len(ids),sha256=sha(path)))
save('membership_view_audit',audit)
a=softmax(logits,axis=2);arith=a.mean(1);geom=softmax(logits.mean(1),axis=1)
js=xlogy(a,a/arith[:,None,:]).sum(2).mean(1)
views=a.argmax(2)
votes=np.array([len(set(v)) for v in views])
fixed=.6*p['H']+.2*p['D']+.2*p['X']
summary=[]
for name,q in [('identity',a[:,0]),('arithmetic',arith),('geometric',geom),('fixed_arithmetic',.6*arith+.2*p['D']+.2*p['X']),('fixed_geometric',.6*geom+.2*p['D']+.2*p['X'])]:
    summary.append(dict(rule=name,**metric(y,q),max_abs_vs_hp=np.max(abs(q-p['H'])),changed_vs_hp=(q.argmax(1)!=p['H'].argmax(1)).sum()))
assert min(row['max_abs_vs_hp'] for row in summary)<1e-5
save('hp_view_metrics',summary)
diag=pd.read_csv(W/'row_diagnostics.csv').set_index('id').loc[m.index];wrong=diag.H!=y
base=np.column_stack([pd.get_dummies(diag.H).astype(float),diag.H_margin,diag.H_conf])
extra=np.column_stack([diag.H==diag.X,diag.H==diag.D,diag.X==diag.D,diag.H==diag.R,diag.D_conf,diag.X_conf])
res=[]
for name,x in [('confidence',base),('with_views',np.c_[base,js,votes]),('with_architectures',np.c_[base,extra]),('with_both',np.c_[base,extra,js,votes])]:
    q=np.empty(len(y))
    for f in range(1,5):
        tr=fold!=f
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500)).fit(x[tr],wrong[tr])
        q[~tr]=model.predict_proba(x[~tr])[:,1]
    res.append(dict(rule=name,auc=roc_auc_score(wrong,q),ap=average_precision_score(wrong,q),nll=log_loss(wrong,q)))
save('hp_view_risk',res)
save('hp_view_agreement',[dict(distinct=k,n=(votes==k).sum(),error_rate=wrong[votes==k].mean(),mean_js=js[votes==k].mean()) for k in np.unique(votes)])
# Replace each ingredient keeping its slot fixed. Dropped CNN mass returns to HP.
arms={'anchor':fixed,'geometric':.6*geom+.2*p['D']+.2*p['X'],'Dell_none':.6*p['H']+.2*p['N']+.2*p['X'],'Dell_seed42':.6*p['H']+.2*p['D42']+.2*p['X'],'omit_X':.8*p['H']+.2*p['D'],'omit_D':.8*p['H']+.2*p['X'],'HP_alone':p['H']}
fidx=[]
for f in range(1,5):
    ix=np.where(fold==f)[0];g,inv=np.unique(m.group.iloc[ix],return_inverse=True)
    fidx.append((ix,len(g),inv))
def stats(v,w):
    cm=np.bincount(v,weights=w,minlength=100).reshape(10,10);n=cm.sum(1)
    return ((2*n*cm.diagonal()/np.maximum(1,n+cm.sum(0))).sum()/n.sum())
cells={k:10*y+a.argmax(1) for k,a in arms.items()}
rng=np.random.default_rng(71028);boot=[]
for _ in range(3000):
    w=np.zeros(len(y))
    for ix,n,inv in fidx:w[ix]=np.bincount(rng.integers(n,size=n),minlength=n)[inv]
    boot.append({k:stats(v,w) for k,v in cells.items()})
bs=pd.DataFrame(boot)
ab=[]
for k,a in arms.items():
    pred=a.argmax(1);ref=fixed.argmax(1);diff=bs[k]-bs.anchor
    ab.append(dict(slot=k,weighted=stats(cells[k],None),lo_delta=diff.quantile(.025),hi_delta=diff.quantile(.975),rescued=((pred==y)&(ref!=y)).sum(),harmed=((pred!=y)&(ref==y)).sum(),class0=f1_score(y==0,pred==0),**{f'delta_fold{f}':stats(cells[k][fold==f],None)-stats(cells['anchor'][fold==f],None) for f in range(1,5)}))
save('fixed_slot_ablations',ab)
