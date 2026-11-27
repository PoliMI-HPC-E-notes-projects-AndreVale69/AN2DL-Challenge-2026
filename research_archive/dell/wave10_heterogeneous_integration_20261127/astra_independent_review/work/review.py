from shared import *
from scipy.optimize import minimize,minimize_scalar
from scipy.special import softmax

p=core()
families=['H','R','D','X']
def temp(a,t):
    return softmax(np.log(np.maximum(a,1e-12))/t,axis=1)
def fit_pool(train,keys,calibrate):
    temperatures=[]
    for k in keys:
        def loss(t):
            return log_loss(y[train],temp(p[k][train],t),labels=range(10))
        temperatures.append(minimize_scalar(loss,bounds=(0.35,4),method='bounded').x if calibrate else 1.)
    views=np.stack([temp(p[k],t) for k,t in zip(keys,temperatures)],axis=1)
    truth=views[np.arange(len(y)),:,y][train]
    def objective(w):
        return -np.log(np.maximum(truth@w,1e-12)).mean()
    result=minimize(objective,np.ones(len(keys))/len(keys),method='SLSQP',bounds=[(0,1)]*len(keys),constraints=[dict(type='eq',fun=lambda w:w.sum()-1)],options={'ftol':1e-11})
    assert result.success
    return np.einsum('nmc,m->nc',views,result.x),temperatures,result.x

p['fixed']=.6*p['H']+.2*p['X']+.2*p['D']
p['fixedR']=(p['fixed']*3+p['R'])/4
p['HR']=(p['H']+p['R'])/2
p['HH4']=(p['H']+p['H4'])/2
fits=[]
for name,keys,cal in [('raw_pool',families,False),('temp_pool',families,True),('noR',['H','D','X'],True),('noX',['H','D','R'],True),('noD',['H','R','X'],True),('Htemp',['H'],True)]:
    p[name]=np.empty_like(p['H'])
    for f in range(1,5):
        fit=fold!=f
        q,ts,ws=fit_pool(fit,keys,cal)
        p[name][~fit]=q[~fit]
        fits.extend(dict(rule=name,held_fold=f,model=k,temperature=t,weight=w) for k,t,w in zip(keys,ts,ws))
save('fits',fits)
metrics=[]; classes=[]; overlap=[]; calibration=[]
pred={k:a.argmax(1) for k,a in p.items()}
ok={k:b==y for k,b in pred.items()}
for k,a in p.items():
    for f in range(5):
        ix=np.ones(len(y),bool) if f==0 else fold==f
        metrics.append(dict(model=k,split='pooled' if f==0 else str(f),**metric(y[ix],a[ix])))
    for c,v in enumerate(f1_score(y,pred[k],average=None)):
        ix=y==c
        classes.append(dict(model=k,label=c,support=ix.sum(),f1=v,recall=ok[k][ix].mean(),predicted=(pred[k]==c).sum(),rescued=(ix&~ok['H']&ok[k]).sum(),harmed=(ix&ok['H']&~ok[k]).sum()))
    for lo,hi in [(0,.5),(.5,.7),(.7,.9),(.9,.99),(.99,1.00001)]:
        ix=(a.max(1)>=lo)&(a.max(1)<hi)
        if ix.any():calibration.append(dict(model=k,lower=lo,upper=hi,n=ix.sum(),accuracy=ok[k][ix].mean(),confidence=a[ix].max(1).mean()))
for k in p:
    for j in p:
        overlap.append(dict(reference=k,other=j,disagree=(pred[k]!=pred[j]).sum(),rescue=(~ok[k]&ok[j]).sum(),harm=(ok[k]&~ok[j]).sum(),both_wrong=(~ok[k]&~ok[j]).sum(),error_phi=np.corrcoef(ok[k],ok[j])[0,1]))
for name,rows in [('metrics',metrics),('classes',classes),('error_pairs',overlap),('reliability',calibration)]:save(name,rows)
patterns=pd.DataFrame({k:ok[k] for k in families})
patterns.groupby(families).size().rename('count').reset_index().to_csv(W/'correctness_patterns.csv',index=False)
diag=m.copy()
for k in families+['H4','fixed','temp_pool']:
    diag[k]=pred[k]
    diag[k+'_conf']=p[k].max(1)
diag['H_margin']=np.diff(np.sort(p['H'],axis=1)[:,-2:],axis=1).ravel()
diag['H_rank']=1+(p['H']>p['H'][np.arange(len(y)),y,None]).sum(1)
diag['votes']=diag[['H','D','X']].nunique(axis=1)
diag.to_csv(W/'row_diagnostics.csv')
diag.groupby(['label','H']).size().rename('n').reset_index().to_csv(W/'hp_confusions.csv',index=False)

# Paired, fold-stratified resampling of whole families with replacement.
rng=np.random.default_rng(1027)
blocks=[]
for f in range(1,5):
    ix=np.where(fold==f)[0]
    groups,inv=np.unique(m.group.iloc[ix],return_inverse=True)
    blocks.append((ix,len(groups),inv))
def wf(cm):
    n=cm.sum(1)
    return np.sum(n*2*np.diag(cm)/np.maximum(n+cm.sum(0),1))/n.sum()
pairs=[(a,'H') for a in ['H4','R','HR','HH4','fixed','fixedR','temp_pool']]+[(a,'fixed') for a in ['fixedR','raw_pool','temp_pool']]+[('temp_pool',a) for a in ['noR','noX','noD']]+[('D','N'),('D','D42'),('R','H4')]
cells={k:10*y+pred[k] for k in set(sum(([a,b] for a,b in pairs),[]))}
samples=[]
for _ in range(3000):
    w=np.zeros(len(y))
    for ix,n,inv in blocks:w[ix]=np.bincount(rng.integers(n,size=n),minlength=n)[inv]
    samples.append({k:wf(np.bincount(v,weights=w,minlength=100).reshape(10,10)) for k,v in cells.items()})
s=pd.DataFrame(samples)
def score(k):return f1_score(y,pred[k],average='weighted')
save('paired_intervals',[dict(candidate=a,reference=b,delta=score(a)-score(b),lo=(s[a]-s[b]).quantile(.025),hi=(s[a]-s[b]).quantile(.975)) for a,b in pairs])

# Use the exact same fold-4 images and benchmark condition for every X arm.
sub=m[m.fold==4]; yy=sub.label.to_numpy(); z=yy==0
conditions=sorted(path.stem.removeprefix('baseline_') for path in (X/'metrics/baseline_oof').glob('baseline_*.csv'))
mech=[]; destinations=[]; corrupted=[]
for arm in ['baseline','perm','permblur','mild']:
    for cond in ['identity']+[v for v in conditions if v!='identity']:
        if arm=='baseline':
            allp=read(X/'metrics/baseline_oof'/f'baseline_{cond}.csv')
            a=allp[fold==4]
            corrupted.append(dict(model='X',condition=cond,**metric(y,allp)))
        else:a=read(X/'metrics'/f'{arm}_seed43_fold4'/f'{cond}.csv',sub)
        if cond=='identity':clean=a
        rank=(a[z]>a[z,0,None]).sum(1)+1
        pr=a.argmax(1); target=a[:,0]
        mech.append(dict(arm=arm,condition=cond,auc=roc_auc_score(z,target),ap=average_precision_score(z,target),p0_pos=target[z].mean(),p0_neg=target[~z].mean(),rank=rank.mean(),top2=(rank<=2).sum(),top3=(rank<=3).sum(),tp=(z&(pr==0)).sum(),n_pred=(pr==0).sum(),support=z.sum(),f1_0=f1_score(z,pr==0),median_log_odds_vs_best=np.median(np.log(a[z,0]/a[z,1:].max(1))),changes_vs_clean=(pr!=clean.argmax(1)).sum(),**metric(yy,a)))
        destinations.extend(dict(arm=arm,condition=cond,predicted=c,n=(z&(pr==c)).sum()) for c in range(10))
save('x58_class0',mech);save('x58_class0_destinations',destinations)
for policy,k in [('perm','D'),('none','N')]:
    for path in sorted((D/f'{policy}_complete_seed_mean').glob('*.csv')):
        a=read(path)
        corrupted.append(dict(model=k,condition=path.stem,**metric(y,a)))
save('condition_metrics',corrupted)
record(M,'strict membership')
for path in [HP/'research_report.md',X/'REPORT.md',X/'MORNING_DASHBOARD.md',I/'dell/wave9_REPORT.md',X/'src/common.py',X/'src/robust_fit.py']:record(path,'documentary evidence')
pd.DataFrame(inventory).drop_duplicates().to_csv(W/'evidence_inventory.csv',index=False)
(W/'results.json').write_text(json.dumps(dict(n=len(m),groups=m.group.nunique(),fold_counts=m.fold.value_counts().sort_index().to_dict(),primary=[r for r in metrics if r['split']=='pooled'],paired=pd.read_csv(W/'paired_intervals.csv').to_dict('records'),class0_clean=[r for r in mech if r['condition']=='identity']),indent=2,default=lambda v:v.item()))
