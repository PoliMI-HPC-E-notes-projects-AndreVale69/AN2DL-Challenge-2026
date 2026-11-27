from shared import *
from scipy.special import softmax
from scipy.optimize import minimize
from scipy.stats import spearmanr
p=core()
base=.6*p['H']+.2*p['D']+.2*p['X']
feat=pd.read_csv(W/'image_features.csv').set_index('id').loc[m.index]
trials=[]
for tag,cols in [('colour',['red_blue']),('colour_asymmetry',['red_blue','asymmetry']),('intercept',[])]:
    logits=np.log(np.maximum(base,1e-12))
    q=np.empty_like(base)
    for f in range(1,5):
        tr=fold!=f
        x=feat[cols].to_numpy()
        x=np.clip((x-x[tr].mean(0))/x[tr].std(0),-4,4)
        x=np.c_[np.ones(len(m)),x]
        def objective(par):
            coeff=par.reshape(x.shape[1],10)
            a=softmax(logits[tr]+x[tr]@coeff,axis=1)
            target=np.eye(10)[y[tr]]
            loss=-(np.log(a)*target).sum(1).mean()+.02*(par**2).sum()
            grad=(x[tr].T@(a-target)/tr.sum()).ravel()+.04*par
            return loss,grad
        opt=minimize(objective,np.zeros(x.shape[1]*10),jac=True,method='BFGS')
        assert opt.success
        q[~tr]=softmax(logits[~tr]+x[~tr]@opt.x.reshape(x.shape[1],10),axis=1)
    for f in [0,1,2,3,4]:
        ix=(fold==f) if f else np.ones(len(y),bool)
        trials.append(dict(rule=tag,scope=f or 'pooled',**metric(y[ix],q[ix]),class0_f1=f1_score(y[ix]==0,q[ix].argmax(1)==0)))
save('image_residuals',trials)
sub=m[m.fold==4]; probes=[]
for arm in ['baseline','perm','mild','permblur']:
    a=p['X'][fold==4] if arm=='baseline' else read(X/'metrics'/f'{arm}_seed43_fold4/identity.csv',sub)
    for label in [0,7]:
        mask=sub.label==label
        colour=feat.loc[sub.index[mask],'red_blue']
        probs=a[mask,0]
        probes.append(dict(arm=arm,label=label,n=mask.sum(),rho=spearmanr(colour,probs).statistic,mean_p0_blue_half=probs[colour<colour.median()].mean(),mean_p0_red_half=probs[colour>=colour.median()].mean()))
save('x58_colour_dependence',probes)
