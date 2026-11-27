from shared import *
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from PIL import Image,ImageDraw

p=core()
e=pd.read_csv(W/'image_features.csv').set_index('id').loc[m.index]
d=pd.read_csv(W/'row_diagnostics.csv').set_index('id').loc[m.index]
base=.6*p['H']+.2*p['D']+.2*p['X']
pviews=np.mean([read(path) for path in sorted((D/'perm_complete_seed_mean').glob('perm_*.csv'))]+[read(D/'perm_complete_seed_mean/identity_c4.csv')],axis=0)
xviews=np.mean([read(path) for path in sorted((X/'metrics/baseline_oof').glob('baseline_perm_*.csv'))]+[p['X']],axis=0)
pred={'fixed':base,'dell_six_rgb':pviews,'x58_six_rgb':xviews,'fixed_dell_six_rgb':.6*p['H']+.2*pviews+.2*p['X']}
# Shared regularized log opinion pool, with/without a class-specific intercept.
# Priors are a common temperature of one for fixed and zero offsets for all labels.
coefs=[]
for rule in ['bias_only','agreement_gate','log_pool']:
    output=np.empty_like(base)
    for f in range(1,5):
        tr=fold!=f
        unanimous=(d.votes.to_numpy()==1)[:,None]
        lp=np.log(np.maximum(base,1e-12))
        if rule=='log_pool':
            design=np.stack([np.log(np.maximum(p[k],1e-12)) for k in ['H','X','D']],axis=-1)
        elif rule=='agreement_gate':
            cnn=.5*(p['X']+p['D'])
            change=np.log(np.maximum(cnn,1e-12))-np.log(np.maximum(p['H'],1e-12))
            design=np.stack([change*unanimous,change*~unanimous],axis=-1)
        else:design=np.empty((*base.shape,0))
        def probs(par):
            return softmax(lp+design@par[10:]+par[:10],axis=1)
        def loss(par):
            q=probs(par)[tr]
            return -np.log(q[np.arange(len(q)),y[tr]]).mean()+.02*np.square(par).sum()
        opt=minimize(loss,np.zeros(10+design.shape[-1]),method='BFGS')
        assert opt.success,opt.message
        coefs.append(dict(rule=rule,held_fold=f,parameters=opt.x.tolist()))
        output[~tr]=probs(opt.x)[~tr]
    pred[rule]=output
save('decision_parameters',coefs)
def fast_score(yy,pp,w=None):
    cm=np.bincount(yy*10+pp,weights=w,minlength=100).reshape(10,10)
    n=cm.sum(1)
    return np.sum(n*2*cm.diagonal()/np.maximum(n+cm.sum(0),1))/n.sum()
rng=np.random.default_rng(710)
def family_draws(mask,n):
    a=m[mask];blocks=[]
    for f in sorted(a.fold.unique()):
        ii=np.where(a.fold.to_numpy()==f)[0]
        g,inv=np.unique(a.group.iloc[ii],return_inverse=True)
        blocks.append((ii,len(g),inv))
    for _ in range(n):
        w=np.zeros(len(a))
        for ii,k,inv in blocks:w[ii]=np.bincount(rng.integers(k,size=k),minlength=k)[inv]
        yield w
ref=base.argmax(1); deltas={k:[] for k in pred}
for w in family_draws(np.ones(len(y),bool),2000):
    for k,a in pred.items():
        deltas[k].append(fast_score(y,a.argmax(1),w)-fast_score(y,ref,w))
out=[]
for k,a in pred.items():
    for f in [0,1,2,3,4]:
        mask=fold==f if f else np.ones(len(y),bool)
        stats=metric(y[mask],a[mask]); bounds=np.quantile(deltas[k],[.025,.975]) if not f else [None,None]
        out.append(dict(rule=k,scope=f or 'pooled',**stats,class0_f1=f1_score(y[mask]==0,a[mask].argmax(1)==0),delta_vs_fixed=stats['weighted']-fast_score(y[mask],ref[mask]),lo=bounds[0],hi=bounds[1]))
save('alternative_rules',out)

# Appearance association for the disturbed/not-disturbed boundary; three-fold fits only.
assocs=[]
for name,cols in [('colour',['red_blue']),('structure',['extent_px','axis_ratio','asymmetry','offset_px','core_fraction']),('photometry',['contrast_snr','sky_mad','highpass'])]:
    mat=e[cols].to_numpy();target=y==0;q=np.zeros(len(y))
    for f in range(1,5):
        tr=fold!=f;mean=mat[tr].mean(0);std=mat[tr].std(0)
        clf=LogisticRegression(C=1).fit((mat[tr]-mean)/std,target[tr])
        q[~tr]=clf.predict_proba((mat[~tr]-mean)/std)[:,1]
    assocs.append(dict(probe=name,auc=roc_auc_score(target,q),ap=average_precision_score(target,q)))
save('disturbed_proxies',assocs)
ix=fold==4;s=m[ix];yy=y[ix];z=yy==0
ps={k:p['X'][ix] if k=='baseline' else read(X/'metrics'/f'{k}_seed43_fold4/identity.csv',s) for k in ['baseline','perm','permblur','mild']}
rows=[]
for k,a in ps.items():
    for c in [2,3,6,7]:
        mask=(yy==c)|z
        score=np.log(a[mask,0]/a[mask,c])
        rows.append(dict(arm=k,competitor=c,n=mask.sum(),auc=roc_auc_score(z[mask],score),positive_prefers_zero=(a[z,0]>a[z,c]).sum()))
save('x58_pairwise_rank',rows)
# Group bootstrap uncertainty for class 0 rank/detection; on fold 4 groups are singletons.
def rank_stats(y,a):
    # Continuous score ties handled by sklearn.
    return np.array([roc_auc_score(y,a[:,0]),average_precision_score(y,a[:,0]),(a[y].argmax(1)==0).mean()])
runs={k:[] for k in ps if k!='baseline'}
for w in family_draws(ix,1200):
    ind=np.repeat(np.arange(len(s)),w.astype(int))
    if len(np.unique(z[ind]))<2:continue
    control=rank_stats(z[ind],ps['baseline'][ind])
    for k in runs:runs[k].append(rank_stats(z[ind],ps[k][ind])-control)
save('class0_intervals',[dict(arm=k,metric=score,delta=delta,lo=lo,hi=hi) for k,vals in runs.items() for score,delta,lo,hi in zip(['auc','ap','recall'],rank_stats(z,ps[k])-rank_stats(z,ps['baseline']),*np.quantile(vals,[.025,.975],axis=0))])

# Paired input visualization on fold 4, sorted by clean-baseline class-0 margin.
from PIL import ImageFilter
g=s[z].copy()
g['base_p0']=ps['baseline'][z,0]
g['perm_p0']=ps['perm'][z,0]
g['base_pred']=ps['baseline'][z].argmax(1);g['perm_pred']=ps['perm'][z].argmax(1)
g=g.sort_values('base_p0',ascending=False).head(6)
canvas=Image.new('RGB',(600,6*126),(22,22,25));draw=ImageDraw.Draw(canvas)
for j,(id,r) in enumerate(g.iterrows()):
    im=Image.open(I/'images'/f'{id}.png').convert('RGB');rgb=im.split()
    for k,view in enumerate([im,Image.merge('RGB',rgb[::-1]),im.convert('L').convert('RGB'),im.filter(ImageFilter.GaussianBlur(1.5))]):
        canvas.paste(view.resize((120,120)),(k*124,j*126))
    draw.multiline_text((497,j*126+15),f'{id}\nlabel 0\nbase {r.base_pred:.0f}\nperm {r.perm_pred:.0f}\np0 {r.base_p0:.2f}\nto {r.perm_p0:.2f}',fill='white')
canvas.save(W/'class0_transform_panel.png')
g.to_csv(W/'transform_panel_index.csv')
