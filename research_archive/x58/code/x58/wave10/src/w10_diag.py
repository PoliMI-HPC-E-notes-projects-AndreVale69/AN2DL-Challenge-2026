"""Frozen stage/readout diagnostics. Probe fitting only on each native checkpoint's strict train split."""
from w10_geom import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,average_precision_score
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def features(net,x,shared):
    hooks=[];cache={};chunks=defaultdict(list)
    def hook(key):
        def run(module,args,out):
            for label,z in [('pre',args[0]),('post',out)]:
                if shared:
                    # Shared-view coordinates rotate with each input; aggregate view permutations, no group-layer equivariance claim.
                    z=z.reshape(4,-1,*z.shape[1:]).transpose(0,1)
                assert z.ndim==5
                v=z.mean((1,3,4));mx=z.amax((1,3,4));op=(z-torch.rot90(z,2,(-2,-1))).abs().mean((1,3,4));u=z.mean((-2,-1));ori=(u-u.roll(1,1)).abs().mean(1)
                cache[key+'_'+label+'_mean']=v.detach().cpu().numpy()
                cache[key+'_'+label+'_expanded']=torch.cat([v,mx,op,ori],1).detach().cpu().numpy()
                if key=='stage4' and label=='post':cache['heatmap']=z.abs().mean((1,2)).detach().cpu().numpy()
        return run
    modules=[m for m in net.encoder if isinstance(m,torch.nn.MaxPool2d)] if shared else [b.down for b in net.blocks]
    assert len(modules)==4
    for i,m in enumerate(modules):hooks.append(m.register_forward_hook(hook(f'stage{i+1}')))
    try:
        with torch.no_grad():
            for i in range(0,len(x),16):
                cache.clear();net(torch.from_numpy(np.array(x[i:i+16],copy=True)).cuda())
                for k,v in cache.items():chunks[k].append(v)
    finally:
        for h in hooks:h.remove()
    return {k:np.concatenate(v) for k,v in chunks.items()}
def probe(x,y,v,yy):
    fit=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=42)).fit(x,y);p=fit.predict_proba(v)
    assert np.array_equal(fit[-1].classes_,np.arange(10));q=extra_metrics(yy,p)
    for a,b in ((0,7),(0,6),(6,7)):
        tr=np.isin(y,[a,b]);te=np.isin(yy,[a,b])
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=42)).fit(x[tr],y[tr]==a);pr=clf.predict_proba(v[te])[:,1]
        q[f'auc_{a}v{b}']=float(roc_auc_score(yy[te]==a,pr));q[f'ap_{a}v{b}']=float(average_precision_score(yy[te]==a,pr))
    return q
def single(arm,seed,f):
    dest=O/'metrics/frozen_features'/f'{arm}_{seed}_fold{f}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'probes.json').exists():return j(dest/'probes.json')
    net,m=network(arm,seed,f);tr,va=members(f);x,ix=train_cache(m['config']['norm'],f)
    a=features(net,x[ix.get_indexer(tr.id)],arm in ('A','B'));b=features(net,x[ix.get_indexer(va.id)],arm in ('A','B'))
    out={k:probe(a[k],tr.label.to_numpy(),b[k],va.label.to_numpy()) for k in a if k!='heatmap'}
    np.savez_compressed(dest/'embeddings.npz',train_ids=tr.id.to_numpy(dtype=str),eval_ids=va.id.to_numpy(dtype=str),**{'train_'+k:v for k,v in a.items() if k!='heatmap'},**{'eval_'+k:v for k,v in b.items() if k!='heatmap'})
    # Keep only the most confident wrong class0/6/7 cases for visual audit, never alter labels.
    if arm=='D' and seed==42:
        p=load('D',seed,(f,))['identity'];y=va.label.to_numpy();err=np.where((p.argmax(1)!=y)&np.isin(y,[0,6,7]))[0];err=err[np.argsort(-p.max(1)[err])][:12];raw,_,rid=wc.prepare()
        if len(err):
            fig,ax=plt.subplots(len(err),2,figsize=(6,2.5*len(err)),squeeze=False)
            for k,i in enumerate(err):
                ax[k,0].imshow(np.asarray(raw[rid.get_loc(va.id.iloc[i])]))
                ax[k,0].set_title(f'{va.id.iloc[i]}: true {y[i]}, pred {p[i].argmax()} ({p[i].max():.2f})',fontsize=8);ax[k,1].imshow(b['heatmap'][i],cmap='magma');ax[k,1].set_title('Stage 4 mean activation',fontsize=8)
                for q in ax[k]:q.axis('off')
            fig.tight_layout();fig.savefig(dest/'confident_errors.png',dpi=100);plt.close(fig)
    out={'arm':arm,'seed':seed,'fold':f,'train_rows':len(tr),'eval_rows':len(va),'checkpoint_sha256':m['checkpoint_sha256'],'probe':'unweighted StandardScaler/logistic regression C=1; training features in-sample to backbone, probe fit train side only; held-out evaluation exploratory','layers':out}
    write(dest/'probes.json',out);del net,a,b;torch.cuda.empty_cache();return out
def diagnostics():
    a=rows(FOLDS);r=refs();p=meanp(load('D',42),load('D',44))['identity'];b=meanp(load('A',42),load('A',44))['identity'];z={'A':b,'D':p,**{k:v['identity'] for k,v in r.items()}}
    y=a.label.to_numpy();d=a[C].copy()
    for n,v in z.items():d[n+'_pred']=v.argmax(1);d[n+'_confidence']=v.max(1);d[n+'_p0']=v[:,0];d[n+'_margin0v7']=v[:,0]-v[:,7]
    d.to_csv(O/'metrics/morphology_disagreement.csv',index=False)
    result={'metrics':{n:profile(a,v) for n,v in z.items()},'D_vs_refs':{n:comp(a,v,p) for n,v in z.items() if n!='D'},'trajectories':{},'probes':{}}
    for arm in 'ABCD':
        for s in (42,44):
            for f in FOLDS:
                fit9.thermal_ok();key=f'{arm}{s}_fold{f}';result['trajectories'][key]=j(paths(arm,s,f)[0]/'history.json');result['probes'][key]=single(arm,s,f);write(O/'metrics/class0_diagnostics.json',result)
    # Native clean normalization effect on faint outskirts (normalized-space proxy, not measured physical flux).
    raw,n0,ix=wc.prepare();n2,_=train_cache('N2',1);a=strict();out=[]
    u=np.linspace(-1,1,128);rr=np.sqrt(u[:,None]**2+u[None,:]**2);center=rr<=.25;outer=(rr>=.35)&(rr<=.7)
    for i,row in a.iterrows():
        q=np.asarray(n0[ix.get_loc(row.id)]);v=np.asarray(n2[ix.get_loc(row.id)])
        out.append(dict(id=row.id,label=int(row.label),fold=int(row.fold),n0_out=float(np.mean(abs(q[:,outer]))),n2_out=float(np.mean(abs(v[:,outer]))),n0_center=float(np.mean(abs(q[:,center]))),n2_center=float(np.mean(abs(v[:,center]))),n0_opposite=float(np.mean(abs(q-np.rot90(q,2,(-2,-1))))),n2_opposite=float(np.mean(abs(v-np.rot90(v,2,(-2,-1)))))))
    f=pd.DataFrame(out);f.to_csv(O/'metrics/normalization_structure.csv',index=False);result['normalization_proxy_medians']=f.groupby('label').median(numeric_only=True).to_dict(orient='index');write(O/'metrics/class0_diagnostics.json',result);return result
if __name__=='__main__':diagnostics()
