"""Fresh-seed analysis. Fixed probabilities, strict development IDs, no test access."""
from w9 import *
from sklearn.metrics import roc_auc_score,average_precision_score
from collections import defaultdict
FOLDS=(1,2,3,4)
G=P9['gates']
CONDS=list(BENCH)
def full_rows(folds=FOLDS):
    a=pd.concat([members(f)[1][C] for f in folds],ignore_index=True)
    assert a.id.is_unique and a.groupby('safety_guard').fold.nunique().max()==1
    return a
def profile(a,p):
    m=w6.metric(a,p);y=a.label.to_numpy();s=np.isin(y,[0,7])
    if (y[s]==0).any() and (y[s]==7).any():
        m['auroc_0v7']=float(roc_auc_score(y[s]==0,p[s,0]-p[s,7]))
        m['ap_0v7']=float(average_precision_score(y[s]==0,p[s,0]-p[s,7]))
    return m
def save_probs(dest,a,p):
    assert p.shape==(len(a),10) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5)
    q=a[C].copy();q[PC]=p;dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.tmp');q.to_csv(tmp,index=False);tmp.replace(dest)
def load_set(arm,s,base,folds=FOLDS):
    for f in folds:validate(arm,s,f,base)
    out={}
    for cond in CONDS:
        out[cond]=np.concatenate([wc.check_probs(pd.read_csv(base/'metrics'/name(arm,s,f)/f'{cond}.csv'),members(f)[1]) for f in folds])
    return out
def complete(arm,s):
    return all((O/'runs'/name(arm,s,f)/'metadata.json').exists() and (O/'metrics'/name(arm,s,f)/'benchmark.json').exists() for f in FOLDS)
def draw_weights(a):
    # Group resampling stratified by fold, with a common set of draws across all comparisons.
    reps=P9['statistics']['bootstrap_reps'];rng=np.random.default_rng(P9['statistics']['seed'])
    ix=np.empty(len(a),dtype=np.int64);parts=[];off=0
    for f in sorted(a.fold.unique()):
        sel=a.fold.eq(f).to_numpy();groups,g=np.unique(a.safety_guard.to_numpy()[sel],return_inverse=True)
        n=len(groups);ix[sel]=g+off;off+=n
        w=np.zeros((reps,n),dtype=np.float32)
        for i in range(reps):w[i]=np.bincount(rng.integers(n,size=n),minlength=n)
        parts.append(w)
    return ix,np.concatenate(parts,axis=1)
def boot_stats(a,p,draw):
    ix,w=draw;y=a.label.to_numpy();pr=p.argmax(1);n=w.shape[1]
    s=np.zeros((n,30),dtype=np.float32)
    np.add.at(s,(ix,y),1);np.add.at(s,(ix,10+pr),1)
    ok=y==pr;np.add.at(s,(ix[ok],20+y[ok]),1)
    q=w@s;sup,pred,tp=q[:,:10],q[:,10:20],q[:,20:]
    f=np.divide(2*tp,sup+pred,out=np.zeros_like(tp),where=sup+pred>0)
    r=np.divide(tp,sup,out=np.zeros_like(tp),where=sup>0)
    return {'weighted_f1':(f*sup).sum(1)/sup.sum(1),'macro_f1':f.mean(1),'class0_f1':f[:,0],'class0_recall':r[:,0]}
def score(m,k):
    if k=='class0_f1':return m['per_class_f1'][0]
    if k=='class0_recall':return m['recall'][0]
    return m[k]
def metrics_for(a,p):
    return {'pooled':profile(a,p),'folds123':profile(a[a.fold.ne(4)].reset_index(drop=True),p[a.fold.ne(4)]),
            'folds':{str(f):profile(a[a.fold.eq(f)].reset_index(drop=True),p[a.fold.eq(f)]) for f in FOLDS}}
def comp(a,p,q):
    y=a.label.to_numpy();ep=p.argmax(1)!=y;eq=q.argmax(1)!=y
    return dict(error_correlation=float(np.corrcoef(ep,eq)[0,1]) if ep.std() and eq.std() else None,
                double_fault=float((ep&eq).mean()),rescued=int((ep&~eq).sum()),harmed=int((~ep&eq).sum()),agreement=float((p.argmax(1)==q.argmax(1)).mean()))
def contrast(a,models,met,base,cand,draws,bootcache):
    out={}
    for cond in sorted(set(models[base])&set(models[cand])):
        z={}
        for subset,mask in [('pooled',np.ones(len(a),dtype=bool)),('folds123',a.fold.ne(4).to_numpy())]:
            aa=a[mask].reset_index(drop=True);pairs={}
            for n in (base,cand):
                k=(subset,cond,n)
                if k not in bootcache:bootcache[k]=boot_stats(aa,models[n][cond][mask],draws[subset])
                pairs[n]=bootcache[k]
            b=met[base][cond][subset];c=met[cand][cond][subset]
            z[subset]={k:dict(delta=float(score(c,k)-score(b,k)),ci95=np.quantile(pairs[cand][k]-pairs[base][k],[.025,.975]).astype(float).tolist()) for k in pairs[base]}
        z['fold_weighted_f1_delta']={str(f):met[cand][cond]['folds'][str(f)]['weighted_f1']-met[base][cond]['folds'][str(f)]['weighted_f1'] for f in FOLDS}
        z['complementarity']=comp(a,models[base][cond],models[cand][cond]);out[cond]=z
    return out
def safety(m,b,blend=False):
    g=G
    if blend:
        return {'macro':m['macro_f1']-b['macro_f1']>=-g['blend_macro_drop'],
                'class0_f1':m['per_class_f1'][0]-b['per_class_f1'][0]>=-g['blend_class0_f1_drop'],
                'class0_recall':m['recall'][0]-b['recall'][0]>=-g['blend_class0_recall_drop']}
    support=np.asarray(b['support']);delta=np.asarray(m['per_class_f1'])-np.asarray(b['per_class_f1'])
    return {'clean':m['weighted_f1']-b['weighted_f1']>=-g['standalone_clean_drop'],
            'macro':m['macro_f1']-b['macro_f1']>=-g['standalone_macro_drop'],
            'class0_f1':delta[0]>=-g['class0_f1_drop'],
            'class0_recall':m['recall'][0]-b['recall'][0]>=-g['class0_recall_drop'],
            'other_classes':bool(np.all(delta[(support>=g['other_class_support_min'])&(np.arange(10)!=0)]>=-g['other_class_f1_drop'])),
            'nll':m['nll']-b['nll']<=g['nll_increase'],'ece':m['ece15']-b['ece15']<=g['ece_increase'],
            'brier':m['brier']-b['brier']<=g['brier_increase']}
def gate(arm,met):
    req=[arm+'42',arm+'44',arm+'_fresh_mean','A42','A44','A_fresh_mean']
    if not all(n in met for n in req):return dict(status='incomplete',missing=[n for n in req if n not in met],ready_for_authorisation=False)
    checks={};deltas={}
    for s in ('42','44','_fresh_mean'):
        cand,base=arm+s,'A'+s;cm,bm=met[cand],met[base];cb,bb,ab=met['HP6+'+cand]['identity'],met['HP6+'+base]['identity'],met['HP6+archived']['identity']
        m,b=cm['identity']['pooled'],bm['identity']['pooled'];z=safety(m,b)
        if arm=='D':
            z['blur']=cm['blur_0.7']['pooled']['weighted_f1']-bm['blur_0.7']['pooled']['weighted_f1']>=G['blur_0.7_gain']
            z['skyblur']=cm['skyblur_0.7']['pooled']['weighted_f1']-bm['skyblur_0.7']['pooled']['weighted_f1']>=G['skyblur_0.7_gain']
        for n,ref in [('matched',bb),('archived',ab)]:
            z.update({n+'_blend_'+k:v for k,v in safety(cb['pooled'],ref['pooled'],True).items()})
        m4,b4=cm['identity']['folds']['4'],bm['identity']['folds']['4']
        z.update(fold4_class0_f1=m4['per_class_f1'][0]-b4['per_class_f1'][0]>=-G['fold4_class0_f1_drop'],
                 fold4_class0_recall=m4['recall'][0]-b4['recall'][0]>=-G['fold4_class0_recall_drop'],
                 fold4_ece=m4['ece15']-b4['ece15']<=G['fold4_ece_increase'],
                 fold_blend=all(cb['folds'][str(f)]['weighted_f1']-bb['folds'][str(f)]['weighted_f1']>=-G['per_fold_blend_drop'] for f in FOLDS))
        dm=cb['pooled']['weighted_f1']-bb['pooled']['weighted_f1'];da=cb['pooled']['weighted_f1']-ab['pooled']['weighted_f1']
        t=G['hp6_gain_mean_min'] if s=='_fresh_mean' else G['each_fresh_seed_hp6_gain_min']
        z.update(matched_gain=dm>=t,archived_gain=da>=t)
        checks[s]={k:bool(v) for k,v in z.items()};deltas[s]={'vs_matched':dm,'vs_archived':da}
    effects={k:float(np.mean([deltas[s][k] for s in ('42','44')])) for k in ('vs_matched','vs_archived')}
    checks['mean_effect']={k:v>=G['mean_of_seed_effects_min'] for k,v in effects.items()}
    ok=all(v for z in checks.values() for v in z.values())
    return dict(status='pass' if ok else 'fail',ready_for_authorisation=bool(ok and arm=='D'),clean_comparator_supported=bool(ok and arm=='C'),checks=checks,effects=deltas,mean_seed_effects=effects,failed=[s+':'+k for s,z in checks.items() for k,v in z.items() if not v])
def analyze():
    a=full_rows();assert len(a)==2104 and a.safety_guard.nunique()==2097
    models={};hp=np.concatenate([w6.hp(f) for f in FOLDS])
    ar=np.concatenate([wc.check_probs(pd.read_csv(wc.verify_baseline(f)[0]/'ordinary.csv'),members(f)[1]) for f in FOLDS])
    models['archived']={'identity':ar};models['HP6']={'identity':hp}
    models['HP6+archived']={'identity':(hp+ar)/2}
    assert abs(profile(a,(hp+ar)/2)['weighted_f1']-.824357)<1e-6
    for arm in ('C','D'):models[arm+'43']=load_set(arm,43,W8)
    # Seed43 A fold4 is not source-identical and excluded from an exact matched full-set claim.
    partial=load_set('A',43,W8,(1,2,3));pa=full_rows((1,2,3))
    hist={'A43_folds123':{c:profile(pa,p) for c,p in partial.items()},'A43_fold4_excluded':'historical w8_common.py hash differs; preserved original Wave8 report'}
    for arm in ('A','D','C','E'):
        for s in (42,44):
            if complete(arm,s):models[arm+str(s)]=load_set(arm,s,O)
        if all(arm+str(s) in models for s in (42,44)):
            models[arm+'_fresh_mean']={c:(models[arm+'42'][c]+models[arm+'44'][c])/2 for c in CONDS}
            if arm+'43' in models:models[arm+'_three_seed_mean']={c:sum(models[arm+str(s)][c] for s in (42,43,44))/3 for c in CONDS}
    for n in list(models):
        if n not in ('HP6','archived','HP6+archived'):models['HP6+'+n]={'identity':(models[n]['identity']+hp)/2}
    met={}
    for n,z in models.items():
        met[n]={}
        for c,p in z.items():
            save_probs(O/'metrics'/'oof'/n/c.replace('/','_')/'probabilities.csv',a,p)
            met[n][c]=metrics_for(a,p)
    draws={'pooled':draw_weights(a),'folds123':draw_weights(a[a.fold.ne(4)].reset_index(drop=True))};cache={};pairs=[]
    for n in list(models):
        if n.startswith('HP6+') and n!='HP6+archived':
            pairs.extend([('HP6+archived',n),('HP6',n)])
    for arm in ('D','C'):
        for s in ('42','44','_fresh_mean'):
            b,n='A'+s,arm+s
            if b in models and n in models:pairs.extend([(b,n),('HP6+'+b,'HP6+'+n)])
    for s in ('42','43','44','_fresh_mean','_three_seed_mean'):
        if 'C'+s in models and 'D'+s in models:pairs.extend([('C'+s,'D'+s),('HP6+C'+s,'HP6+D'+s)])
    if 'E42' in models:pairs.extend([('D42','E42'),('HP6+D42','HP6+E42')])
    contrasts={b+'__vs__'+n:contrast(a,models,met,b,n,draws,cache) for b,n in dict.fromkeys(pairs)}
    variability={}
    for arm in ('A','C','D','E'):
        fresh=[arm+str(s) for s in (42,44) if arm+str(s) in met]
        if len(fresh)==2:
            v={}
            for c in CONDS:
                v[c]={}
                for key in ('weighted_f1','macro_f1','class0_f1','class0_recall'):
                    z=[float(score(met[n][c]['pooled'],key)) for n in fresh];v[c][key]={'values':z,'mean':float(np.mean(z)),'sample_sd':float(np.std(z,ddof=1)),'range':max(z)-min(z)}
            z=[met['HP6+'+n]['identity']['pooled']['weighted_f1'] for n in fresh]
            v['HP6_equal_weighted_f1']={'values':z,'mean':float(np.mean(z)),'sample_sd':float(np.std(z,ddof=1)),'range':max(z)-min(z)}
            variability[arm]=v
    trajectories={}
    for arm in ARMS:
        for s in (42,43,44):
            for f in FOLDS:
                base=W8 if s==43 else O
                if s==43 and (arm=='E' or (arm=='A' and f==4)):continue
                d=base/'runs'/name(arm,s,f);b=base/'metrics'/name(arm,s,f)
                if not (d/'metadata.json').exists() or not (b/'benchmark.json').exists():continue
                va=members(f)[1];z={'history':j(d/'history.json'),'snapshots':{}}
                for ep in (20,40,60,80):
                    z['snapshots'][str(ep)]={c:profile(va,wc.check_probs(pd.read_csv(b/f'snap{ep}_{c}.csv'),va)) for c in SNAP_BENCH}
                trajectories[name(arm,s,f)]=z
    write(O/'metrics'/'trajectories.json',trajectories)
    result=dict(utc=now(),strict_rows=len(a),families=int(a.safety_guard.nunique()),frozen_protocol_sha256=sha(O/'configs/protocol.json'),historical=hist,metrics=met,comparisons=contrasts,seed_variability=variability,
                gates={arm:gate(arm,met) for arm in ('D','C')},statistical_scope='Paired family bootstrap conditional on fitted checkpoints; fresh seeds are new initialisations on the same explored folds. Two-seed variability is descriptive, not a reliable estimate of seed-population uncertainty.')
    write(O/'results.json',result);return result
if __name__=='__main__':analyze()
