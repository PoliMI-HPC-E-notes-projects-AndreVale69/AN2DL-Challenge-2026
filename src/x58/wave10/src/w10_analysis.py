"""Fixed development-only factorial, paired family bootstrap, and heterogeneous comparisons."""
from w10_core import *
from w9_analysis import profile,boot_stats,comp,save_probs
from collections import defaultdict
EXT=O/'external/verified'
CONDS=list(BENCH)
def rows(folds):
    a=pd.concat([members(f)[1][C] for f in folds],ignore_index=True)
    assert a.id.is_unique and a.groupby('safety_guard').fold.nunique().max()==1
    return a
def paths(arm,seed,f):
    if arm in ARMS:
        base=W9 if arm in ('A','D') else O
        n=name(arm,seed,f)
    else:base=O;n=f'{arm}_N2_seed{seed}_fold{f}'
    return base/'runs'/n,base/'metrics'/n
def available(arm,seed,folds):
    return all((paths(arm,seed,f)[1]/'benchmark.json').exists() for f in folds)
def load(arm,seed,folds=FOLDS):
    out={}
    for f in folds:
        d,b=paths(arm,seed,f);m=j(d/'metadata.json');z=j(b/'benchmark.json');_,v=members(f)
        assert z['checkpoint_sha256']==m['checkpoint_sha256'];assert set(z['conditions'])==set(BENCH)
        for c,h in z['conditions'].items():
            p=b/f'{c}.csv';assert sha(p)==h['sha256'];out.setdefault(c,[]).append(wc.check_probs(pd.read_csv(p),v))
    return {c:np.concatenate(v) for c,v in out.items()}
def align_external(p,v):
    d=pd.read_csv(p);assert d.id.is_unique and len(d)==len(v)
    d=d.set_index('id').loc[v.id].reset_index()
    assert d[['id','label','fold']].equals(v[['id','label','fold']]) and np.array_equal(d.group,v.safety_guard)
    q=d[PC].to_numpy(dtype=float);assert np.isfinite(q).all() and (q>=0).all() and np.allclose(q.sum(1),1,atol=1e-5)
    return q
def membership_external(p,v):
    d=pd.read_csv(p);assert d.id.is_unique and len(d)==len(v);d=d.set_index('id').loc[v.id].reset_index()
    assert d[['id','label','fold']].equals(v[['id','label','fold']]);assert np.array_equal(d.group,v.safety_guard) and np.array_equal(d.historical_group,v.group)
def refs(folds=FOLDS):
    a=rows(folds);h=np.concatenate([w6.hp(f) for f in folds]);out={'HP6':{'identity':h}}
    if not (EXT/'transfer_manifest.json').exists():return out
    mf=j(EXT/'transfer_manifest.json');assert all(sha(EXT/n)==h for n,h in mf.items())
    for arm in ('D2','corrected'):
        z={}
        for f in folds:
            d=EXT/arm/f'fold{f}';tr,v=members(f);m=j(d/'completion.json')
            assert m['status']=='complete'
            membership_external(d/'training_membership.csv',tr);membership_external(d/'evaluation_membership.csv',v)
            for c in ('identity','blur_1.5','mixture_A',*['perm_'+p for p in PERMS]):
                p=d/('clean_d4.csv' if c=='identity' else c+'.csv')
                assert sha(p)==m['files'][p.name]
                z.setdefault(c,[]).append(align_external(p,v))
        out[arm]={c:np.concatenate(p) for c,p in z.items()}
    # Clean OOF replay binds HP6 to the archived native strict predictions.
    p=EXT/'reference_oof/HP6.csv';full=rows(FOLDS);q=align_external(p,full);mask=full.fold.isin(folds).to_numpy();assert np.max(abs(q[mask]-h))<2e-6
    d2=align_external(EXT/'reference_oof/D2__1234.csv',full)[mask];assert np.max(abs(d2-out['D2']['identity']))<2e-6
    # Dell's verified Wave12 contract states raw corruption matching Wave9 before C4 probabilities;
    # X58 Wave8/9 delegates these exact conditions to the same Wave5 transform implementation.
    # Do not pretend sky-only/intermediate rotation/translation probabilities exist.
    if 'raw matching Wave9 corruption' in j(EXT/'handoffs/dell_wave12_protocol.json')['evaluation']:
        for c in ('blur_1.5','mixture_A',*['perm_'+p for p in PERMS]):
            out['HP6'][c]=align_external(EXT/'reference_oof'/f'HP6__{c}.csv',full)[mask]
    return out
def meanp(*args):
    return {c:np.mean([p[c] for p in args],axis=0) for c in sorted(set.intersection(*(set(p) for p in args)))}
def blend(ref,cand):
    return {c:(ref[c]+cand[c])/2 for c in sorted(set(ref)&set(cand))}
def triple(ref,dell,cand):
    return {c:.5*ref[c]+.25*dell[c]+.25*cand[c] for c in sorted(set(ref)&set(dell)&set(cand))}
def draw(a):
    rng=np.random.default_rng(P['statistics']['seed']);n=P['statistics']['bootstrap_reps'];ix=np.empty(len(a),np.int64);parts=[];off=0
    for f in sorted(a.fold.unique()):
        sel=a.fold.eq(f).to_numpy();g,k=np.unique(a.safety_guard.to_numpy()[sel],return_inverse=True);ix[sel]=k+off;off+=len(g)
        parts.append(np.array([np.bincount(rng.integers(len(g),size=len(g)),minlength=len(g)) for _ in range(n)],np.float32))
    return ix,np.concatenate(parts,axis=1)
def stats(a,p,d):
    return boot_stats(a,p,d)
def ci(x):return np.quantile(x,[.025,.975]).astype(float).tolist()
def prof(a,p):
    return {'pooled':profile(a,p),'folds':{str(f):profile(a[a.fold.eq(f)].reset_index(drop=True),p[a.fold.eq(f)]) for f in sorted(a.fold.unique())}}
def compare(a,base,cand,d=None):
    d=draw(a) if d is None else d;z={}
    for c in sorted(set(base)&set(cand)):
        b=profile(a,base[c]);m=profile(a,cand[c]);bs=stats(a,base[c],d);cs=stats(a,cand[c],d)
        z[c]={'base':b,'candidate':m,'delta':{k:float(np.mean(cs[k]-bs[k])) for k in bs},'weighted_f1_delta':m['weighted_f1']-b['weighted_f1'],
              'ci95':{k:ci(cs[k]-bs[k]) for k in bs},'fold_delta':{str(f):profile(a[a.fold.eq(f)].reset_index(drop=True),cand[c][a.fold.eq(f)])['weighted_f1']-profile(a[a.fold.eq(f)].reset_index(drop=True),base[c][a.fold.eq(f)])['weighted_f1'] for f in sorted(a.fold.unique())},
              'complementarity':comp(a,base[c],cand[c])}
    return z
def model_metrics(a,z):
    return {c:prof(a,p) for c,p in z.items()}
def add_ensembles(z,r):
    result=dict(z)
    for n,p in z.items():
        result['HP6+'+n]=blend(r['HP6'],p)
        for d in ('D2','corrected'):
            if d in r:result['HP6+'+d+'+'+n]=triple(r['HP6'],r[d],p)
    return result
def record_probs(label,a,z):
    for c,p in z.items():save_probs(O/'metrics/oof'/label/f'{c}.csv',a,p)
def factorial():
    a=rows(FOLDS);d=draw(a);r=refs();z={}
    for arm in ('A','B','C','D'):
        for seed in (42,44):
            if available(arm,seed,FOLDS):z[arm+str(seed)]=load(arm,seed)
        if all(arm+str(seed) in z for seed in (42,44)):z[arm+'mean']=meanp(z[arm+'42'],z[arm+'44'])
    full=add_ensembles(z,r)
    for n,p in full.items():record_probs(n,a,p)
    met={n:model_metrics(a,p) for n,p in full.items()};effects={}
    for s in ('42','44','mean'):
        if not all(k+s in z for k in 'ABCD'):continue
        effects[s]={}
        for condition in CONDS:
            ps={k:z[k+s][condition] for k in 'ABCD'};m={k:profile(a,p)['weighted_f1'] for k,p in ps.items()};v={k:stats(a,p,d)['weighted_f1'] for k,p in ps.items()}
            pairs={'architecture_N0':('C','A'),'architecture_N2':('D','B'),'normalisation_Shared':('B','A'),'normalisation_Res':('D','C')}
            e={k:{'delta':m[i]-m[j],'ci95':ci(v[i]-v[j])} for k,(i,j) in pairs.items()}
            e['interaction']={'delta':(m['D']-m['C'])-(m['B']-m['A']),'ci95':ci((v['D']-v['C'])-(v['B']-v['A']))};effects[s][condition]=e
    compa={}
    for s in ('42','44','mean'):
        for arm in ('B','C','D'):
            if arm+s not in z or 'A'+s not in z:continue
            for prefix in ('','HP6+','HP6+D2+','HP6+corrected+'):
                n=prefix+arm+s;b=prefix+'A'+s
                if n in full and b in full:compa[b+'__vs__'+n]=compare(a,full[b],full[n],d)
    variability={arm:{'weighted_f1_values':[met[arm+str(s)]['identity']['pooled']['weighted_f1'] for s in (42,44)],'sample_sd':float(np.std([met[arm+str(s)]['identity']['pooled']['weighted_f1'] for s in (42,44)],ddof=1))} for arm in 'ABCD' if arm+'mean' in z}
    result={'utc':now(),'complete':all(k+'mean' in z for k in 'ABCD'),'models':met,'factorial_effects':effects,'contrasts':compa,'between_seed':variability,'external_reference_metrics':{n:model_metrics(a,p) for n,p in r.items()},'statistical_scope':'paired family bootstrap stratified by fold; conditional on fitted models; reused validation not independent; multiple interventions exploratory'}
    write(O/'metrics/factorial.json',result);return result
def screen(arch,seed,folds):
    a=rows(folds);d=draw(a);r=refs(folds);b=load('D',seed,folds);p=load(arch,seed,folds)
    c=compare(a,b,p,d);h=compare(a,blend(r['HP6'],b),blend(r['HP6'],p),d)
    g=P['screen'];m=c['identity']['candidate'];v=c['identity']['base']
    check=dict(clean=m['weighted_f1']-v['weighted_f1']>=g['min_clean_delta'],macro=m['macro_f1']-v['macro_f1']>=g['min_macro_delta'],
      class0_f1=m['per_class_f1'][0]-v['per_class_f1'][0]>=g['min_class0_f1_delta'],class0_recall=m['recall'][0]-v['recall'][0]>=g['min_class0_recall_delta'],
      class6_7=all(m['per_class_f1'][i]-v['per_class_f1'][i]>=g['min_class6_7_f1_delta'] for i in (6,7)),
      ece=m['ece15']-v['ece15']<=g['max_ece_delta'],nll=m['nll']-v['nll']<=g['max_nll_delta'],blur=c['blur_0.7']['weighted_f1_delta']>=g['min_blur_delta'],skyblur=c['skyblur_0.7']['weighted_f1_delta']>=g['min_skyblur_delta'],
      hp6=h['identity']['weighted_f1_delta']>=g['min_hp6_blend_delta'])
    gains={'clean':c['identity']['weighted_f1_delta'],'class0_f1':m['per_class_f1'][0]-v['per_class_f1'][0],'blur':c['blur_0.7']['weighted_f1_delta'],'skyblur':c['skyblur_0.7']['weighted_f1_delta'],'hp6_blend':h['identity']['weighted_f1_delta']}
    benefit=any(gains[k]>=t for k,t in g['benefit_any'].items())
    speed=np.mean([np.median([x['train_s'] for x in j(paths('D',seed,f)[0]/'history.json')]) for f in folds])/np.mean([np.median([x['train_s'] for x in j(paths(arch,seed,f)[0]/'history.json')]) for f in folds])
    efficiency=arch in ('resgc4_max','resgc4_avg','resgc4_blur','resgc4_avgblur') and speed>=1.15 and gains['clean']>=-.005 and gains['blur']>=-.01 and gains['skyblur']>=-.01
    ensemble={'HP6':h}
    for n in ('D2','corrected'):
        if n in r:ensemble[n]=compare(a,triple(r['HP6'],r[n],b),triple(r['HP6'],r[n],p),d)
    result=dict(arch=arch,seed=seed,folds=list(folds),checks={k:bool(v) for k,v in check.items()},gains=gains,benefit=bool(benefit),efficiency_alternative=bool(efficiency),speed_ratio=float(speed),pass_screen=bool(all(check.values()) and (benefit or efficiency)),standalone=c,ensembles=ensemble)
    dest=O/'metrics/decisions'/arch;dest.mkdir(parents=True,exist_ok=True);write(dest/f'seed{seed}_folds{"".join(map(str,folds))}.json',result);return result
def promote(arch):
    a=rows(FOLDS);d=draw(a);r=refs();g=P['promotion'];z={str(s):load(arch,s) for s in (42,44)};b={str(s):load('D',s) for s in (42,44)};A={str(s):load('A',s) for s in (42,44)}
    for q in (z,b,A):q['mean']=meanp(q['42'],q['44'])
    checks={};effects={};results={}
    for s in ('42','44','mean'):
        p=z[s];base=b[s];c=compare(a,base,p,d);h=compare(a,blend(r['HP6'],base),blend(r['HP6'],p),d);m=c['identity']['candidate'];v=c['identity']['base'];hm=h['identity']['candidate'];hv=h['identity']['base']
        mask=a.fold.eq(4);aa=a[mask].reset_index(drop=True);q4=profile(aa,p['identity'][mask]);a4=profile(aa,A[s]['identity'][mask])
        checks[s]=dict(absolute_c0_f1=m['per_class_f1'][0]>=g['min_class0_f1'],absolute_c0_recall=m['recall'][0]>=g['min_class0_recall'],hp6_c0_f1=hm['per_class_f1'][0]>=g['min_hp6_class0_f1'],hp6_c0_recall=hm['recall'][0]>=g['min_hp6_class0_recall'],
          class6_7=all(m['per_class_f1'][i]-v['per_class_f1'][i]>=-g['max_pooled_class6_7_f1_drop'] for i in (6,7)),macro=m['macro_f1']-v['macro_f1']>=-g['max_macro_drop'],blend_macro=hm['macro_f1']-hv['macro_f1']>=-g['max_macro_drop'],
          nll=m['nll']-v['nll']<=g['max_nll_increase'],ece=m['ece15']-v['ece15']<=g['max_ece_increase'],blur=c['blur_0.7']['weighted_f1_delta']>=-g['max_blur_drop'],skyblur=c['skyblur_0.7']['weighted_f1_delta']>=-g['max_skyblur_drop'],
          fold4_c0_f1=q4['per_class_f1'][0]-a4['per_class_f1'][0]>=-g['max_fold4_class0_f1_drop_vs_matched_A'],fold4_c0_recall=q4['recall'][0]-a4['recall'][0]>=-g['max_fold4_class0_recall_drop_vs_matched_A'],fold4_ece=q4['ece15']-a4['ece15']<=g['max_fold4_ece_increase_vs_A'],
          per_fold_hp6=min(h['identity']['fold_delta'].values())>=-g['max_per_fold_hp6_drop_vs_D'],hp6_gain=h['identity']['weighted_f1_delta']>=(g['minimum_gain_vs_D_hp6'] if s=='mean' else g['each_seed_gain_min']))
        if s=='mean':checks[s]['absolute_hp6']=hm['weighted_f1']>=g['minimum_hp6_f1']
        ens={'HP6':h}
        for n in ('D2','corrected'):
            if n in r:
                e=compare(a,triple(r['HP6'],r[n],base),triple(r['HP6'],r[n],p),d);ens[n]=e;checks[s][n+'_triple_gain']=e['identity']['weighted_f1_delta']>=g['min_triple_delta'];checks[s][n+'_triple_c0']=e['identity']['candidate']['per_class_f1'][0]>=g['min_triple_class0_f1']
        checks[s]={k:bool(v) for k,v in checks[s].items()};effects[s]=h['identity']['weighted_f1_delta'];results[s]=dict(standalone=c,ensembles=ens)
        record_probs(arch+'_'+s,a,p)
        for n,pred in add_ensembles({arch+'_'+s:p},r).items():
            if n!=arch+'_'+s:record_probs(n,a,pred)
    checks['between_seed']={'mean_individual_gain':bool(np.mean([effects['42'],effects['44']])>=g['minimum_mean_individual_seed_gain_vs_D_hp6'])}
    out={'arch':arch,'pass':all(v for q in checks.values() for v in q.values()),'checks':checks,'effects':effects,'comparisons':results,'sample_sd_standalone':float(np.std([results[s]['standalone']['identity']['candidate']['weighted_f1'] for s in ('42','44')],ddof=1)),'failed':[s+':'+k for s,q in checks.items() for k,v in q.items() if not v],'scope':'new Wave10 prospective gates; no change to Wave9 decision'}
    write(O/'metrics/decisions'/arch/'promotion.json',out);return out
if __name__=='__main__':
    if sys.argv[1]=='factorial':factorial()
    elif sys.argv[1]=='screen':print(screen(sys.argv[2],int(sys.argv[3]),tuple(map(int,sys.argv[4].split(','))))['pass_screen'])
    elif sys.argv[1]=='promote':print(promote(sys.argv[2])['pass'])
    elif sys.argv[1]=='refs':
        a=rows(FOLDS);z=refs();write(O/'qualification/external_refs.json',{n:{c:profile(a,p)['weighted_f1'] for c,p in v.items()} for n,v in z.items()});print('VERIFIED REFS',list(z))
