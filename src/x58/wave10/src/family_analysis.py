"""Exposure-matched family study: strictly pooled held-out predictions and paired contrasts."""
from family_train import *
from w10_analysis import compare,profile,draw,refs,blend,triple,meanp,rows,load
def completed(arm,fr,seed):
    return all((runpath(arm,fr,seed,f)/'benchmark.json').exists() for f in FOLDS)
def load_family(arm,fr,seed):
    z={};exposure=[]
    for f in FOLDS:
        d=runpath(arm,fr,seed,f);m=j(d/'metadata.json');b=j(d/'benchmark.json');a,v,va=roster(f)
        assert m['status']=='complete' and sha(d/'last.pt')==b['checkpoint_sha256']==m['checkpoint_sha256']
        assert sha(d/'history.json')==m['history_sha256'] and sha(d/'eval_membership.csv')==b['eval_membership_sha256']
        assert m['config']['arm']==arm and m['config']['fraction']==fr and m['config']['seed']==seed and m['config']['fold']==f
        assert m['total_images']==120*len(a) and m['optimizer_updates']==80*math.ceil(len(a)/32)
        assert m['config']['protocol_sha256']==sha(FV/'configs/protocol.json')
        assert pd.read_csv(d/'train_membership.csv').equals(a)
        assert pd.read_csv(d/'labeled_membership.csv').reset_index(drop=True).equals(a.iloc[labeled_indices(a,fr,seed,f)].reset_index(drop=True))
        assert pd.read_csv(d/'derivative_membership.csv').equals(v) and pd.read_csv(d/'eval_membership.csv').equals(va[C])
        assert set(b['conditions'])==set(CONDS)
        for c,record in b['conditions'].items():
            q=d/'benchmark'/f'{c}.csv';assert sha(q)==record['sha256']
            z.setdefault(c,[]).append(wc.check_probs(pd.read_csv(q),va))
        h=j(d/'history.json');vc=Counter()
        for ep in h:vc.update(ep['view_counts'])
        exposure.append(dict(fold=f,train_families=len(a),label_families=m['config']['label_n'],effective_label_fraction=m['config']['effective_label_fraction'],
            images=m['total_images'],labeled_images=m['labeled_images'],unlabeled_images=m['unlabeled_images'],
            updates=m['optimizer_updates'],view_counts=dict(vc),elapsed_s=m['elapsed_s'],
            images_per_training_second=m['total_images']/sum(x['train_s'] for x in h),
            phase1_peak_mib=max(x['peak_allocated_mib'] for x in h if x['phase']==1),
            phase2_peak_mib=max(x['peak_allocated_mib'] for x in h if x['phase']==2)))
    return {k:np.concatenate(v) for k,v in z.items()},exposure
def subgroup(a,base,cand,mask,d):
    y=a.label.to_numpy();b=base.argmax(1)==y;c=cand.argmax(1)==y
    ix,w=d
    def group_sum(x):return np.bincount(ix,weights=x.astype(float),minlength=w.shape[1])
    out={}
    for name,sel in [('all',mask),('class0',mask&(y==0)),('class6',mask&(y==6)),('class7',mask&(y==7))]:
        n=int(sel.sum())
        if not n:continue
        denom=w@group_sum(sel);num=w@group_sum(sel*(c.astype(int)-b.astype(int)))
        ok=denom>0;boots=num[ok]/denom[ok]
        out[name]=dict(n=n,base_correct=int((b&sel).sum()),candidate_correct=int((c&sel).sum()),rescued=int((~b&c&sel).sum()),harmed=int((b&~c&sel).sum()),
          accuracy_delta=float((c[sel].astype(float)-b[sel]).mean()),ci95=ci(boots) if len(boots) else None)
    return out
def gate(result):
    g=FP['gates'];i=result['standalone']['identity'];b=i['base'];m=i['candidate'];h=result['HP6']['identity']
    guards=dict(class0_f1=m['per_class_f1'][0]-b['per_class_f1'][0]>=-g['class0_drop_max'],
      class0_recall=m['recall'][0]-b['recall'][0]>=-g['class0_drop_max'],
      class6_7=all(m['per_class_f1'][k]-b['per_class_f1'][k]>=-g['class6_7_drop_max'] for k in (6,7)),
      macro=m['macro_f1']-b['macro_f1']>=-g['macro_drop_max'],
      blur=all(result['standalone'][c]['weighted_f1_delta']>=-g['blur_drop_max'] for c in ('blur_0.7','skyblur_0.7','blur_1.5')),
      ece=m['ece15']-b['ece15']<=g['ece_increase_max'],nll=m['nll']-b['nll']<=g['nll_increase_max'])
    benefit=i['weighted_f1_delta']>=g['clean_gain'] or h['weighted_f1_delta']>=g['hp6_gain']
    return dict(guards={k:bool(v) for k,v in guards.items()},practical_gain=bool(benefit),pass_screen=bool(benefit and all(guards.values())))
def analyze(fr):
    a=rows(FOLDS);d=draw(a);r=refs();cohort=pd.read_csv(FV/'qualification/shared_errors.csv');assert cohort[C].equals(a[C])
    mask=cohort.shared_wrong.to_numpy(dtype=bool);z={};ex={};met={};contrasts={};gates={}
    for arm in ARMS:
        for seed in (42,44):
            if completed(arm,fr,seed):
                key=f'{arm}_{seed}';z[key],ex[key]=load_family(arm,fr,seed)
        if all(f'{arm}_{s}' in z for s in (42,44)):z[f'{arm}_mean']=meanp(z[f'{arm}_42'],z[f'{arm}_44'])
    pairs=[('clean',arm) for arm in ARMS if arm!='clean']+[('synthetic','real'),('ssl_synthetic','ssl_real'),('synthetic','ssl_synthetic'),('real','ssl_real'),('ssl_synthetic','ssl_overlay')]
    for key,p in z.items():
        variants={'standalone':p,'HP6':blend(r['HP6'],p)}
        for n in ('D2','corrected'):
            if n in r:variants[n]=triple(r['HP6'],r[n],p)
        met[key]={k:model_metrics(a,v) for k,v in variants.items()}
        for n,v in variants.items():
            for c,q in v.items():save_probs(FV/'metrics/oof'/f'p{fraction_id(fr)}'/key/n/f'{c}.csv',a,q)
    for seed in ('42','44','mean'):
        for b,c in pairs:
            u,v=f'{b}_{seed}',f'{c}_{seed}'
            if u not in z or v not in z:continue
            pb,pc=z[u],z[v];h0=blend(r['HP6'],pb);h1=blend(r['HP6'],pc)
            rr={'standalone':compare(a,pb,pc,d),'HP6':compare(a,h0,h1,d),
                'shared_error_standalone':subgroup(a,pb['identity'],pc['identity'],mask,d),
                'shared_error_hp6':subgroup(a,h0['identity'],h1['identity'],mask,d),
                'other_standalone':subgroup(a,pb['identity'],pc['identity'],~mask,d)}
            for n in ('D2','corrected'):
                if n in r:
                    p0=triple(r['HP6'],r[n],pb);p1=triple(r['HP6'],r[n],pc)
                    rr[n]=compare(a,p0,p1,d);rr['shared_error_'+n]=subgroup(a,p0['identity'],p1['identity'],mask,d)
            key=f'{u}__vs__{v}';contrasts[key]=rr
            if b=='clean':gates[key]=gate(rr)
    refD=meanp(load('D',42),load('D',44))
    recovered={}
    for key,p in z.items():
        recovered[key]=subgroup(a,refD['identity'],p['identity'],mask,d)
    variability={arm:dict(seed42=met[arm+'_42']['standalone']['identity']['pooled']['weighted_f1'],seed44=met[arm+'_44']['standalone']['identity']['pooled']['weighted_f1'],
        sample_sd=float(np.std([met[f'{arm}_{s}']['standalone']['identity']['pooled']['weighted_f1'] for s in (42,44)],ddof=1))) for arm in ARMS if arm+'_mean' in z}
    out=dict(fraction=fr,utc=now(),models=met,exposure=ex,contrasts=contrasts,practical_gates=gates,shared_error_rows=int(mask.sum()),
        recovery_vs_archived_D=recovered,between_seed=variability,scope='reused strict development; paired family bootstrap conditional on models; exploratory multiple comparisons; no learned ensemble or final authorization')
    write(FV/'metrics'/f'p{fraction_id(fr)}.json',out);return out

def report():
    lines=['# Family-view and label-efficiency study','', 'Frozen ResGC4/N2 anchor, strict development only. All comparisons use equal image presentations and optimizer updates within a fold; reduced-label CE repeats the labeled family subset, while SSL phase 1 accesses all eligible train-side families without class targets. This isolates label efficiency, not reduced image access. No claim of extra independent galaxies.','']
    audit=j(FV/'qualification/audit.json');lines+=['## Membership audit',f"- Clean anchors: {audit['anchors']}; verified gray derivatives: {audit['retained_by_kind']['grey']} in {audit['retained_families']['grey']} families.",f"- Overlay derivatives: {audit['retained_by_kind']['overlay']} in {audit['retained_families']['overlay']} families; exploratory only.",f"- Frozen common-error cohort: {audit['shared_error_rows']} strict held-out rows.",'']
    for fr in (1.,.5,.25):
        p=FV/'metrics'/f'p{fraction_id(fr)}.json'
        if not p.exists():continue
        z=j(p);lines += [f'## {fraction_id(fr)}% label fraction','', '| Arm | Standalone F1 | Macro F1 | HP6 blend | HP6+D2 | Class 0 F1 | Common-error rescues vs D |','|---|---:|---:|---:|---:|---:|---:|']
        for name,met in z['models'].items():
            m=met['standalone']['identity']['pooled'];h=met['HP6']['identity']['pooled'];t=met.get('D2',{}).get('identity',{}).get('pooled',{}).get('weighted_f1')
            rr=z['recovery_vs_archived_D'][name]['all']
            lines.append(f"| {name} | {m['weighted_f1']:.6f} | {m['macro_f1']:.6f} | {h['weighted_f1']:.6f} | {t:.6f} | {m['per_class_f1'][0]:.4f} | {rr['candidate_correct']}/{rr['n']} |")
        lines+=['','Matched gates:']
        for k,g in z['practical_gates'].items():lines.append(f"- {k}: practical gain={g['practical_gain']}, all guards={all(g['guards'].values())}, screen={g['pass_screen']}.")
        lines.append('')
    st=FV/'status.json'
    if st.exists():lines+=['## Controller state','',json.dumps(j(st),indent=2)]
    lines+=['','No independent final-fit authorization; overlays cannot be promoted from this underpowered arm. The original Wave10 architecture gates remain binding for any later deployment proposal.']
    (FV/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='analyze':analyze(float(sys.argv[2]))
    elif sys.argv[1]=='report':report()
    else:raise ValueError(sys.argv)
