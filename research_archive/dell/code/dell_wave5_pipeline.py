"""Predeclared, bounded Wave 5 plan. Screen on fold4; at most two consistency
configurations rotate over folds1..4. Never use leaderboard or test data.
Learning curves compare fixed epochs and fixed update budgets, clean-only.
"""
import json,time
from pathlib import Path
import numpy as np,pandas as pd
from dell_wave4_contract import PC,COLS,require,sha,write_json
from dell_wave5_train import O,train,qualify,stats,nested_subsets,partition
SCREEN=[('DELL-W5-001','clean',0.),('DELL-W5-002','supervised',.3),
        ('DELL-W5-003_l01','embedding',.1),('DELL-W5-003_l03','embedding',.3),('DELL-W5-003_l10','embedding',1.),
        ('DELL-W5-004_l01','prediction',.1),('DELL-W5-004_l03','prediction',.3),('DELL-W5-004_l10','prediction',1.),
        ('DELL-W5-006_augmentation','augmentation',.3)]
def path(n,f):return O/'runs'/f'{n}_fold{f}_seed42'
def metric(n,f):return json.loads((path(n,f)/'metrics.json').read_text())
def pred(n,f):return pd.read_csv(path(n,f)/'clean_predictions.csv')
def boot(a,b,reps=2000):
    a=a.sort_values('id').reset_index(drop=True);b=b.sort_values('id').reset_index(drop=True)
    require(a[COLS].equals(b[COLS]),'paired IDs/labels/groups')
    y=a.label.to_numpy();pa=a[PC].to_numpy().argmax(1);pb=b[PC].to_numpy().argmax(1)
    groups=[v.to_numpy() for _,v in a.groupby('group').groups.items()]
    def f(y,p):
        z=np.bincount(y*10+p,minlength=100).reshape(10,10);n=z.sum(1);den=n+z.sum(0);v=np.divide(2*z.diagonal(),den,out=np.zeros(10),where=den>0)
        return np.array([(v*n).sum()/len(y),v.mean()])
    rg=np.random.default_rng(42);d=[]
    for _ in range(reps):
        ix=np.concatenate([groups[i] for i in rg.integers(0,len(groups),size=len(groups))]);d.append(f(y[ix],pb[ix])-f(y[ix],pa[ix]))
    point=f(y,pb)-f(y,pa);ci=np.quantile(d,[.025,.975],axis=0)
    return dict(weighted_delta=float(point[0]),weighted_ci95=ci[:,0].tolist(),macro_delta=float(point[1]),macro_ci95=ci[:,1].tolist(),groups=len(groups),bootstrap_reps=reps,seed=42,interpretation='nominal unadjusted paired group percentile interval; screening and rotation reuse development folds')
def summarize(n,m):
    return dict(name=n,weighted_f1=m['clean']['weighted_f1'],macro_f1=m['clean']['macro_f1'],clean_nll=m['clean']['nll'],clean_ece=m['clean']['ece15'],grey_hypothesized_weighted_f1=m['grey_hypothesized']['weighted_f1'],grey_supplied_weighted_f1=m['grey_supplied']['weighted_f1'],synthetic_weighted_f1=m['synthetic']['weighted_f1'],pair_cosine=m['pair_cosine_identity'],pair_agreement=m['pair_prediction_agreement'],training_seconds=m['training_seconds'],evaluation_seconds=m['evaluation_seconds'],peak_xpu_mib=m['peak_xpu_mib'],optimizer_updates=m['optimizer_updates'],clean_exposure=m['clean_exposure'],aux_exposure=m['aux_exposure'])
def protect():
    files=json.loads((O/'protected_sha256.json').read_text())
    from dell_wave4_contract import ROOT
    require(all(sha(ROOT/p)==h for p,h in files.items()),'protected artifact changed')
def complete(A,n,k,l,f=4,fraction=1.,budget='epochs'):
    # No automatic overwrite or partial resume. A completed matching run can be
    # reused after explicit rerun; revalidate scope and bytes before accepting.
    p=path(n,f)
    if p.exists():
        require((p/'metrics.json').exists(),'partial run exists; explicit review needed: '+str(p))
        m=metric(n,f);c=json.loads((p/'config.json').read_text())
        require((c['name'],c['kind'],c['lambda_'],c['fold'],c['fraction'],c['budget'])==(n,k,l,f,fraction,budget),'existing configuration mismatch')
        require(sha(p/'last.pt')==m['checkpoint_sha256'] and sha(p/'clean_predictions.csv')==m['prediction_sha256'],'existing output checksum')
        return m
    return train(A,n,k,l,f,42,fraction,budget)
def run(A):
    protect();require('Ran 26 tests' in (O/'equivalence_reference.log').read_text() and '\nOK\n' in (O/'equivalence_reference.log').read_text(),'equivalence gate')
    require(json.loads((O/'pair_pixel_audit_report.json').read_text())['all_pass'],'pixel gate')
    if not (O/'objective_smoke.json').exists():qualify(A)
    smoke=json.loads((O/'objective_smoke.json').read_text());require(all(r['detached'] and r['finite_gradient'] and r['updated'] and r['frozen_and_bn_unchanged'] and r['eval_ids_disjoint'] for r in smoke),'objective smoke')
    # Predeclare the three strengths; raw initial terms from smoke give an
    # interpretable scale, not a retrospective selection on evaluation labels.
    write_json(O/'strength_rationale.json',dict(grid=[.1,.3,1.],initial_loss_components=smoke,reason='0.1 low, 0.3 moderate and 1 full group-normalized auxiliary weight; inspect raw and weighted histories. Not calibrated from evaluation scores.'))
    allarms=list(SCREEN);rows=[]
    for n,k,l in SCREEN:
        m=complete(A,n,k,l);rows.append(summarize(n,m));pd.DataFrame(rows).to_csv(O/'fold4_screening.csv',index=False)
    baseline=rows[0]
    def passes(r):return r['weighted_f1']-baseline['weighted_f1']>=.005 and r['macro_f1']>=baseline['macro_f1']
    if any(passes(r) for r in rows if '003_' in r['name']) and any(passes(r) for r in rows if '004_' in r['name']):
        n,k,l='DELL-W5-005_combined','combined',.3;allarms.append((n,k,l));rows.append(summarize(n,complete(A,n,k,l)));pd.DataFrame(rows).to_csv(O/'fold4_screening.csv',index=False)
    comparison=[]
    for row in rows[1:]:
        comparison.append(dict(name=row['name'],**boot(pred(SCREEN[0][0],4),pred(row['name'],4))))
    pd.DataFrame(comparison).to_json(O/'fold4_group_bootstrap.json',orient='records',indent=2)
    # Independent historical comparator, not automatically the matched control.
    hist=pd.read_csv(O.parent/'wave3/adaptive_confirmation/seed42_oof.csv').query('fold == 4')
    oldmean=pd.read_csv(O.parent/'wave3/adaptive_confirmation/seed_mean_oof.csv').query('fold == 4')
    write_json(O/'historical_reference_comparison.json',dict(seed42=stats(hist.label,hist[PC].to_numpy()),three_seed=stats(oldmean.label,oldmean[PC].to_numpy()),matched_vs_seed42=boot(hist,pred(SCREEN[0][0],4)),max_probability_delta=float(np.max(abs(hist.sort_values('id')[PC].to_numpy()-pred(SCREEN[0][0],4).sort_values('id')[PC].to_numpy())))))
    eligible=sorted([r for r in rows if any(x in r['name'] for x in ('003_','004_','005_')) and passes(r)],key=lambda r:(-r['weighted_f1'],-r['macro_f1'],r['name']))[:2]
    selected=[r['name'] for r in eligible]
    write_json(O/'promotion.json',dict(selected=selected,criterion='fold4 weighted gain >= .005 and macro nondecrease, max two, ranked weighted then macro; exploratory',baseline=baseline,screening=rows,combined_run=any('005_' in x[0] for x in allarms)))
    rotate=[]
    if selected:
        arms=[SCREEN[0]]+[x for x in allarms if x[0] in selected]
        for n,k,l in arms:
            for f in (1,2,3):complete(A,n,k,l,f)
            q=pd.concat([pred(n,f) for f in (1,2,3,4)],ignore_index=True).sort_values('id').reset_index(drop=True)
            require(q[COLS].equals(A[0][COLS]),'complete OOF IDs')
            q.to_csv(O/f'{n}_oof.csv',index=False)
            m=stats(q.label,q[PC].to_numpy());r=dict(name=n,**m)
            if n!=SCREEN[0][0]:r['matched_bootstrap']=boot(pd.read_csv(O/f'{SCREEN[0][0]}_oof.csv'),q)
            rotate.append(r)
        write_json(O/'rotating_oof.json',rotate)
    else:write_json(O/'rotating_oof.json',dict(selected=[],reason='No consistency configuration passed predeclared clean generalization promotion gate. No further folds for nonpromoted configurations.'))
    # Nested group-aware learning curves; fixed epoch and fixed full-data update
    # count are distinct controls. The 100% clean-only baseline is identical.
    d,p,*_=A;tr,_=partition(d,p,4);subsets=nested_subsets(d,tr,42);learn=[]
    for f,ix in subsets.items():
        dd=d.iloc[ix];dd[COLS].to_csv(O/f'learning_subset_{int(f*100)}.csv',index=False)
    for budget in ('epochs','updates'):
        for f in (.25,.5,.75,1.):
            n=SCREEN[0][0] if f==1. else f'DELL-W5-LC{int(f*100)}_{budget}'
            m=complete(A,n,'clean',0.,4,f,'epochs' if f==1. else budget)
            learn.append(dict(fraction=f,budget=budget,actual_rows=len(subsets[f]),actual_groups=int(d.iloc[subsets[f]].group.nunique()),**summarize(n,m)))
            pd.DataFrame(learn).to_csv(O/'learning_curves.csv',index=False)
    protect()
    write_json(O/'pipeline_complete.json',dict(status='DEVELOPMENT_COMPLETE',screening_arms=len(rows),promoted=selected,rotating_oof=rotate,learning_curves=learn,no_outer_eval=True,no_test_images=True,no_submission=True,protected_verified=True))
    print('WAVE5 DEVELOPMENT COMPLETE',selected,flush=True)
