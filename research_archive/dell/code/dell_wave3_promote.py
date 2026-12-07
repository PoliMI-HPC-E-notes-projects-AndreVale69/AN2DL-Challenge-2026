"""Sequential, predeclared promotion after the seven fold4 screens.
No model selection on fold0. All selected development comparisons exploratory.
"""
import json,sys,time,subprocess
from pathlib import Path
import numpy as np,pandas as pd
from dell_wave3_ensemble import ROOT,W,ref,align,save,score,evaluate,write,sha
def run(arm,fold,seed):
    script='dell_wave3_seed_train.py' if arm=='010i' else 'dell_wave3_train.py'
    print('RUN',arm,fold,seed,flush=True)
    subprocess.run([sys.executable,'-u',str(ROOT/'src'/script),'--arms',arm,'--fold',str(fold),'--seed',str(seed),'--epochs','12'],cwd=ROOT,check=True)
def file(arm,fold,seed):return W/f'DELL-W3-{arm}_fold{fold}_seed{seed}_ep12'
def metric(arm,fold=4,seed=42):return json.loads((file(arm,fold,seed)/'metrics.json').read_text())
def collect(arm,seed,view,d):
    rows=[]
    for f in (1,2,3,4):
        p=file(arm,f,seed);m=metric(arm,f,seed);assert m['config']['fold']==f and m['config']['seed']==seed
        tr=pd.read_csv(p/'train_ids.csv');assert not set(tr.group)&set(d[d.fold==f].group)
        q=pd.read_csv(p/f'{view}_predictions.csv');align(q,d[d.fold==f].reset_index(drop=True));rows.append(q)
    return align(pd.concat(rows),d)
def main():
    t=time.perf_counter();d=ref();path=W/'adaptive_confirmation';path.mkdir(exist_ok=True)
    subprocess.run([sys.executable,str(ROOT/'src/dell_wave3_screen_analysis.py')],cwd=ROOT,check=True)
    rot=W/'rotation_inference';base=W/'ensemble_reference_v1';folds=pd.read_csv(rot/'fold_metrics.csv')
    get=lambda n:align(pd.read_csv(rot/f'{n}_oof.csv'),d)
    baseline=get('image_d4');hybrid_base=get('hybrid_d4')
    base_h4=folds[(folds.name=='hybrid_d4')&(folds.fold==4)].iloc[0]
    reg=[(a,metric(a)) for a in ('011','012','013')]
    cor=[(a,metric(a)) for a in ('020','021','022','023')]
    screen=[]
    for a,m in reg+cor:screen.append(dict(arm=a,single=m['single']['weighted_f1'],macro=m['single']['macro_f1'],c4=m['c4']['weighted_f1'],d4=m.get('d4',{}).get('weighted_f1'),synthetic=m.get('synthetic',{}).get('weighted_f1'),seconds=m['seconds']))
    pd.DataFrame(screen).to_csv(path/'fold4_screen.csv',index=False)
    # Thresholds defined before observing screen scores, not statistical tests.
    eligible=[(a,m) for a,m in reg if m['d4']['weighted_f1']>=base_h4.weighted_f1+.01 and m['d4']['macro_f1']>=base_h4.macro_f1]
    selected=max(eligible,key=lambda z:z[1]['d4']['weighted_f1'])[0] if eligible else None
    c0=cor[0][1];eligible_c=[(a,m) for a,m in cor[1:] if m['single']['weighted_f1']>=c0['single']['weighted_f1']+.015 and m['synthetic']['weighted_f1']>=c0['synthetic']['weighted_f1']]
    corrected=max(eligible_c,key=lambda z:z[1]['single']['weighted_f1'])[0] if eligible_c else None
    decision=dict(regularized=selected,corrected=corrected,gates='regularized D4 +.01 vs Wave2 hybrid D4 fold4 with macro nondecrease; corruption clean single +.015 vs matched group-balanced clean and synthetic F1 nondecrease',baseline_hybrid_fold4=float(base_h4.weighted_f1),seed_selection='highest pooled D4 among existing image baseline and promoted regularized hybrid, require >=.005 improvement to replace baseline; corrected-data confirmation separate due different inference protocol',limitations='post-screen model selection on development, no final unbiased claims')
    write(path/'selection.json',decision);print(decision,flush=True)
    probs={'image_d4_seed42':baseline,'hybrid_d4_seed42':hybrid_base}
    seed_arm='010i';seed_view='d4';seed42=baseline
    if selected:
        for f in (1,2,3):run(selected,f,42)
        q=collect(selected,42,'d4',d);probs['promoted_regularized']=q
        save(path/'promoted_regularized_oof.csv',d,q)
        if score(d.label,q)['weighted_f1']>=score(d.label,baseline)['weighted_f1']+.005:
            seed_arm=selected;seed42=q
    if corrected:
        for a in ('020',corrected):
            for f in (1,2,3):run(a,f,42)
            probs['corruption_'+a]=collect(a,42,'single',d)
        save(path/'corruption_clean_oof.csv',d,probs['corruption_020']);save(path/'corruption_selected_oof.csv',d,probs['corruption_'+corrected])
    decision['seed_arm']=seed_arm;write(path/'selection.json',decision)
    probs['seed42']=seed42
    for seed in (43,44):
        for f in (1,2,3,4):run(seed_arm,f,seed)
        probs[f'seed{seed}']=collect(seed_arm,seed,seed_view,d)
    hp=align(pd.read_csv(base/'hp_oof.csv'),d);physical=align(pd.read_csv(base/'physical_oof.csv'),d)
    probs.update(hp=hp,physical=physical,seed_mean=np.mean([probs[f'seed{k}'] for k in (42,43,44)],axis=0))
    arms={n:[n] for n in probs};arms['hp_seed_mean_physical']=['hp','seed_mean','physical'];arms['hp_seed42_physical']=['hp','seed42','physical']
    pairs=[('seed42','seed_mean'),('hp_seed42_physical','hp_seed_mean_physical')]
    if selected:pairs.append(('hybrid_d4_seed42','promoted_regularized'))
    if corrected:pairs.append(('corruption_020','corruption_'+corrected))
    evaluate(path,d,probs,arms,1000,pairs)
    v=[score(d.label,probs[f'seed{k}'])['weighted_f1'] for k in (42,43,44)]
    write(path/'seed_variance.json',dict(arm=seed_arm,seed_results=v,mean=float(np.mean(v)),sample_sd=float(np.std(v,ddof=1)),equal_seed_ensemble=score(d.label,probs['seed_mean']),seconds=time.perf_counter()-t))
    log=ROOT/'src/RESEARCH_LOG_DELL.md'
    marker="## Wave 3 adaptive confirmation and seed completion"
    if marker not in log.read_text():
        with log.open('a') as f:
            f.write("\n"+marker+"\n\n"+json.dumps(decision,indent=2)+"\n\nCompleted OOF metrics:\n")
            f.write((path/'summary.csv').read_text()+"\nPaired bootstrap:\n"+(path/'bootstrap.csv').read_text()+"\nSeed variance:\n"+(path/'seed_variance.json').read_text()+"\n")
    subprocess.run([sys.executable,str(ROOT/'src/dell_wave3_notebook.py')],cwd=ROOT,check=True)
    print('COMPLETE',v,flush=True)
if __name__=='__main__':main()
