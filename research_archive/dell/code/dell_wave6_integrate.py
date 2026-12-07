"""One-shot readiness check, private transfer, full OOF audit and predefined integration.
No polling, no fold0/test images. Use only after completion signals.
"""
import argparse,json,subprocess,shlex,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score
from dell_wave4_contract import ROOT,PC,clean,checked_probs,require,sha,write_json
from dell_wave6_audit_complete import hp_audit,x58_audit,verify_bundle
from dell_wave4_integrate import evaluate
W=ROOT/'outputs/runs/dell/wave4';G=W/'final_gate'
sys.path.insert(0,str(G))
from receive_ssh import receive
HP='andre@100.125.0.107';X='andre@100.84.65.113'
HP_ROOT='/home/andre/AN2DL-HP-foundation';X_ROOT='/home/andre/AN2DL-X58'
P='outputs/runs/hp/wave3/'
def query(host,root,code):
    remote=shlex.join(['python3','-c',code,root]);return json.loads(subprocess.check_output(['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=5',host,remote],text=True,timeout=15))
def readiness():
    h=query(HP,HP_ROOT,r"""
import json,sys
from pathlib import Path
p=Path(sys.argv[1])/'outputs/runs/hp/wave3'
s=json.loads((p/'pipeline_status.json').read_text())
a=json.loads((p/'capacity_selection.json').read_text())
configs=[['HP-W3-010',1,'cls',44]]
if a.get('promote_two_block'):configs.append(['HP-W3-011',2,'cls',42])
if a.get('promote_combined'):configs.append(['HP-W3-020',1,'cls_radial',42])
def done(k):
 e,b,pool,seed=k
 return all(all((p/'train'/f'{e}_b{b}_{pool}_fold{f}_seed{seed}'/n).is_file() for n in ('final.pt','config.json','history.json','metrics.json','logits.npz','probabilities.csv')) for f in range(1,5)) and all((p/'train_oof'/f'{e}_b{b}_{pool}_seed{seed}'/n).is_file() for n in ('metrics.json','probabilities.csv'))
ready=s.get('stage')=='primary_complete' and (p/'train_oof/three_seed_ensemble/metrics.json').is_file() and all(done(k) for k in configs)
print(json.dumps(dict(ready=ready,status=s,configs=configs,capacity=a)))
""")
    x=query(X,X_ROOT,r"""
import json,sys
from pathlib import Path
p=Path(sys.argv[1])/'outputs/runs/x58/wave2';r=p/'raw/shared_fold3_seed42';b=p/'fixed/shared_fold3_seed42'
ready=all((r/n).is_file() for n in ('last.pt','config.json','history.json','architecture_source.json')) and all((b/n).is_file() for n in ('metadata.json','ordinary.csv'))
if ready:
 m=json.loads((b/'metadata.json').read_text());ready=m['checkpoint_epoch']==80
print(json.dumps(dict(ready=ready)))
""")
    return dict(hp=h,x58=x)
def main():
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');p.add_argument('--collect-and-integrate',action='store_true');a=p.parse_args();require(a.check!=a.collect_and_integrate,'select one action')
    status=readiness();print(json.dumps(status,indent=2),flush=True)
    if a.check:return
    require(status['hp']['ready'] and status['x58']['ready'],'priority artifacts incomplete; stop without polling')
    hpdir=G/'hp_complete_priority';xdir=G/'x58_completed_fold3'
    if not hpdir.exists():
        files=[P+'pipeline_status.json',P+'capacity_selection.json',P+'train_oof/three_seed_ensemble/probabilities.csv',P+'train_oof/three_seed_ensemble/metrics.json']
        for e,b,pool,seed in status['hp']['configs']:
            for f in range(1,5):
                r=P+f'train/{e}_b{b}_{pool}_fold{f}_seed{seed}/'
                files.extend(r+n for n in ('final.pt','config.json','history.json','metrics.json','logits.npz','probabilities.csv'))
            r=P+f'train_oof/{e}_b{b}_{pool}_seed{seed}/';files.extend(r+n for n in ('metrics.json','probabilities.csv'))
        files+=['src/hp_wave3_train.py','src/hp_wave2_train.py','src/hp_wave2.py','src/hp_foundation.py']
        receive(HP,HP_ROOT,files,hpdir)
    if not xdir.exists():
        r='outputs/runs/x58/wave2/raw/shared_fold3_seed42/';b='outputs/runs/x58/wave2/fixed/shared_fold3_seed42/'
        receive(X,X_ROOT,[r+n for n in ('last.pt','config.json','history.json','architecture_source.json')]+[b+n for n in ('metadata.json','ordinary.csv')],xdir)
    verify_bundle(hpdir);verify_bundle(xdir)
    d=clean().query('fold != 0').reset_index(drop=True);hp42=checked_probs(W/'oof_v1/hp2.csv',d.id,d);hp43,h43=hp_audit(d)
    models={'hp_seed42':hp42,'hp_seed43':hp43};prov={'hp_seed43':h43}
    for e,b,pool,seed in status['hp']['configs']:
        pr,meta=hp_audit(d,hpdir,e,b,pool,seed)
        n='hp_seed44' if seed==44 else ('hp_two_block' if b==2 else 'hp_cls_radial');models[n]=pr;prov[n]=meta
    models['hp_three_seed']=(hp42+hp43+models['hp_seed44'])/3
    reported=checked_probs(hpdir/P/'train_oof/three_seed_ensemble/probabilities.csv',d.id,d);require(np.allclose(reported,models['hp_three_seed'],atol=1e-6),'HP three-seed aggregation')
    xprov=x58_audit(d,complete=True)
    files=[G/'x58_completed_folds12'/f'outputs/runs/x58/wave2/fixed/shared_fold{f}_seed42/ordinary.csv' for f in (1,2)]
    files += [xdir/'outputs/runs/x58/wave2/fixed/shared_fold3_seed42/ordinary.csv',ROOT.parent/'AN2DL-Challenge-2026/outputs/runs/x58/received_wave1_fixed_schedule_20261125/fold4/X58-010_shared_c4_128_seed42/ordinary.csv']
    xp=pd.concat([pd.read_csv(x) for x in files]);require(xp.id.is_unique and set(xp.id)==set(d.id),'complete X58 ids')
    x=xp.set_index('id').loc[d.id,PC].to_numpy()
    scores={k:f1_score(d.label,q.argmax(1),average='weighted') for k,q in models.items()}
    maxf=max(scores.values());near=[k for k,v in scores.items() if maxf-v<=.002]
    complexity={'hp_seed42':1,'hp_seed43':1,'hp_seed44':1,'hp_two_block':1.2,'hp_cls_radial':1.05,'hp_three_seed':1.3}
    chosen=min(near,key=lambda k:(complexity[k],-scores[k]))
    pr={**models,'hp':models[chosen],'x58':x,'dell':checked_probs(W/'oof_v1/dell.csv',d.id,d),'physical':checked_probs(W/'oof_v1/physical.csv',d.id,d)}
    plan=json.loads((G/'complete_artifact_comparison_plan.json').read_text());arms={k:{k:1.} for k in pr};arms.update(plan['weights'])
    evaluate(W.parent/'wave6'/'complete_oof_final_grid',d,pr,arms,'hp',reps=2000)
    write_json(W.parent/'wave6'/'complete_artifact_provenance.json',dict(hp_reference=chosen,hp_individual_scores=scores,hp=prov,x58=xprov,scope='complete development OOF exploratory predefined grid; no outer or test access'))
if __name__=='__main__':main()
