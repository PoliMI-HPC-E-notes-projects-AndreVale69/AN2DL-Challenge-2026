"""Exploratory fixed pooling comparison; no OOF-fitted weights/calibration."""
from pathlib import Path
import json,time
import numpy as np,pandas as pd
from dell_wave3_ensemble import W,HP,ref,align,sha,score,evaluate,write
def main():
    d=ref();base=W/'ensemble_reference_v1';p=W/'fixed_pooling';p.mkdir(exist_ok=False);t=time.perf_counter()
    probs={n:align(pd.read_csv(base/f'{n}_oof.csv'),d) for n in ('hp','image','hybrid','physical')}
    refp=np.mean([probs[n] for n in ('hp','hybrid','physical')],axis=0)
    probs['reference']=refp
    # Fixed logarithmic pooling, no fitted parameters. Clip only to prevent log(0).
    lp=np.mean([np.log(np.maximum(probs[n],1e-12)) for n in ('hp','hybrid','physical')],axis=0)
    q=np.exp(lp-lp.max(1,keepdims=True));probs['geometric_equal']=q/q.sum(1,keepdims=True)
    # Fixed hierarchy: one family vote from HP, average HP 004/004b equally.
    # Candidate shares the same pretrained encoder; retain total HP family weight.
    hp=HP/'oof_HP-W2-004b_base_radial_views_seed42.csv';alt=align(pd.read_csv(hp),d)
    for f in range(1,5):
        m=json.loads((HP/f'rotation/HP-W2-004b_fold{f}/metrics.json').read_text())
        assert m['fold']==f and np.isclose(score(d.label[d.fold==f],alt[d.fold==f])['weighted_f1'],m['weighted_f1'])
    probs['hp_family']=.5*(probs['hp']+alt)
    arms={'reference':['reference'],'geometric_equal':['geometric_equal'],'hp_family_hybrid_physical':['hp_family','hybrid','physical'],'hp_physical':['hp','physical'],'hybrid_physical':['hybrid','physical'],'hp_hybrid':['hp','hybrid']}
    evaluate(p,d,probs,arms,500,[('reference',k) for k in arms if k!='reference'])
    write(p/'config.json',dict(method='fixed equal arithmetic/geometric pooling; no fitted weights; retrospective exploratory',alt_hp_sha256=sha(hp),base_config_sha256=sha(base/'config.json'),seconds=time.perf_counter()-t))
if __name__=='__main__':main()
