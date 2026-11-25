"""Aggregate development-only selection, calibration and corruption diagnostics.
No test image reads and no fold0 outcomes. Historical public scores are not tuning inputs.
"""
import json,time
import numpy as np,pandas as pd
from dell_wave4_contract import ROOT,MAN,SPL,clean,sha,write_json
W=ROOT/'outputs/runs/dell/wave4';W3=W.parent/'wave3'
def main():
    p=W/'generalization_diagnostics';p.mkdir(exist_ok=False)
    m=pd.read_csv(ROOT/'outputs/manifests/data_manifest_v1.csv').query('fold != 0').copy()
    m['clean']=~m.grey&~m.blank&(m.overlay_decision=='clean')
    rows=[]
    for lab,a in m.groupby('label'):
        rows.append(dict(label=int(lab),original_dev_count=len(a),clean_count=int(a.clean.sum()),clean_retention=float(a.clean.mean()),grey_count=int(a.grey.sum()),overlay_corrupted=int((a.overlay_decision=='corrupted').sum()),uncertain=int((a.overlay_decision=='uncertain').sum()),blank=int(a.blank.sum())))
    pd.DataFrame(rows).to_csv(p/'selection_by_class.csv',index=False)
    q=pd.read_csv(W/'oof_v1/ensemble_candidates.csv').set_index('name');f=pd.read_csv(W/'oof_v1/fold_metrics.csv');s=f.groupby('name').weighted_f1.agg(['mean','std','min','max']).reset_index();s.to_csv(p/'fold_variability.csv',index=False)
    classes=pd.read_csv(W/'oof_v1/class_changes.csv');classes[classes.name.isin(['hp2','hp_dell_70','hp_dell_physical_80','dell','physical'])].to_csv(p/'per_class.csv',index=False)
    q.loc[['hp2','hp_dell_70','hp_dell_physical_80','dell','physical','old_reference'],['weighted_f1','macro_f1','nll','brier','ece15','mean_confidence','accuracy']].to_csv(p/'calibration.csv')
    a=pd.read_csv(W3/'screen_analysis/summary.csv');a[a.arm.astype(str).isin(['20','21','22','23'])].to_csv(p/'corruption_screen.csv',index=False)
    # Timings from actual received artifacts, not a new HP/X58 hardware run.
    h=ROOT/'outputs/runs/hp/received_wave3_inference_20261125'
    times=[json.loads((h/f'inference/fold{i}/HP-W3-002/metrics.json').read_text()) for i in range(1,5)]
    c=ROOT.parent/'AN2DL-Challenge-2026/outputs/runs/x58/received_wave1_fixed_schedule_20261125/fold4/X58-010_shared_c4_128_seed42/metadata.json';x=json.loads(c.read_text())
    dell=json.loads((W/'dell_inference_benchmark/provenance.json').read_text());phy=json.loads((W/'physical_inference_benchmark/provenance.json').read_text())
    estimates=[dict(model='HP C4 adapted single seed',method='received four raw reflected views time on HP (proxy for original four views)',estimated_seconds=sum(t['raw_reflections_seconds'] for t in times)*14736/2382,peak_device_mib=max(t['hardware']['peak_allocated_mib'] for t in times),measurement='historical raw inference proxy; not new Dell benchmark'),dict(model='HP D4 single seed',method='twice raw C4 proxy',estimated_seconds=2*sum(t['raw_reflections_seconds'] for t in times)*14736/2382,peak_device_mib=max(t['hardware']['peak_allocated_mib'] for t in times),measurement='extrapolation'),dict(model='Dell three-seed D4',method='64 actual raw development images shared prefix',estimated_seconds=dell['estimated_14736_seconds'],peak_device_mib=dell['peak_allocated_mib'],measurement='Dell replay benchmark'),dict(model='X58 Shared C4 ordinary',method='received 603 image ordinary inference with four internal views',estimated_seconds=14736/x['policies']['ordinary']['images_s'],peak_device_mib=None,measurement='received X58 timing; no new hardware benchmark'),dict(model='Independent physical',method='64 raw development images CPU descriptor extraction',estimated_seconds=phy['estimated_14736_seconds'],peak_device_mib=None,measurement='Dell replay benchmark')]
    pd.DataFrame(estimates).to_csv(W/'inference_cost_estimates.csv',index=False)
    write_json(p/'context.json',dict(original_dev_count=len(m),clean_dev_count=int(m.clean.sum()),grey_dev_count=int(m.grey.sum()),blank_dev_count=int(m.blank.sum()),historical_outer_f1=.7454,historical_public_f1=.6661,historical_gap=.0793,scope='historical public score recorded only, not used to tune; no new test diagnostics',limitations=['Clean validation is conditional on exclusion policy; test corruption mix and labels are unknown.','Grey evaluation labels are hypotheses.','Public subset and clean fold are different samples; cannot attribute gap causally.','No new test pixels or hidden label estimates.']))
    print(pd.DataFrame(rows).to_string(index=False));print(q.loc[['hp2','hp_dell_70','hp_dell_physical_80','dell'],['weighted_f1','nll','ece15','accuracy','mean_confidence']].to_string());print(pd.DataFrame(estimates).to_string(index=False))
if __name__=='__main__':main()
