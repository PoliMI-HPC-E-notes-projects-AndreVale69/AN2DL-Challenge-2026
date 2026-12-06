"""Stage B analysis: per model x condition metrics vs identity, paired group bootstrap."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from ps_metrics import metrics, paired_bootstrap, mf1
from ps_stageB import conditions
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
O = Path(__file__).resolve().parents[1]; P = O / 'results/stageB_probs'
ids = pd.read_csv(O / 'results/stageB_ids.csv'); y = ids.label.to_numpy(); g = ids.group.to_numpy()
rows = []; full = {}
for model in ['dell', 'hp', 'x58', 'ens_hp70_dell30']:
    def load(c):
        if model == 'ens_hp70_dell30':
            return .7 * np.load(P / f'hp__{c}.npy') + .3 * np.load(P / f'dell__{c}.npy')
        return np.load(P / f'{model}__{c}.npy')
    try: p0 = load('identity')
    except FileNotFoundError: continue
    for c in conditions():
        try: p = load(c)
        except FileNotFoundError: continue
        r = metrics(y, p, p0); full[f'{model}|{c}'] = r
        b = paired_bootstrap(y, p0.argmax(1), p.argmax(1), g, reps=1000) if c != 'identity' else dict(delta=0., ci95=[0., 0.], p_le_0=np.nan)
        bm = paired_bootstrap(y, p0.argmax(1), p.argmax(1), g, fn=mf1, reps=1000) if c != 'identity' else dict(delta=0., ci95=[0., 0.])
        rows.append(dict(model=model, condition=c, weighted_f1=r['weighted_f1'], d_wf1=b['delta'], d_wf1_lo=b['ci95'][0], d_wf1_hi=b['ci95'][1],
                         macro_f1=r['macro_f1'], d_mf1=bm['delta'], accuracy=r['accuracy'], consistency=r.get('consistency', 1.), mean_tv=r.get('mean_tv', 0.),
                         mean_conf=r['mean_conf'], nll=r['nll'], right_to_wrong=r.get('right_to_wrong', 0), wrong_to_right=r.get('wrong_to_right', 0),
                         **{f'f1_c{k}': v for k, v in enumerate(r['per_class_f1'])}))
R = pd.DataFrame(rows); R.to_csv(O / 'results/stageB_metrics.csv', index=False)
(O / 'results/stageB_metrics_full.json').write_text(json.dumps(full))
pd.set_option('display.width', 250)
print(R[['model', 'condition', 'weighted_f1', 'd_wf1', 'd_wf1_lo', 'd_wf1_hi', 'd_mf1', 'consistency', 'mean_tv', 'mean_conf', 'right_to_wrong', 'wrong_to_right']].round(3).to_string())
# figure
piv = R.pivot(index='condition', columns='model', values='d_wf1').loc[[c for c in conditions() if c in set(R.condition)]]
fig, ax = plt.subplots(figsize=(10, 8)); piv.plot.barh(ax=ax); ax.axvline(0, c='k', lw=.8); ax.invert_yaxis(); ax.set_xlabel('Δ weighted F1 vs identity (fold 4, 603 clean dev images)')
plt.tight_layout(); plt.savefig(O / 'figures/B1_sensitivity.png', dpi=80)
