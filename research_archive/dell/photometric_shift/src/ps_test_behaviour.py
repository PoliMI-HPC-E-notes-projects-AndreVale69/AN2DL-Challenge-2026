"""Label-free behaviour of the already-submitted models on the competition test set,
stratified by the Stage A corruption detections. Uses existing saved test probabilities
only (no new inference, no labels, no leaderboard information)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[5]; O = ROOT / 'outputs/runs/dell/photometric_shift'
PC = [f'p{i}' for i in range(10)]
src = {'hp': 'outputs/runs/hp/received_independent_submission_v1_20261125/inference/probabilities.csv',
       'dell': 'outputs/runs/dell/independent_submission_v1/validated_candidate/probabilities.csv',
       'x58': 'outputs/runs/x58/received_independent_submission_v1_20261125/validated_candidate/ensemble3/probabilities.csv'}
D = pd.read_csv(O / 'results/stageA_test_detections.csv').set_index('id')
P = {k: pd.read_csv(ROOT / v).set_index('id').loc[D.index, PC].to_numpy() for k, v in src.items()}
fam = ['det_intensity', 'det_saturation', 'det_blur', 'det_permutation']
D['n_fam'] = D[fam].sum(axis=1)
groups = {'no corruption detected': D.n_fam == 0}
for f in fam: groups[f + ' only'] = (D[f]) & (D.n_fam == 1)
groups['2+ families'] = D.n_fam >= 2
for p in ['RBG', 'GRB', 'GBR', 'BRG', 'BGR']: groups[f'perm {p} (any other)'] = D.perm == p
groups['perm undetermined'] = D.perm == 'undetermined'
rows = []
for g, mask in groups.items():
    mk = mask.to_numpy(); r = dict(group=g, n=int(mk.sum()))
    for k, p in P.items():
        q = p[mk]; r[f'{k}_conf'] = float(q.max(1).mean()); r[f'{k}_entropy'] = float((-(q * np.log(q + 1e-12)).sum(1)).mean())
    a = {k: p[mk].argmax(1) for k, p in P.items()}
    r['agree_hp_dell'] = float((a['hp'] == a['dell']).mean()); r['agree_hp_x58'] = float((a['hp'] == a['x58']).mean()); r['agree_all3'] = float(((a['hp'] == a['dell']) & (a['hp'] == a['x58'])).mean())
    mix = np.bincount(a['hp'], minlength=10) / max(1, mk.sum())
    for c in range(10): r[f'hp_pred_{c}'] = float(mix[c])
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(O / 'results/stageA_test_model_behaviour.csv', index=False)
pd.set_option('display.width', 250)
print(R[['group', 'n', 'hp_conf', 'dell_conf', 'x58_conf', 'agree_hp_dell', 'agree_hp_x58', 'agree_all3']].round(3).to_string())
print(R[['group'] + [f'hp_pred_{c}' for c in range(10)]].round(3).to_string())
