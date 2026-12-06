"""Stage C analysis: inference-time permutation canonicalisation on fold-4 development images,
plus a descriptive 'test-prevalence projection' of the harm.

Projection: expected weighted-F1 change = sum_f prevalence_f * delta_f, where prevalence comes
from the Stage A detector counts on the test set (descriptive use of test statistics for
interpreting harm only; it is not used to fit any model or augmentation)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from ps_metrics import metrics, paired_bootstrap, mf1
O = Path(__file__).resolve().parents[1]; P = O / 'results/stageB_probs'
ids = pd.read_csv(O / 'results/stageB_ids.csv'); y = ids.label.to_numpy(); g = ids.group.to_numpy()
conds = ['identity', 'perm_RBG', 'perm_GRB', 'perm_GBR', 'perm_BRG', 'perm_BGR', 'mixture_A', 'blur_1.0', 'gamma_2.0', 'sat_2.0']
def load(model, c, canon):
    pre = 'canon_' if canon else ''
    if model == 'ens_hp70_dell30': return .7 * np.load(P / f'hp__{pre}{c}.npy') + .3 * np.load(P / f'dell__{pre}{c}.npy')
    return np.load(P / f'{model}__{pre}{c}.npy')
rows = []
for m in ['dell', 'hp', 'x58', 'ens_hp70_dell30']:
    p0 = load(m, 'identity', False)
    for c in conds:
        a, b = load(m, c, False), load(m, c, True)
        bs = paired_bootstrap(y, a.argmax(1), b.argmax(1), g, reps=1000)
        rows.append(dict(model=m, condition=c, wF1_uncorrected=metrics(y, a)['weighted_f1'], wF1_canonicalised=metrics(y, b)['weighted_f1'],
                         gain=bs['delta'], gain_lo=bs['ci95'][0], gain_hi=bs['ci95'][1], wF1_clean_reference=metrics(y, p0)['weighted_f1'],
                         mF1_uncorrected=metrics(y, a)['macro_f1'], mF1_canonicalised=metrics(y, b)['macro_f1']))
C = pd.DataFrame(rows); C.to_csv(O / 'results/stageC_canonicalisation.csv', index=False)
pd.set_option('display.width', 220); print(C.round(3).to_string())
# projection with test prevalences (Stage A, alpha = 0.01)
S = json.loads((O / 'results/stageA_summary.json').read_text()); pc = S['perm_counts_test']; n = sum(pc.values())
prev_perm = {k: pc.get(k, 0) / n for k in ['RBG', 'GRB', 'GBR', 'BRG', 'BGR']}
B = pd.read_csv(O / 'results/stageB_metrics.csv')
proj = {}
for m in ['dell', 'hp', 'x58', 'ens_hp70_dell30']:
    r = B[B.model == m].set_index('condition').d_wf1
    perm = sum(prev_perm[k] * r[f'perm_{k}'] for k in prev_perm)
    det = S['detectors']['0.01']['test']
    blur = det['blur'] * r['blur_1.0']; tone = det['intensity'] * 0.5 * (r['gamma_0.5'] + r['gamma_2.0'])
    cc = C[C.model == m].set_index('condition')
    perm_fixed = sum(prev_perm[k] * (cc.loc[f'perm_{k}', 'wF1_canonicalised'] - cc.loc['identity', 'wF1_uncorrected']) for k in prev_perm)
    false_alarm = (1 - sum(prev_perm.values())) * (cc.loc['identity', 'wF1_canonicalised'] - cc.loc['identity', 'wF1_uncorrected'])
    proj[m] = dict(permutation=perm, blur_sigma1_upper=blur, tone_gamma_extremes_upper=tone, total_first_order=perm + blur + tone,
                   permutation_after_canonicalisation=perm_fixed + false_alarm, recoverable_by_canonicalisation=(perm_fixed + false_alarm) - perm)
(O / 'results/stageC_projection.json').write_text(json.dumps(dict(prevalence_perm=prev_perm, projection=proj), indent=1))
print(json.dumps(proj, indent=1))
