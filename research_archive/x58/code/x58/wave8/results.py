"""Collect headline results (from saved analysis JSONs only) into results.json."""
import sys, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from w8_common import O, j, dump, now, sha
S = j(O / 'metrics/screen_fold4/analysis.json'); N = j(O / 'metrics/normdiag/normdiag.json')
def arm(res, a):
    v = res['arms'][a]; i = v['identity']
    return dict(clean=i['weighted_f1'], macro=i['macro_f1'], class0_f1=i['per_class_f1'][0], class0_recall=i['recall'][0], auroc_0v7=i['auroc_0v7'], ap_0v7=i['ap_0v7'],
                nll=i['nll'], ece15=i['ece15'], brier=i['brier'], **{c: v[c]['weighted_f1'] for c in ('blur_0.7', 'blur_1.0', 'blur_1.5', 'skyblur_0.7', 'galblur_0.7', 'mixture_A', 'noise_8', 'grayscale') if c in v},
                perm_mean=v.get('perm_mean'))
g = S['results']['gate_folds']
out = dict(utc=now(), scope='strict development folds 1-4 only; fold 0 locked; no test; one seed (43) per arm',
           stageA=dict(selection=N['selection'], denominator_median_ratio_blur07={n: N[n]['median_ratio_blur_0.7'] for n in ('N0', 'N1', 'N2')},
                       outskirt_inflation_blur07={n: N[n]['outskirt_ratio_blur_median'] for n in ('N0', 'N1', 'N2')},
                       class0_abs_colour_shift_blur07={n: N[n]['abs_colour_shift_blur_by_class']['0'] for n in ('N0', 'N1', 'N2')}),
           reproduction_check=j(O / 'metrics/reproduction_check.json'),
           screen_fold4=dict(arms={a: arm(g, a) for a in g['arms']}, gates=S['gates'], hp6_blends={k: v['weighted_f1'] for k, v in g['blends'].items()}),
           drift_control=j(O / 'metrics/drift_control_A_folds1234.json')['results'] and {f: v['drift'] for f, v in j(O / 'metrics/drift_control_A_folds1234.json')['results'].items()})
for p in ('addendum2_HD', 'addendum_Hdiv'):
    if (O / f'metrics/{p}.json').exists():
        r = j(O / f'metrics/{p}.json')['results']; out[p] = dict(gate=r['folds123'].get('gate'), folds123={k: v['weighted_f1'] for k, v in r['folds123']['blends'].items()},
                                                               pooled1234={k: v['weighted_f1'] for k, v in r['pooled1234_descriptive']['blends'].items()})
for p in sorted(glob.glob(str(O / 'metrics/confirmation_folds123_*/analysis.json'))):
    c = j(p); out[Path(p).parent.name] = dict(descriptive_gates=c['gates'], promotion=c['promotion'], arms_folds123={a: arm(c['results']['gate_folds'], a) for a in c['results']['gate_folds']['arms']},
                                             arms_pooled1234={a: arm(c['results']['pooled_1234'], a) for a in c['results']['pooled_1234']['arms']})
out['protocol_sha256'] = {Path(p).name: sha(p) for p in sorted(glob.glob(str(O / 'configs/protocol*.json')))}
dump(O / 'results.json', out); print('results.json written', list(out))
