"""POST-HOC, EXPLORATORY (not a gate, defined after observing the C screen): is C's 3-member blend gain architectural
diversity or a generic two-CNN effect? Matched control = two Shared C4 realisations (A rerun + archived w4A, identical
recipe, differing only by CUDA nondeterminism). Fold 4 only, clean only. Paired safety-group bootstrap (Wave5)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from w8_common import *  # noqa
import importlib.util
s = importlib.util.spec_from_file_location('w8an', Path(__file__).with_name('analyze.py')); an = importlib.util.module_from_spec(s); s.loader.exec_module(an)
an.REPRO_OK = False
fold = 4; _, va = members(fold); a = va[C].reset_index(drop=True)
P_ = {k: an.get(k, fold, 'identity') for k in ['HP6', 'A', 'w4A', 'mild', 'B', 'C', 'D', 'C_N1inf'] if an.get(k, fold, 'identity') is not None}
h, mi = P_['HP6'], P_['mild']; B = {}
B['HP6+A'] = .5 * h + .5 * P_['A']; B['HP6+w4A'] = .5 * h + .5 * P_['w4A']
for x in [k for k in P_ if k not in ('HP6', 'mild')]:
    for y in [k for k in P_ if k not in ('HP6', 'mild')]:
        if x < y:
            B[f'HP6_50+{x}_25+{y}_25'] = .5 * h + .25 * P_[x] + .25 * P_[y]
    B[f'HP6_60+{x}_20+mild_20'] = .6 * h + .2 * P_[x] + .2 * mi
PP = {('identity', k): v for k, v in B.items()}; bo = wb.bootstrap(a, PP)
ref = 'HP6_50+A_25+w4A_25'; res = {}
for k, v in B.items():
    m = an.prof(a, v); res[k] = dict(weighted_f1=m['weighted_f1'], macro_f1=m['macro_f1'], class0_f1=m['per_class_f1'][0], ci95=np.quantile(bo['identity', k], [.025, .975]).tolist(),
                                    delta_vs_two_shared_c4_ci95=np.quantile(bo['identity', k] - bo['identity', ref], [.025, .975]).tolist())
dump(O / 'metrics/posthoc_fold4_blend_diversity.json', dict(label='POST-HOC EXPLORATORY, fold 4 only, not used for any gate', reference_two_cnn_control=ref, results=res, utc=now()))
for k, v in sorted(res.items(), key=lambda z: -z[1]['weighted_f1']):
    print(f"{k:34s} {v['weighted_f1']:.4f} c0 {v['class0_f1']:.3f}  vs two-ShC4 {np.round(v['delta_vs_two_shared_c4_ci95'], 4).tolist()}")
