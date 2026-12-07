"""Addendum H_div gate (configs/protocol_addendum_Hdiv.json), folds 1-3, clean, fixed blends; also pooled 1-4 descriptive."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from w8_common import *  # noqa
import importlib.util
s = importlib.util.spec_from_file_location('w8an', Path(__file__).with_name('analyze.py')); an = importlib.util.module_from_spec(s); s.loader.exec_module(an)
an.REPRO_OK = False
H = j(O / 'configs/protocol_addendum_Hdiv.json'); g = H['gate']
out = {}
for tag, folds in (('folds123', [1, 2, 3]), ('pooled1234_descriptive', [1, 2, 3, 4])):
    a = pd.concat([members(f)[1][C] for f in folds], ignore_index=True)
    P_ = {k: np.concatenate([an.get(k, f, 'identity') for f in folds]) for k in ('HP6', 'A', 'C', 'w4A', 'mild')}
    h, A, Cc, W, mi = (P_[k] for k in ('HP6', 'A', 'C', 'w4A', 'mild'))
    B = {'primary': .5 * h + .25 * A + .25 * Cc, 'R1': .5 * h + .5 * A, 'R2': .5 * h + .25 * A + .25 * W, 'HP6+C': .5 * h + .5 * Cc, 'HP6+w4A': .5 * h + .5 * W,
         'HP6_60+C_20+mild_20': .6 * h + .2 * Cc + .2 * mi, 'HP6_60+A_20+mild_20': .6 * h + .2 * A + .2 * mi, 'HP6': h, 'A': A, 'C': Cc, 'w4A': W}
    bo = wb.bootstrap(a, {('identity', k): v for k, v in B.items()}); r = {}
    for k, v in B.items():
        m = an.prof(a, v); r[k] = dict(weighted_f1=m['weighted_f1'], macro_f1=m['macro_f1'], class0_f1=m['per_class_f1'][0], ci95=np.quantile(bo['identity', k], [.025, .975]).tolist(),
                                       per_fold={str(f): float(an.prof(a[a.fold.eq(f)].reset_index(drop=True), v[a.fold.eq(f).to_numpy()])['weighted_f1']) for f in folds})
    d = lambda x, y: dict(delta=r[x]['weighted_f1'] - r[y]['weighted_f1'], ci95=np.quantile(bo['identity', x] - bo['identity', y], [.025, .975]).tolist())
    res = dict(blends=r, primary_vs_R1=d('primary', 'R1'), primary_vs_R2=d('primary', 'R2'), hp6C_vs_R1=d('HP6+C', 'R1'), mild3_C_vs_A=d('HP6_60+C_20+mild_20', 'HP6_60+A_20+mild_20'),
               R2_vs_R1=d('R2', 'R1'), comp_C_vs_A=an.comp(a, A, Cc), comp_w4A_vs_A=an.comp(a, A, W), comp_C_vs_HP6=an.comp(a, h, Cc), comp_A_vs_HP6=an.comp(a, h, A))
    if tag == 'folds123':
        fd = {f: r['primary']['per_fold'][f] - r['R1']['per_fold'][f] for f in r['primary']['per_fold']}
        ch = dict(vs_R1=res['primary_vs_R1']['delta'] >= g['vs_R1_min_gain'], vs_R2=res['primary_vs_R2']['delta'] >= g['vs_R2_min_gain'],
                  macro=r['primary']['macro_f1'] >= r['R1']['macro_f1'] - g['macro_f1_max_drop_vs_R1'], class0=r['primary']['class0_f1'] >= r['R1']['class0_f1'] - g['class0_f1_max_drop_vs_R1'], fold_guard=min(fd.values()) >= -.01)
        res['gate'] = dict(passed=all(ch.values()), checks={k: bool(v) for k, v in ch.items()}, fold_deltas_vs_R1=fd)
    out[tag] = res
dump(O / 'metrics/addendum_Hdiv.json', dict(protocol_sha256=sha(O / 'configs/protocol_addendum_Hdiv.json'), results=out, utc=now()))
print(json.dumps(out['folds123']['gate'], indent=1))
for t, res in out.items():
    print(t, {k: round(v['weighted_f1'], 4) for k, v in res['blends'].items()}, 'prim-R1', np.round(res['primary_vs_R1']['ci95'], 4).tolist(), 'prim-R2', np.round(res['primary_vs_R2']['ci95'], 4).tolist())
