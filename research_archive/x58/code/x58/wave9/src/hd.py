"""Addendum 2 H_D gate (configs/protocol_addendum2_HD.json): folds 1-3 pooled, clean, fixed blends; pooled 1-4 descriptive."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from w8_common import *  # noqa
import importlib.util
s = importlib.util.spec_from_file_location('w8an', Path(__file__).with_name('analyze.py')); an = importlib.util.module_from_spec(s); s.loader.exec_module(an)
an.REPRO_OK = False
H = j(O / 'configs/protocol_addendum2_HD.json'); g = H['gate_folds_1_3_pooled']; out = {}
for tag, folds in (('folds123', [1, 2, 3]), ('pooled1234_descriptive', [1, 2, 3, 4])):
    a = pd.concat([members(f)[1][C] for f in folds], ignore_index=True)
    P_ = {k: np.concatenate([an.get(k, f, 'identity') for f in folds]) for k in ('HP6', 'A', 'D', 'w4A', 'mild')}
    h, A, D, W, mi = (P_[k] for k in ('HP6', 'A', 'D', 'w4A', 'mild'))
    B = {'HP6+D': .5 * h + .5 * D, 'HP6+A': .5 * h + .5 * A, 'HP6+w4A': .5 * h + .5 * W, 'HP6_50+A_25+D_25': .5 * h + .25 * A + .25 * D, 'HP6_50+A_25+w4A_25': .5 * h + .25 * A + .25 * W,
         'HP6_60+A_20+D_20': .6 * h + .2 * A + .2 * D, 'HP6_60+D_20+mild_20': .6 * h + .2 * D + .2 * mi, 'HP6_60+A_20+mild_20': .6 * h + .2 * A + .2 * mi, 'HP6': h, 'A': A, 'D': D, 'w4A': W}
    bo, cl = wb.bootstrap(a, {('identity', k): v for k, v in B.items()}, with_classes=True); r = {}
    for k, v in B.items():
        m = an.prof(a, v); r[k] = dict(weighted_f1=m['weighted_f1'], macro_f1=m['macro_f1'], class0_f1=m['per_class_f1'][0], class0_recall=m['recall'][0], auroc_0v7=m['auroc_0v7'], ap_0v7=m['ap_0v7'],
                                       nll=m['nll'], ece15=m['ece15'], ci95=np.quantile(bo['identity', k], [.025, .975]).tolist(), per_class_f1=m['per_class_f1'],
                                       per_fold={str(f): float(an.prof(a[a.fold.eq(f)].reset_index(drop=True), v[a.fold.eq(f).to_numpy()])['weighted_f1']) for f in folds})
    d = lambda x, y: dict(delta=r[x]['weighted_f1'] - r[y]['weighted_f1'], ci95=np.quantile(bo['identity', x] - bo['identity', y], [.025, .975]).tolist(),
                          class0_delta_ci95=np.quantile(cl['identity', x][:, 0] - cl['identity', y][:, 0], [.025, .975]).tolist())
    res = dict(blends=r, primary=d('HP6+D', 'HP6+A'), three_member_vs_two_shc4=d('HP6_50+A_25+D_25', 'HP6_50+A_25+w4A_25'), three_vs_R1=d('HP6_50+A_25+D_25', 'HP6+A'),
               mild3_D_vs_A=d('HP6_60+D_20+mild_20', 'HP6_60+A_20+mild_20'), standalone_D_vs_A=d('D', 'A'), comp_D_vs_HP6=an.comp(a, h, D), comp_A_vs_HP6=an.comp(a, h, A), comp_D_vs_A=an.comp(a, A, D))
    if tag == 'folds123':
        fd = {f: r['HP6+D']['per_fold'][f] - r['HP6+A']['per_fold'][f] for f in r['HP6+D']['per_fold']}
        ch = dict(primary=res['primary']['delta'] >= .003, class0=r['HP6+D']['class0_f1'] >= r['HP6+A']['class0_f1'] - g['blend_class0_f1_max_drop'],
                  macro=r['HP6+D']['macro_f1'] >= r['HP6+A']['macro_f1'] - g['blend_macro_f1_max_drop'], fold_guard=min(fd.values()) >= -.01)
        res['gate'] = dict(passed=all(ch.values()), checks={k: bool(v) for k, v in ch.items()}, fold_deltas=fd)
    else:
        res['vs_reference_0.824357'] = dict(hp6_plus_D=r['HP6+D']['weighted_f1'], target=0.827357, meets_target=r['HP6+D']['weighted_f1'] >= 0.827357, note='fold 4 hypothesis-generating; descriptive')
    out[tag] = res
dump(O / 'metrics/addendum2_HD.json', dict(protocol_sha256=sha(O / 'configs/protocol_addendum2_HD.json'), results=out, utc=now()))
print(json.dumps(out['folds123']['gate'], indent=1))
for t, res in out.items():
    print(t, {k: round(v['weighted_f1'], 4) for k, v in res['blends'].items()}, 'primary', round(res['primary']['delta'], 4), np.round(res['primary']['ci95'], 4).tolist())
