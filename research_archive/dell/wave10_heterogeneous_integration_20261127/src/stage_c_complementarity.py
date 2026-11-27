"""Stage C: pairwise model complementarity on the strict clean OOF (2,104 rows)."""
import sys, json, itertools
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from w10common import *

reg = {r['model_id']: r for r in json.loads((W / 'registry/registry.json').read_text())}
m = manifest(); y = m.label.to_numpy(); folds = m.fold.to_numpy()
NAMES = {'HP6': 'HP6', 'HP4': 'HP4', 'HP4R': 'HP4_CLS_RADIAL', 'X58': 'X58_C4_S43', 'DELLP': 'DELL_PERM_3SEED', 'DELLN': 'DELL_NONE_3SEED',
         'DELLP42': 'DELL_PERM_S42', 'DELLP43': 'DELL_PERM_S43', 'DELLP44': 'DELL_PERM_S44'}
P = {k: load_probs(reg[v]['clean_oof'], m) for k, v in NAMES.items()}
GROUPS = {'irregular_interacting{0,1}': [0, 1], 'smooth{2,3,4}': [2, 3, 4], 'spiral_faceon{5,6,7}': [5, 6, 7], 'edge_on{8,9}': [8, 9]}
gmap = np.zeros(10, int)
for i, (g, cl) in enumerate(GROUPS.items()): gmap[cl] = i
gname = list(GROUPS)
conf6 = P['HP6'].max(1)
CBINS = [(0, .5), (.5, .7), (.7, .9), (.9, 1.01)]


def margin(p):
    s = np.sort(p, 1); return s[:, -1] - s[:, -2]


def pair_stats(pa, pb, mask=None):
    mask = np.ones(len(y), bool) if mask is None else mask
    ya = pa.argmax(1)[mask]; yb = pb.argmax(1)[mask]; yy = y[mask]; avg = (0.5 * pa + 0.5 * pb).argmax(1)[mask]
    ca, cb, cv = ya == yy, yb == yy, avg == yy
    n = int(mask.sum())
    ea, eb = ~ca, ~cb
    corr = float(np.corrcoef(ea, eb)[0, 1]) if n > 2 and ea.std() > 0 and eb.std() > 0 else None
    return dict(n=n, both_correct=int((ca & cb).sum()), both_wrong=int((ea & eb).sum()), only_first=int((ca & eb).sum()), only_second=int((ea & cb).sum()),
                avg_corrects_first_errors=int((ea & cv).sum()), avg_harms_first_correct=int((ca & ~cv).sum()),
                avg_net_vs_first=int((ea & cv).sum() - (ca & ~cv).sum()), acc_first=float(ca.mean()) if n else None, acc_second=float(cb.mean()) if n else None,
                acc_avg=float(cv.mean()) if n else None, oracle_acc=float((ca | cb).mean()) if n else None,
                agreement=float((ya == yb).mean()) if n else None, error_correlation=corr,
                both_wrong_same_label=int((ea & eb & (ya == yb)).sum()))


PAIRS = [('HP6', 'X58'), ('HP6', 'DELLP'), ('HP6', 'DELLN'), ('HP6', 'HP4'), ('HP6', 'HP4R'), ('HP4', 'HP4R'), ('HP4', 'X58'), ('HP4', 'DELLP'),
         ('X58', 'DELLP'), ('X58', 'DELLN'), ('DELLP', 'DELLN'), ('DELLP42', 'DELLP43'), ('DELLP42', 'DELLP44'), ('DELLP43', 'DELLP44')]
res = dict(pairs={}, per_class={}, per_fold={}, per_conf_hp6={}, per_group={}, confidence={}, oracle={}, conditional={}, notes=[])
for a, b in PAIRS:
    k = f'{a}|{b}'
    res['pairs'][k] = pair_stats(P[a], P[b])
    res['per_class'][k] = {str(c): pair_stats(P[a], P[b], y == c) for c in range(10)}
    res['per_fold'][k] = {str(f): pair_stats(P[a], P[b], folds == f) for f in FOLDS}
    res['per_conf_hp6'][k] = {f'{lo}-{hi}': pair_stats(P[a], P[b], (conf6 >= lo) & (conf6 < hi)) for lo, hi in CBINS}
    res['per_group'][k] = {g: pair_stats(P[a], P[b], gmap[y] == i) for i, g in enumerate(gname)}

for k, p in P.items():
    q = p.argmax(1); ok = q == y; c = p.max(1); mg = margin(p)
    res['confidence'][k] = dict(mean_conf_correct=float(c[ok].mean()), mean_conf_wrong=float(c[~ok].mean()), mean_margin_correct=float(mg[ok].mean()),
                                mean_margin_wrong=float(mg[~ok].mean()), wrong_with_conf_ge_0_9=int((~ok & (c >= .9)).sum()),
                                acc_by_conf_bin={f'{lo}-{hi}': dict(n=int(((c >= lo) & (c < hi)).sum()), acc=float(ok[(c >= lo) & (c < hi)].mean()) if ((c >= lo) & (c < hi)).any() else None) for lo, hi in CBINS})

# oracle upper bounds (diagnostic only)
for combo in [('HP6',), ('HP6', 'X58'), ('HP6', 'DELLP'), ('HP6', 'X58', 'DELLP'), ('HP6', 'HP4R'), ('HP6', 'X58', 'DELLP', 'HP4R'), ('HP4', 'X58')]:
    ok = np.zeros(len(y), bool)
    for c in combo: ok |= P[c].argmax(1) == y
    res['oracle']['+'.join(combo)] = dict(oracle_accuracy=float(ok.mean()), hp6_accuracy=float((P['HP6'].argmax(1) == y).mean()))
res['notes'].append('ORACLE: selects whichever component is correct using the ground-truth label. It is a diagnostic upper bound on complementarity, NOT a deployable inference method.')

# conditional: errors HP6+X58 (B) still makes; does Dell add correct votes there?
pB = 0.5 * P['HP6'] + 0.5 * P['X58']; qB = pB.argmax(1); errB = qB != y
pE = 0.5 * P['HP6'] + 0.25 * P['X58'] + 0.25 * P['DELLP']; qE = pE.argmax(1)
res['conditional']['B_errors'] = int(errB.sum())
res['conditional']['dellp_correct_on_B_errors'] = int((errB & (P['DELLP'].argmax(1) == y)).sum())
res['conditional']['E_fixes_B_errors'] = int((errB & (qE == y)).sum())
res['conditional']['E_breaks_B_correct'] = int((~errB & (qE != y)).sum())
res['conditional']['hp4r_correct_on_hp6_errors'] = int(((P['HP6'].argmax(1) != y) & (P['HP4R'].argmax(1) == y)).sum())
res['conditional']['hp4_correct_on_hp6_errors'] = int(((P['HP6'].argmax(1) != y) & (P['HP4'].argmax(1) == y)).sum())
res['conditional']['hp6_errors'] = int((P['HP6'].argmax(1) != y).sum())
# HP4 -> HP6: errors corrected and introduced
e4, e6 = P['HP4'].argmax(1) != y, P['HP6'].argmax(1) != y
res['conditional']['hp4_to_hp6'] = dict(fixed=int((e4 & ~e6).sum()), introduced=int((~e4 & e6).sum()), persistent=int((e4 & e6).sum()),
                                         fixed_by_class={str(c): int((e4 & ~e6 & (y == c)).sum()) for c in range(10)},
                                         introduced_by_class={str(c): int((~e4 & e6 & (y == c)).sum()) for c in range(10)},
                                         persistent_by_class={str(c): int((e4 & e6 & (y == c)).sum()) for c in range(10)})
# disagreement as ambiguity signal: accuracy of B when HP6, X58, DELLP all agree vs not
agree3 = (P['HP6'].argmax(1) == P['X58'].argmax(1)) & (P['HP6'].argmax(1) == P['DELLP'].argmax(1))
res['conditional']['unanimous_3arch'] = dict(n=int(agree3.sum()), acc_B=float((qB == y)[agree3].mean()), n_not=int((~agree3).sum()), acc_B_not=float((qB == y)[~agree3].mean()))
dump(W / 'complementarity/complementarity.json', res)

rows = [dict(pair=k, **v) for k, v in res['pairs'].items()]
tab = pd.DataFrame(rows); tab.to_csv(W / 'complementarity/pairs_global.csv', index=False)
pc = pd.DataFrame([dict(pair=k, cls=c, **v) for k, d in res['per_class'].items() for c, v in d.items()]); pc.to_csv(W / 'complementarity/pairs_per_class.csv', index=False)
pd.DataFrame([dict(pair=k, fold=c, **v) for k, d in res['per_fold'].items() for c, v in d.items()]).to_csv(W / 'complementarity/pairs_per_fold.csv', index=False)
pd.DataFrame([dict(pair=k, hp6_conf=c, **v) for k, d in res['per_conf_hp6'].items() for c, v in d.items()]).to_csv(W / 'complementarity/pairs_per_hp6_confidence.csv', index=False)
pd.DataFrame([dict(pair=k, group=c, **v) for k, d in res['per_group'].items() for c, v in d.items()]).to_csv(W / 'complementarity/pairs_per_morph_group.csv', index=False)
pd.set_option('display.width', 250)
print(tab[['pair', 'both_correct', 'both_wrong', 'only_first', 'only_second', 'avg_corrects_first_errors', 'avg_harms_first_correct', 'avg_net_vs_first', 'agreement', 'error_correlation', 'oracle_acc']].round(3).to_string())
foc = pc[pc.cls.isin(['0', '6', '7']) & pc.pair.isin(['HP6|X58', 'HP6|DELLP', 'HP6|HP4R', 'HP6|HP4'])]
print(foc[['pair', 'cls', 'n', 'only_first', 'only_second', 'avg_net_vs_first', 'error_correlation']].to_string())
print(json.dumps(res['oracle'], indent=0)); print(json.dumps(res['conditional'], indent=0)); print(json.dumps({k: res['confidence'][k] for k in ['HP6', 'X58', 'DELLP']}, indent=0)[:1500])
