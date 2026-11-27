"""Stage H: nested (leave-one-fold-out) temperature scaling and learned ensemble weights.

For each outer fold f: fit per-model temperature (NLL) and, separately, simplex weights (step 0.1) on the OOF rows of the
other three folds only; apply to fold f. Fold-f labels are never used for fitting. Pooled outer predictions are then
compared with the fixed predefined combinations on identical rows. Exploratory; not part of the frozen primary matrix.
"""
import sys, json, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
sys.path.insert(0, str(Path(__file__).parent))
from w10common import *

reg = {r['model_id']: r for r in json.loads((W / 'registry/registry.json').read_text())}
m = manifest(); y = m.label.to_numpy(); folds = m.fold.to_numpy()
NAMES = {'HP6': 'HP6', 'X58': 'X58_C4_S43', 'DELLP': 'DELL_PERM_3SEED'}
P = {k: load_probs(reg[v]['clean_oof'], m) for k, v in NAMES.items()}
L = {k: np.log(np.clip(p, 1e-12, None)) for k, p in P.items()}


def soft(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def nll(p, yy): return float(-np.log(np.clip(p[np.arange(len(yy)), yy], 1e-12, None)).mean())
def fit_T(z, yy): return float(minimize_scalar(lambda t: nll(soft(z / t), yy), bounds=(0.2, 10), method='bounded').x)


grid = [w for w in itertools.product(np.round(np.arange(0, 1.01, .1), 1), repeat=3) if abs(sum(w) - 1) < 1e-9]
FIXED = {'A': (1, 0, 0), 'B': (.5, .5, 0), 'C': (.7, .3, 0), 'D': (.7, 0, .3), 'E': (.5, .25, .25), 'F': (.6, .2, .2)}
K = list(NAMES)
out = {k: np.zeros((len(y), 10)) for k in ['fixed_' + n for n in FIXED] + ['cal_' + n for n in FIXED] + ['learnw_f1_raw', 'learnw_nll_raw', 'learnw_f1_cal', 'learnw_nll_cal']}
log = []
for f in FOLDS:
    tr, te = folds != f, folds == f
    T = {k: fit_T(L[k][tr], y[tr]) for k in K}
    C = {k: soft(L[k] / T[k]) for k in K}
    for n, w in FIXED.items():
        out['fixed_' + n][te] = ens([(wi, P[k][te]) for wi, k in zip(w, K) if wi > 0]) if True else None
        out['cal_' + n][te] = ens([(wi, C[k][te]) for wi, k in zip(w, K) if wi > 0])
    sel = {}
    for tag, src in [('raw', P), ('cal', C)]:
        best_f1 = max(grid, key=lambda w: (weighted_f1_cm(confusion(y[tr], sum(wi * src[k][tr] for wi, k in zip(w, K)).argmax(1))), w[0]))
        best_nll = min(grid, key=lambda w: nll(sum(wi * src[k][tr] for wi, k in zip(w, K)), y[tr]))
        out[f'learnw_f1_{tag}'][te] = sum(wi * src[k][te] for wi, k in zip(best_f1, K))
        out[f'learnw_nll_{tag}'][te] = sum(wi * src[k][te] for wi, k in zip(best_nll, K))
        sel[tag] = dict(f1_weights=dict(zip(K, best_f1)), nll_weights=dict(zip(K, best_nll)))
    log.append(dict(outer_fold=f, temperatures=T, selected=sel, fit_rows=int(tr.sum()), eval_rows=int(te.sum())))

bs = FamilyBootstrap(m.group.to_numpy())
res = {}
for k, p in out.items():
    p = p / p.sum(1, keepdims=True); out[k] = p
    mm = metrics(p, y, folds)
    res[k] = dict(weighted_f1=mm['weighted_f1'], macro_f1=mm['macro_f1'], nll=mm['nll'], ece15=mm['ece15'], fold_weighted_f1=mm['fold_weighted_f1'],
                  c0_f1=mm['per_class']['0']['f1'])
cmp = {}
for a, b in [('cal_A', 'fixed_A'), ('cal_B', 'fixed_B'), ('cal_C', 'fixed_C'), ('cal_D', 'fixed_D'), ('cal_E', 'fixed_E'), ('cal_F', 'fixed_F'),
             ('learnw_f1_raw', 'fixed_B'), ('learnw_nll_raw', 'fixed_B'), ('learnw_f1_cal', 'fixed_B'), ('learnw_nll_cal', 'fixed_B'), ('learnw_nll_cal', 'cal_B')]:
    d = bs.paired_delta(y, out[a].argmax(1), out[b].argmax(1))
    cmp[f'{a}-{b}'] = dict(delta=res[a]['weighted_f1'] - res[b]['weighted_f1'], **d,
                           argmax_changes=int((out[a].argmax(1) != out[b].argmax(1)).sum()))
assert np.array_equal(out['cal_A'].argmax(1), out['fixed_A'].argmax(1)), 'temperature must preserve standalone argmax'
dump(W / 'calibration/nested_calibration.json', dict(protocol=__doc__, outer=log, results=res, comparisons=cmp,
     notes=['Temperature scaling preserves each standalone argmax (verified for HP6) but changes each model\'s effective vote in a probability average.',
            'Learned weights are selected on three folds and evaluated on the fourth; the reported pooled number is an outer (unbiased w.r.t. that selection) estimate, but this programme has examined these OOF rows repeatedly, so treat as exploratory.']))
pd.set_option('display.width', 250)
print(pd.DataFrame(res).T[['weighted_f1', 'macro_f1', 'nll', 'ece15', 'c0_f1']].round(4).to_string())
print(pd.DataFrame(cmp).T.round(4).to_string())
for l in log: print(l['outer_fold'], {k: round(v, 3) for k, v in l['temperatures'].items()}, l['selected'])
