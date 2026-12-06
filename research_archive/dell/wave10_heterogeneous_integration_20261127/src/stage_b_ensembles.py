"""Stage B: evaluate the frozen predefined ensemble matrix on the complete strict OOF (2,104 rows)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from w10common import *

cfgp = W / 'configs/primary_ensemble_matrix.json'
frozen = (W / 'configs/primary_ensemble_matrix.sha256').read_text().split()[0]
assert sha(cfgp) == frozen, 'ensemble matrix changed after freezing'
cfg = json.loads(cfgp.read_text())
reg = {r['model_id']: r for r in json.loads((W / 'registry/registry.json').read_text())}
m = manifest(); y = m.label.to_numpy(); folds = m.fold.to_numpy()
P = {k: load_probs(reg[v]['clean_oof'], m) for k, v in cfg['components'].items()}
cost = {k: dict(train_s=reg[v].get('train_seconds_total'), infer_s=reg[v].get('inference_seconds_total')) for k, v in cfg['components'].items()}

cands = {}
for sect in ['primary', 'hp4_controls', 'secondary_predefined']:
    for name, w in cfg[sect].items(): cands[name] = (sect, w)

probs = {n: ens([(wt, P[c]) for c, wt in w.items()]) for n, (s, w) in cands.items()}
bs = FamilyBootstrap(m.group.to_numpy(), reps=cfg['bootstrap']['reps'], seed=cfg['bootstrap']['seed'])
qA = probs['A'].argmax(1); errA = qA != y
res = {}
for n, (sect, w) in cands.items():
    p = probs[n]; q = p.argmax(1); mm = metrics(p, y, folds)
    err = q != y
    mm.update(section=sect, weights=w, agreement_with_A=float((q == qA).mean()),
              error_correlation_with_A=float(np.corrcoef(err, errA)[0, 1]) if n != 'A' else 1.0,
              n_components=len(w), components_train_seconds=float(sum((cost[c]['train_s'] or 0) for c in w)),
              cost_note='Training seconds are development 4-fold totals on the originating machine; inference cost scales with number of components (Dell 3 seeds x D4 = 24 forward passes/image; HP C4 = 4; X58 ordinary).')
    res[n] = mm

paired = {}
for a, b in cfg['paired_comparisons']:
    qa, qb = probs[a].argmax(1), probs[b].argmax(1)
    d = bs.paired_delta(y, qa, qb)
    fa, fb = res[a]['fold_weighted_f1'], res[b]['fold_weighted_f1']
    fd = {f: fa[f] - fb[f] for f in fa}
    delta = res[a]['weighted_f1'] - res[b]['weighted_f1']
    supported = d['ci95'][0] > 0 and sum(v >= 0 for v in fd.values()) >= 3
    paired[f'{a}-{b}'] = dict(delta_weighted_f1=delta, **d, fold_deltas=fd, folds_nonneg=int(sum(v >= 0 for v in fd.values())),
                             delta_macro=res[a]['macro_f1'] - res[b]['macro_f1'], delta_nll=res[a]['nll'] - res[b]['nll'],
                             delta_targeted=res[a]['targeted_confusions']['total'] - res[b]['targeted_confusions']['total'],
                             discordant=dict(a_only_correct=int(((qa == y) & (qb != y)).sum()), b_only_correct=int(((qb == y) & (qa != y)).sum())),
                             supported=bool(supported))

out = W / 'ensemble_results'
dump(out / 'primary_matrix_results.json', dict(matrix_sha256=frozen, n=len(y), candidates=res, paired=paired, bootstrap=cfg['bootstrap'],
                                                note='All candidates evaluated on identical 2,104 strict OOF rows; pooled weighted F1 recomputed from aligned predictions.'))
rows = []
for n, r in res.items():
    rows.append(dict(candidate=n, section=r['section'], weights=json.dumps(r['weights']), weighted_f1=r['weighted_f1'], macro_f1=r['macro_f1'], accuracy=r['accuracy'],
                     nll=r['nll'], brier=r['brier'], ece15=r['ece15'], targeted=r['targeted_confusions']['total'], c0_f1=r['per_class']['0']['f1'],
                     c6_f1=r['per_class']['6']['f1'], c7_f1=r['per_class']['7']['f1'], **{f'fold{f}': r['fold_weighted_f1'][str(f)] for f in FOLDS},
                     agree_A=r['agreement_with_A'], errcorr_A=r['error_correlation_with_A']))
tab = pd.DataFrame(rows); tab.to_csv(out / 'primary_matrix_table.csv', index=False)
pc = pd.DataFrame([dict(comparison=k, **{kk: (json.dumps(vv) if isinstance(vv, (dict, list)) else vv) for kk, vv in v.items()}) for k, v in paired.items()])
pc.to_csv(out / 'paired_comparisons.csv', index=False)
pcl = pd.DataFrame([dict(candidate=n, cls=k, **v) for n, r in res.items() for k, v in r['per_class'].items()]); pcl.to_csv(out / 'per_class.csv', index=False)
for n in cands:
    df = m[['id', 'label', 'fold', 'group']].copy(); df[PC] = probs[n]; df.to_csv(W / 'strict_predictions' / f'ensemble_{n}.csv', index=False)
pd.set_option('display.width', 250)
print(tab[['candidate', 'weighted_f1', 'macro_f1', 'accuracy', 'nll', 'ece15', 'targeted', 'c0_f1', 'c6_f1', 'c7_f1', 'fold1', 'fold2', 'fold3', 'fold4']].round(4).to_string())
pc['ci95'] = pc['ci95'].map(lambda s: [round(v, 4) for v in json.loads(s)])
print(pc[['comparison', 'delta_weighted_f1', 'ci95', 'folds_nonneg', 'delta_nll', 'delta_targeted', 'supported']].round(4).to_string())
