"""Stage D: robustness of heterogeneous ensembles under the common (byte-identical) corruption benchmark."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from w10common import *

cfgp = W / 'configs/robustness_matrix.json'; assert sha(cfgp) == (W / 'configs/robustness_matrix.sha256').read_text().split()[0]
cfg = json.loads(cfgp.read_text()); prim = json.loads((W / 'configs/primary_ensemble_matrix.json').read_text())
reg = {r['model_id']: r for r in json.loads((W / 'registry/registry.json').read_text())}
m = manifest(); y = m.label.to_numpy(); folds = m.fold.to_numpy()
CONDS = cfg['conditions_common'] + cfg['conditions_hp_x58_only']


def softmax(a): a = a - a.max(-1, keepdims=True); e = np.exp(a); return e / e.sum(-1, keepdims=True)


def hp(exp, cond, mm=m):
    out = np.zeros((len(mm), 10)); pos = {i: k for k, i in enumerate(mm.id)}
    for f in sorted(set(mm.fold)):
        z = np.load(W / 'robustness_results/hp_inference' / exp / f'fold{f}_{cond}.npz')
        idx = [pos[i] for i in z['ids']]; out[idx] = softmax(z['logits'].astype(np.float64)).mean(1)
    return out


def comp(name, cond):
    if name in ('HP6', 'HP4'):
        return hp({'HP6': 'six_block', 'HP4': 'hp4_control'}[name], cond)
    r = reg[{'X58': 'X58_C4_S43', 'DELLP': 'DELL_PERM_3SEED', 'DELLN': 'DELL_NONE_3SEED'}[name]]
    if name.startswith('DELL'):
        if cond == 'blur_0.7': return None
        return load_probs(r['corruption_oof']['identity' if cond == 'identity' else cond], m)
    return load_probs(r['clean_oof'] if cond == 'identity' else r['corruption_oof'][cond], m)


available = {}
for c in ['HP6', 'HP4', 'X58', 'DELLP', 'DELLN']:
    available[c] = {}
    for cond in CONDS:
        try:
            p = comp(c, cond)
            if p is not None: available[c][cond] = p
        except FileNotFoundError:
            pass
# sanity: HP identity from new inference equals delivered OOF
for c, exp in [('HP6', 'six_block'), ('HP4', 'hp4_control')]:
    if 'identity' in available[c]:
        ref = load_probs(HP5 / 'oof' / exp / 'probabilities.csv', m)
        d = float(np.abs(available[c]['identity'] - ref).max()); assert d < 1e-3 and (available[c]['identity'].argmax(1) == ref.argmax(1)).all(), (c, d)

cands = {}
for sect in ['primary', 'hp4_controls']:
    cands.update(prim[sect])
cands.update({k: prim['secondary_predefined'][k] for k in ['DN', 'EN']})
key = {'HP6': 'HP6', 'HP4': 'HP4', 'X58': 'X58', 'DELLP': 'DELLP', 'DELLN': 'DELLN'}
res = {}; P = {}
for n, w in cands.items():
    res[n] = {}
    for cond in CONDS:
        if not all(cond in available[key[c]] for c in w): continue
        p = ens([(wt, available[key[c]][cond]) for c, wt in w.items()]); P[(n, cond)] = p
        mm = metrics(p, y, folds)
        res[n][cond] = dict(weighted_f1=mm['weighted_f1'], macro_f1=mm['macro_f1'], nll=mm['nll'], ece15=mm['ece15'], c0_f1=mm['per_class']['0']['f1'],
                            c6_f1=mm['per_class']['6']['f1'], c7_f1=mm['per_class']['7']['f1'], fold=mm['fold_weighted_f1'])
    pc = [res[n][f'perm_{p}']['weighted_f1'] for p in PERMS if f'perm_{p}' in res[n]]
    if len(pc) == 5:
        res[n]['summary'] = dict(clean_c4=res[n]['identity']['weighted_f1'], perm_mean=float(np.mean(pc)), perm_worst=float(min(pc)),
                                 blur_1_5=res[n]['blur_1.5']['weighted_f1'], mixture_A=res[n]['mixture_A']['weighted_f1'],
                                 blur_0_7=res[n].get('blur_0.7', {}).get('weighted_f1'), mixture_nll=res[n]['mixture_A']['nll'],
                                 corrupted_mean_7=float(np.mean(pc + [res[n]['blur_1.5']['weighted_f1'], res[n]['mixture_A']['weighted_f1']])))
bs = FamilyBootstrap(m.group.to_numpy())
paired = {}
for a, b in [('B', 'A'), ('C', 'A'), ('D', 'A'), ('E', 'A'), ('F', 'A'), ('E', 'B'), ('E', 'C'), ('F', 'C'), ('D', 'DN'), ('E', 'EN'), ('A', 'A4')]:
    paired[f'{a}-{b}'] = {}
    for cond in ['identity', 'mixture_A', 'blur_1.5'] + [f'perm_{p}' for p in PERMS]:
        if (a, cond) in P and (b, cond) in P:
            paired[f'{a}-{b}'][cond] = dict(delta=res[a][cond]['weighted_f1'] - res[b][cond]['weighted_f1'], **bs.paired_delta(y, P[(a, cond)].argmax(1), P[(b, cond)].argmax(1)))
    # pooled permutation (5x rows, family bootstrap replicated per copy)
    if all((a, f'perm_{p}') in P and (b, f'perm_{p}') in P for p in PERMS):
        qa = np.concatenate([P[(a, f'perm_{p}')].argmax(1) for p in PERMS]); qb = np.concatenate([P[(b, f'perm_{p}')].argmax(1) for p in PERMS]); yy = np.tile(y, 5)
        bs5 = FamilyBootstrap(np.tile(m.group.to_numpy(), 5)) if False else None
        w5 = np.tile(bs.w, (1, 5)); dd = np.empty(bs.reps)
        for r in range(bs.reps):
            dd[r] = weighted_f1_cm(confusion(yy, qa, w5[r])) - weighted_f1_cm(confusion(yy, qb, w5[r]))
        paired[f'{a}-{b}']['perm_pooled'] = dict(delta=weighted_f1_cm(confusion(yy, qa)) - weighted_f1_cm(confusion(yy, qb)), ci95=np.quantile(dd, [.025, .975]).tolist())

# complementarity under corruption: HP6 vs X58 / DELLP
comp_c = {}
for cond in cfg['conditions_common']:
    if cond not in available['HP6']: continue
    q6 = available['HP6'][cond].argmax(1) == y
    for o in ['X58', 'DELLP']:
        qo = available[o][cond].argmax(1) == y
        comp_c[f'HP6|{o}|{cond}'] = dict(hp6_acc=float(q6.mean()), other_acc=float(qo.mean()), only_hp6=int((q6 & ~qo).sum()), only_other=int((~q6 & qo).sum()),
                                         both_wrong=int((~q6 & ~qo).sum()), error_corr=float(np.corrcoef(~q6, ~qo)[0, 1]))
standalone = {c: {cond: dict(weighted_f1=metrics(p, y)['weighted_f1'], c0_f1=metrics(p, y)['per_class']['0']['f1']) for cond, p in v.items()} for c, v in available.items()}

# fold-4 exploratory
m4 = m[m.fold == 4].reset_index(drop=True); y4 = m4.label.to_numpy(); sel4 = (m.fold == 4).to_numpy()
def x58f4(pol, cond):
    return load_probs(X58W5 / 'final/metrics' / f'{pol}_seed43_fold4' / f'{cond}.csv', m4)
F4 = {}
for cond in CONDS:
    d = {}
    if cond in available['HP6']: d['HP6'] = available['HP6'][cond][sel4]
    if cond in available['DELLP']: d['DELLP'] = available['DELLP'][cond][sel4]
    for tag, pol in [('X58O', 'baseline'), ('X58P', 'perm'), ('X58PB', 'permblur'), ('X58M', 'mild')]:
        d[tag] = x58f4(pol, cond)
    F4[cond] = d
assert np.abs(F4['identity']['X58O'] - available['X58']['identity'][sel4]).max() < 1e-6, 'X58 fold-4 baseline equals OOF slice'
bs4 = FamilyBootstrap(m4.group.to_numpy())
f4 = {}; f4P = {}
for n, w in cfg['fold4_exploratory_x58_robust'].items():
    if n == 'description': continue
    f4[n] = {}
    for cond in CONDS:
        if not all(c in F4[cond] for c in w): continue
        p = ens([(wt, F4[cond][c]) for c, wt in w.items()]); f4P[(n, cond)] = p; mm = metrics(p, y4)
        f4[n][cond] = dict(weighted_f1=mm['weighted_f1'], macro_f1=mm['macro_f1'], c0_f1=mm['per_class']['0']['f1'], c0_recall=mm['per_class']['0']['recall'], nll=mm['nll'])
    pc = [f4[n][f'perm_{p}']['weighted_f1'] for p in PERMS if f'perm_{p}' in f4[n]]
    if len(pc) == 5:
        f4[n]['summary'] = dict(clean=f4[n]['identity']['weighted_f1'], c0_f1=f4[n]['identity']['c0_f1'], perm_mean=float(np.mean(pc)), blur_1_5=f4[n]['blur_1.5']['weighted_f1'],
                                blur_0_7=f4[n].get('blur_0.7', {}).get('weighted_f1'), mixture_A=f4[n]['mixture_A']['weighted_f1'])
f4paired = {}
for a, b in [('G3', 'G1'), ('G4', 'G1'), ('G5', 'G1'), ('G2', 'G1'), ('G1', 'G0'), ('G8', 'G1')]:
    f4paired[f'{a}-{b}'] = {cond: dict(delta=f4[a][cond]['weighted_f1'] - f4[b][cond]['weighted_f1'], **bs4.paired_delta(y4, f4P[(a, cond)].argmax(1), f4P[(b, cond)].argmax(1)))
                            for cond in ['identity', 'mixture_A', 'blur_1.5'] if (a, cond) in f4P and (b, cond) in f4P}
dump(W / 'robustness_results/robustness.json', dict(matrix_sha256=sha(cfgp), complete_oof=res, paired=paired, corruption_complementarity=comp_c, standalone=standalone,
     fold4_exploratory=f4, fold4_paired=f4paired, available={c: sorted(v) for c, v in available.items()},
     notes=['Common benchmark: Dell and X58 use byte-identical ps_transforms.py and identical per-id mixture seeds; HP predictions generated in Wave 10 with the same transforms on native 256px images.',
            'Dell has no blur_0.7 predictions; candidates containing Dell are not evaluated on blur_0.7.',
            'Fold-4 X58 robust results are exploratory (525 rows, 35 class-0 examples) and not complete OOF evidence.']))
rows = [dict(candidate=n, **v['summary']) for n, v in res.items() if 'summary' in v]
t = pd.DataFrame(rows); t.to_csv(W / 'robustness_results/robustness_summary.csv', index=False)
t4 = pd.DataFrame([dict(candidate=n, **v['summary']) for n, v in f4.items() if 'summary' in v]); t4.to_csv(W / 'robustness_results/fold4_exploratory_summary.csv', index=False)
pd.set_option('display.width', 250)
print(t.round(4).to_string()); print(t4.round(4).to_string())
for k, v in paired.items(): print(k, {c: (round(x['delta'], 4), [round(z, 4) for z in x['ci95']]) for c, x in v.items() if c in ('identity', 'mixture_A', 'blur_1.5', 'perm_pooled')})
for k, v in f4paired.items(): print('F4', k, {c: (round(x['delta'], 4), [round(z, 4) for z in x['ci95']]) for c, x in v.items()})
print({k: {c: round(x['weighted_f1'], 4) for c, x in v.items()} for k, v in standalone.items()})
