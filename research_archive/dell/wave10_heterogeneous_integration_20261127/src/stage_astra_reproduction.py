"""Independent reproduction of Astra's most important quantitative claims (primary-agent code, not Astra's scripts)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0, str(Path(__file__).parent))
from w10common import *

reg = {r['model_id']: r for r in json.loads((W / 'registry/registry.json').read_text())}
m = manifest(); y = m.label.to_numpy(); folds = m.fold.to_numpy()
P = {k: load_probs(reg[v]['clean_oof'], m) for k, v in {'HP6': 'HP6', 'X58': 'X58_C4_S43', 'DP': 'DELL_PERM_3SEED', 'DN': 'DELL_NONE_3SEED', 'DP42': 'DELL_PERM_S42'}.items()}
bs = FamilyBootstrap(m.group.to_numpy())
out = {}
def cmp(name, pa, pb):
    qa, qb = pa.argmax(1), pb.argmax(1); ma, mb = metrics(pa, y, folds), metrics(pb, y, folds)
    out[name] = dict(a=ma['weighted_f1'], b=mb['weighted_f1'], delta=ma['weighted_f1'] - mb['weighted_f1'], **bs.paired_delta(y, qa, qb),
                     fold_delta={f: ma['fold_weighted_f1'][f] - mb['fold_weighted_f1'][f] for f in ma['fold_weighted_f1']})
F = ens([(.6, P['HP6']), (.2, P['X58']), (.2, P['DP'])]); FN = ens([(.6, P['HP6']), (.2, P['X58']), (.2, P['DN'])])
B = ens([(.5, P['HP6']), (.5, P['X58'])])
cmp('claim1_F_vs_HP6', F, P['HP6'])
cmp('F_vs_B', F, B)
cmp('claim2_F_vs_F_with_DellNone', F, FN)
cmp('F_vs_F_with_Dell_seed42_only', F, ens([(.6, P['HP6']), (.2, P['X58']), (.2, P['DP42'])]))
# claim 3: logit-mean HP6 views in the 60/20/20 blend
hp = np.zeros((len(y), 10)); pos = {i: k for k, i in enumerate(m.id)}
for f in FOLDS:
    z = np.load(HP5 / 'train/six_block' / f'fold{f}' / 'view_logits.npz'); L = z['logits'].astype(np.float64).mean(1)
    L -= L.max(1, keepdims=True); e = np.exp(L); hp[[pos[i] for i in z['ids']]] = e / e.sum(1, keepdims=True)
cmp('claim3_F_logitmeanHP6_vs_F', ens([(.6, hp), (.2, P['X58']), (.2, P['DP'])]), F)
cmp('claim3_B_logitmeanHP6_vs_B', ens([(.5, hp), (.5, P['X58'])]), B)
# claim 4/5: X58 fold-4 class-0 ranking vs argmax
m4 = m[m.fold == 4].reset_index(drop=True); y4 = m4.label.to_numpy(); c0 = []
for pol in ['baseline', 'perm', 'permblur', 'mild']:
    for cond in ['identity', 'perm_BGR', 'grayscale', 'blur_1.5']:
        p = load_probs(X58W5 / 'final/metrics' / f'{pol}_seed43_fold4' / f'{cond}.csv', m4); q = p.argmax(1)
        rank = (-p).argsort(1).argsort(1)[np.arange(len(y4)), 0]
        c0.append(dict(policy=pol, cond=cond, auroc=roc_auc_score(y4 == 0, p[:, 0]), ap=average_precision_score(y4 == 0, p[:, 0]), pred0=int((q == 0).sum()),
                       tp0=int(((q == 0) & (y4 == 0)).sum()), top3_pos=int((rank[y4 == 0] < 3).sum()), to7=int(((q == 7) & (y4 == 0)).sum()),
                       mean_p0_pos=float(p[y4 == 0, 0].mean()), mean_p0_neg=float(p[y4 != 0, 0].mean())))
out['x58_class0_fold4'] = c0
dump(W / 'astra_independent_review/primary_reproduction.json', out)
for k, v in out.items():
    if k != 'x58_class0_fold4': print(k, round(v['a'], 6), round(v['b'], 6), round(v['delta'], 5), [round(t, 5) for t in v['ci95']], {f: round(d, 4) for f, d in v['fold_delta'].items()})
print(pd.DataFrame(c0).round(3).to_string())
