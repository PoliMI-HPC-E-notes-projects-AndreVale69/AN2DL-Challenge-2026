"""Post-hoc (not in the frozen robustness matrix): F vs B under each corruption, prompted by Astra's emphasis on F."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from w10common import *
reg = {r['model_id']: r for r in json.loads((W / 'registry/registry.json').read_text())}
m = manifest(); y = m.label.to_numpy()
def sm(a): a = a - a.max(-1, keepdims=True); e = np.exp(a); return e / e.sum(-1, keepdims=True)
def hp6(cond):
    out = np.zeros((len(m), 10)); pos = {i: k for k, i in enumerate(m.id)}
    for f in FOLDS:
        z = np.load(W / 'robustness_results/hp_inference/six_block' / f'fold{f}_{cond}.npz'); out[[pos[i] for i in z['ids']]] = sm(z['logits'].astype(float)).mean(1)
    return out
X, D = reg['X58_C4_S43'], reg['DELL_PERM_3SEED']
get = lambda r, c: load_probs(r['clean_oof'] if (c == 'identity' and r is X) else r['corruption_oof'][c], m)
bs = FamilyBootstrap(m.group.to_numpy()); res = {}
conds = ['identity', 'mixture_A', 'blur_1.5'] + [f'perm_{p}' for p in PERMS]
qF, qB = {}, {}
for c in conds:
    h, x, d = hp6(c), get(X, c), get(D, c)
    qF[c] = ens([(.6, h), (.2, x), (.2, d)]).argmax(1); qB[c] = ens([(.5, h), (.5, x)]).argmax(1)
    res[c] = dict(F=weighted_f1_cm(confusion(y, qF[c])), B=weighted_f1_cm(confusion(y, qB[c])), **bs.paired_delta(y, qF[c], qB[c]))
yy = np.tile(y, 5); a = np.concatenate([qF[f'perm_{p}'] for p in PERMS]); b = np.concatenate([qB[f'perm_{p}'] for p in PERMS]); w5 = np.tile(bs.w, (1, 5))
dd = [weighted_f1_cm(confusion(yy, a, w5[r])) - weighted_f1_cm(confusion(yy, b, w5[r])) for r in range(bs.reps)]
res['perm_pooled'] = dict(delta=weighted_f1_cm(confusion(yy, a)) - weighted_f1_cm(confusion(yy, b)), ci95=np.quantile(dd, [.025, .975]).tolist())
dump(W / 'robustness_results/posthoc_F_vs_B.json', dict(note='Post-hoc comparison; not part of the frozen matrix.', results=res))
for k, v in res.items(): print(k, {kk: (round(vv, 4) if isinstance(vv, float) else [round(t, 4) for t in vv]) for kk, vv in v.items() if kk != 'p_le_0'})
