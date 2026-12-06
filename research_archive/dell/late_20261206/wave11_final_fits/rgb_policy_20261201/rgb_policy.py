"""Astra 6.2 #2 (2026-12-01): is the selective-RGB threshold (.80, fixed in Wave12) leaving recoverable error?
Replays the cached S-next-5 development batches (D2_full s42, OOF folds 1-4; both 'original_d4' and posterior
'soft_conf_tta' predictions per condition), recomputes the fold-fitted six-order posterior, and scores policies
'use soft when max>=thr and argmax!=identity' for thr in .8/.6/.5/.4/0, plus 'always soft'. Development images only,
no test images, no fitting. Reports D2 alone and .35 HP6 + .65 D2 (HP6 = wave12 robust member, uncorrected)."""
import os, sys, json
from pathlib import Path
ROOT = Path(os.environ['WAVE10_ROOT']).resolve(); RUN = ROOT / 'outputs/runs/dell/wave11_foundation_optimization_20261128'
sys.path[:0] = [str(RUN / 'phase2/source'), str(RUN / 'source')]
import numpy as np, pandas as pd
import core as C, worker as W, scoring as S, robust as R
from sklearn.metrics import f1_score
S5 = RUN / 'final_s_next/S-next-5_validation'; CONDS = ('clean_d4', *C.ROBUST); FOLDS = (1, 2, 3, 4)
m = C.development(); m = m[m.fold.isin(FOLDS)].reset_index(drop=True)
orig = {k: np.empty((len(m), 10)) for k in CONDS}; soft = {k: np.empty((len(m), 10)) for k in CONDS}; post = {k: np.empty((len(m), 6)) for k in CONDS}
extract, _ = C.historical()
for f in FOLDS:
    p = S5 / f'fold{f}'; part = m[m.fold == f].reset_index(drop=True); helper = C.read(R.BOOT / f'fold{f}' / 'permutation_model.json')
    idx = np.flatnonzero(m.fold.to_numpy() == f); o = {k: [] for k in CONDS}; s = {k: [] for k in CONDS}; q = {k: [] for k in CONDS}
    for j in range(0, len(part), 32):
        ids = part.id.iloc[j:j + 32].to_numpy(str); raw = W.read_images(ids, ROOT / 'data/train')
        with np.load(p / 'batches' / f'{j:05}.npz', allow_pickle=False) as a:
            assert np.array_equal(a['id'], ids)
            for cond in CONDS:
                obs = W.corrupt(raw, ids, cond, extract) if cond == 'mixture_A' else R.permute(raw, 'RGB' if cond == 'clean_d4' else cond[5:])
                q[cond].append(R.posterior_features(np.stack([R.features(im) for im in obs]), helper)); o[cond].append(a[cond][:, 0]); s[cond].append(a[cond][:, 1])
    for cond in CONDS:
        orig[cond][idx] = np.concatenate(o[cond]); soft[cond][idx] = np.concatenate(s[cond]); post[cond][idx] = np.concatenate(q[cond])
    print('fold', f, flush=True)
y = m.label.to_numpy(); hp = {c: S.member('HP6', c) for c in CONDS}
# S.member rows are in development order; align
print('len m', len(m), 'len hp', {c: len(v) for c, v in hp.items()}); assert all(len(v) == len(m) for v in hp.values())
wf = lambda p: f1_score(y, p.argmax(1), average='weighted')
res = {}
for thr in (.8, .6, .5, .4, .0, -1):
    r = {}
    for cond in CONDS:
        pm = post[cond]; mask = np.ones(len(y), bool) if thr < 0 else (pm.max(1) >= thr) & (pm.argmax(1) != 0)
        d2 = np.where(mask[:, None], soft[cond], orig[cond]); r[cond] = dict(cov=round(float(mask.mean()), 3), d2=round(wf(d2), 4), blend=round(wf(.35 * hp[cond] + .65 * d2), 4))
    perms = [c for c in CONDS if c.startswith('perm_')]
    r['perm_mean'] = dict(d2=round(np.mean([r[c]['d2'] for c in perms]), 4), blend=round(np.mean([r[c]['blend'] for c in perms]), 4))
    res[str(thr)] = r; print('thr', thr, json.dumps({k: v for k, v in r.items() if k in ('clean_d4', 'perm_mean', 'mixture_A')}), flush=True)
json.dump(res, open(Path(__file__).parent / 'results.json', 'w'), indent=1)
