import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score
W = Path.home()/'AN2DL-HP-foundation/outputs/runs/hp'; K = W/'weight_edit_20261204/inputs/score/kaggle/dl_k21/out'
PC = [f'p{i}' for i in range(10)]
tid = pd.read_csv(K/'test_ids.csv').id
kh = pd.read_csv('x58/test_khat.csv').set_index('id').khat.reindex(tid).to_numpy()
nz = pd.read_csv('x58/test_noise.csv').set_index('id').reindex(tid); aq = pd.qcut(nz.area, 5, labels=False).to_numpy()
z = np.load(W/'snext7_hp6_rgb_20261130/from_dell/final_selective_rgb_20261129_posterior_scan.npz')
post = pd.DataFrame(z['posterior'], index=z['id']).loc[tid].to_numpy(); unperm = (post.argmax(1) == 0) & (post.max(1) >= .95)
def drift(pred, A, B):
    tot = np.zeros(10); n = 0
    for q in range(5):
        a, b = A & (aq == q), B & (aq == q); tot += (np.bincount(pred[a], minlength=10)/a.sum() - np.bincount(pred[b], minlength=10)/b.sum()) * a.sum(); n += a.sum()
    return 100 * tot / n
def arm_stats(arm, cells):
    oof = pd.concat([pd.read_csv(K/f'{arm}_s{s}/fold{f}.csv').assign(seed=s) for s, f in cells])
    w = np.mean([f1_score(g.label, g[PC].to_numpy().argmax(1), average='weighted') for _, g in oof.groupby('seed')])
    P = np.mean([np.load(K/f'{arm}_s{s}/test_fold{f}.npy') for s, f in cells], 0); pred = P.argmax(1)
    d = drift(pred, kh > 1.6, kh < 1.35); du = drift(pred, (kh > 1.6) & unperm, (kh < 1.35) & unperm)
    return w, d, du, P
for title, cells in [('ALL 4 folds x seeds 42-44 (ctl vs llrdta)', [(s, f) for s in (42, 43, 44) for f in (1, 2, 3, 4)]),
                     ('seed 42, 4 folds (adds llrd)', [(42, f) for f in (1, 2, 3, 4)]),
                     ('folds 1-2 x seeds 42-44 (all four arms)', [(s, f) for s in (42, 43, 44) for f in (1, 2)])]:
    print(f'\n== {title}')
    print(f'{"arm":9s} {"meanOOFwF1":>10s} | blurred-unblurred class-mix drift (size-matched, pts) 0..9   TV | TV(unpermuted only) | test argmax agree w/ ctl')
    base = None
    for arm in ('ctl', 'llrd', 'llrdta', 'llrdtals'):
        if not all((K/f'{arm}_s{s}/fold{f}.csv').exists() for s, f in cells): continue
        w, d, du, P = arm_stats(arm, cells)
        if base is None: base = P.argmax(1)
        print(f'{arm:9s} {w:10.4f} | ' + ' '.join(f'{x:+5.1f}' for x in d) + f' {0.5*np.abs(d).sum():4.1f} | {0.5*np.abs(du).sum():4.1f} | {(P.argmax(1) == base).mean():.3f}')
