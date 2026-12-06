"""k21 natural experiment (same DINOv2 ViT-B/14 backbone, seeds 42-44, strict folds 1-4):
clean OOF wF1 per arm vs. label-free blur drift on test (size-matched class-mix difference blurred - unblurred)."""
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
print(f'{"arm":9s} {"OOF wF1 s42/43/44":>22s}  bag   | test drift blurred-unblurred (size-matched, pts): 0..9              TV  | TV unpermuted-only')
for arm in ('ctl', 'llrd', 'llrdta', 'llrdtals'):
    oof = []; P = []
    for s in (42, 43, 44):
        d = pd.concat([pd.read_csv(K/f'{arm}_s{s}/fold{f}.csv') for f in (1, 2, 3, 4)])
        oof.append(d)
        P.append(np.mean([np.load(K/f'{arm}_s{s}/test_fold{f}.npy') for f in (1, 2, 3, 4)], 0))
    w = [f1_score(d.label, d[PC].to_numpy().argmax(1), average='weighted') for d in oof]
    bag = f1_score(oof[0].label, np.mean([d.set_index('id').loc[oof[0].id, PC].to_numpy() for d in oof], 0).argmax(1), average='weighted')
    pred = np.mean(P, 0).argmax(1)
    dd = drift(pred, kh > 1.6, kh < 1.35); du = drift(pred, (kh > 1.6) & unperm, (kh < 1.35) & unperm)
    print(f'{arm:9s} {" ".join(f"{x:.4f}" for x in w):>22s} {bag:.4f} | ' + ' '.join(f'{x:+5.1f}' for x in dd) + f'  {0.5*np.abs(dd).sum():4.1f} | {0.5*np.abs(du).sum():4.1f}')
