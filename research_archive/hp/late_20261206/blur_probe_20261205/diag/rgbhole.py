"""Estimate how many test images are channel-permuted but NOT corrected by the deployed selective RGB policy
(non-identity argmax with p>=.8 is corrected; everything else is predicted as if the order were RGB).
Estimator: share of images whose galaxy-core|sky channel ordering is train-typical (unpermuted .679, permuted ~.07)."""
import numpy as np, pandas as pd, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from colour import run
W = Path.home()/'AN2DL-HP-foundation/outputs/runs/hp'
if __name__ == '__main__':
    tr = run('train', pd.read_csv('x58/clean_modes.csv').id.to_numpy()[1500:2985])   # held-out half of clean train for the reference rate
    def typ(F):
        o = [''.join('RGB'[k] for k in np.argsort(-f[:3])) + '|' + ''.join('RGB'[k] for k in np.argsort(-f[3:])) for f in F]
        return np.isin(o, ['RGB|RGB', 'BGR|RGB'])
    t_un = typ(tr).mean()
    z = np.load(W/'snext7_hp6_rgb_20261130/from_dell/final_selective_rgb_20261129_posterior_scan.npz')
    post = pd.DataFrame(z['posterior'], index=z['id']); arg = post.values.argmax(1); pmax = post.values.max(1)
    flagged = (arg != 0) & (pmax >= .8)
    kh = pd.read_csv('x58/test_khat.csv').set_index('id').khat.reindex(post.index).to_numpy()
    sky = pd.read_csv(W/'grey_swap_20261129/test_stats.csv').set_index('id').med.reindex(post.index).to_numpy()
    F = run('test', post.index[flagged].to_numpy()[:800]); t_perm = typ(F).mean()
    print(f'reference typical share: unpermuted train {t_un:.3f}, flagged-permuted test {t_perm:.3f}')
    tot = 0
    blur = np.select([kh > 1.6, kh < 1.35], ['blur', 'clean'], 'mid/na')
    for b in ('clean', 'mid/na', 'blur'):
        for d in ('dark<30', 'normal'):
            m = ~flagged & (blur == b) & ((sky < 30) if d == 'dark<30' else ~(sky < 30))
            if m.sum() < 30: continue
            t = typ(run('test', post.index[m].to_numpy())).mean(); x = np.clip((t_un - t) / (t_un - t_perm), 0, 1)
            tot += x * m.sum()
            print(f'not corrected | {b:6s} {d:8s} n={m.sum():5d} typical {t:.3f} -> est. permuted {x:.2f} (~{x*m.sum():.0f} images)')
    print(f'TOTAL estimated permuted-but-uncorrected test images: ~{tot:.0f} of {len(post)} ({100*tot/len(post):.1f}%)')
