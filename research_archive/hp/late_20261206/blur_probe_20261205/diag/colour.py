"""Independent, simple colour check: in unpermuted images galaxy light has a typical channel ordering.
Fraction of images whose galaxy-core channel ordering differs from the train-typical one, per test subgroup."""
import numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter
from concurrent.futures import ProcessPoolExecutor
R = Path.home()/'AN2DL-Challenge-2026/data'; W = Path.home()/'AN2DL-HP-foundation/outputs/runs/hp'
def feat(args):
    split, i = args
    a = np.asarray(Image.open(R/split/f'{i}.png').convert('RGB'), dtype=np.float32)
    sky = np.median(np.concatenate([a[:16].reshape(-1, 3), a[-16:].reshape(-1, 3)]), 0)
    L = gaussian_filter(a.mean(2), 2); c = L[96:160, 96:160]
    m = np.zeros_like(L, bool); m[96:160, 96:160] = c > np.percentile(c, 75)
    core = a[m].mean(0) - sky                       # background-subtracted core colour
    return np.concatenate([core / (np.abs(core).sum() + 1e-6), sky / sky.sum()])
def run(split, ids):
    with ProcessPoolExecutor(6) as ex: return np.array(list(ex.map(feat, [(split, i) for i in ids], chunksize=32)))
if __name__ == '__main__':
    cm = pd.read_csv('x58/clean_modes.csv').id.to_numpy()[:1500]
    tr = run('train', cm)
    z = np.load(W/'snext7_hp6_rgb_20261130/from_dell/final_selective_rgb_20261129_posterior_scan.npz')
    post = pd.DataFrame(z['posterior'], index=z['id']); arg = post.values.argmax(1); pmax = post.values.max(1)
    kh = pd.read_csv('x58/test_khat.csv').set_index('id').khat.reindex(post.index).to_numpy()
    rng = np.random.default_rng(1)
    groups = {'test clean, det=identity': (kh < 1.35) & (arg == 0), 'test clean, det=perm p>=.8': (kh < 1.35) & (arg != 0) & (pmax >= .8),
              'test blur, det=identity': (kh > 1.6) & (arg == 0), 'test blur, det=perm p>=.8': (kh > 1.6) & (arg != 0) & (pmax >= .8),
              'test blur, det=perm p<.8': (kh > 1.6) & (arg != 0) & (pmax < .8)}
    # reference: train core-colour order and sky-colour order
    def orders(F): return np.array([''.join('RGB'[k] for k in np.argsort(-f[:3])) + '|' + ''.join('RGB'[k] for k in np.argsort(-f[3:])) for f in F])
    o = pd.Series(orders(tr)); print('train clean (n=%d) top core|sky channel orderings:' % len(tr), o.value_counts(normalize=True).head(4).round(3).to_dict())
    top = set(o.value_counts(normalize=True).index[:2])
    print(f'  train share with a typical ordering (top-2): {o.isin(top).mean():.3f}')
    for g, m in groups.items():
        ids = post.index[m].to_numpy(); ids = rng.choice(ids, min(600, len(ids)), replace=False)
        oo = pd.Series(orders(run('test', ids)))
        print(f'{g:28s} n={len(ids):4d} typical-ordering share {oo.isin(top).mean():.3f}  top: {oo.value_counts(normalize=True).head(3).round(3).to_dict()}')
