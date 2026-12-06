"""Robustness of the colour-order estimator: does blur itself change the typical-ordering share of UNPERMUTED images?"""
import numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter
from concurrent.futures import ProcessPoolExecutor
R = Path.home()/'AN2DL-Challenge-2026/data'
def feat(args):
    i, s, g = args
    a = np.asarray(Image.open(R/'train'/f'{i}.png').convert('RGB'), dtype=np.float32)
    if s: a = np.clip(np.rint(gaussian_filter(a, (s, s, 0))), 0, 255)
    if g != 1: a = np.clip(np.rint(a * g), 0, 255)
    sky = np.median(np.concatenate([a[:16].reshape(-1, 3), a[-16:].reshape(-1, 3)]), 0)
    L = gaussian_filter(a.mean(2), 2); c = L[96:160, 96:160]
    m = np.zeros_like(L, bool); m[96:160, 96:160] = c > np.percentile(c, 75)
    core = a[m].mean(0) - sky
    o = ''.join('RGB'[k] for k in np.argsort(-core)) + '|' + ''.join('RGB'[k] for k in np.argsort(-sky))
    return o in ('RGB|RGB', 'BGR|RGB')
if __name__ == '__main__':
    ids = pd.read_csv('x58/clean_modes.csv').id.to_numpy()[1500:2985]
    with ProcessPoolExecutor(4) as ex:
        for s, g in [(0, 1), (0.8, 1), (0.5, 1), (0, 0.65)]:
            r = np.array(list(ex.map(feat, [(i, s, g) for i in ids], chunksize=32)))
            print(f'unpermuted train, blur {s}, gain {g}: typical share {r.mean():.3f}')
