"""Which corruption reproduces the test 'blur' noise signature (rho1, rho2)? Gaussian blur vs down-up resampling."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path.home()/'AN2DL-HP-foundation/outputs/runs/hp/blur_probe_20261205'))
from blur_probe import acf, raw, blur
from concurrent.futures import ProcessPoolExecutor
def downup(a, f, m):
    im = Image.fromarray(a.astype(np.uint8)); s = max(8, int(round(256 * f)))
    return np.asarray(im.resize((s, s), m).resize((256, 256), m), dtype=np.float32)
B, C, L = Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS
V = [('gauss 0.5', lambda a: blur(a, .5)), ('gauss 0.65', lambda a: blur(a, .65)), ('gauss 0.8', lambda a: blur(a, .8)),
     ('down-up 0.75 bilinear', lambda a: downup(a, .75, B)), ('down-up 0.5 bilinear', lambda a: downup(a, .5, B)),
     ('down-up 0.75 bicubic', lambda a: downup(a, .75, C)), ('down-up 0.5 bicubic', lambda a: downup(a, .5, C)), ('down-up 0.625 bicubic', lambda a: downup(a, .625, C)),
     ('down-up 0.5 lanczos', lambda a: downup(a, .5, L))]
def one(i): a = raw('train', i); return [acf(f(a)) for _, f in V]
if __name__ == '__main__':
    ids = pd.read_csv('x58/clean_modes.csv').id.sample(120, random_state=0).to_numpy()
    with ProcessPoolExecutor(6) as ex: R = np.array(list(ex.map(one, ids)))
    print('test reference: kh 1.6-2.2 rho1 .556 rho2 +.107 | kh>2.2 rho1 .616 rho2 +.257 | unblurred .392 / -.012')
    for k, (n, _) in enumerate(V): print(f'{n:24s} median rho1 {np.median(R[:, k, 0]):.3f} rho2 {np.median(R[:, k, 1]):+.3f}')
