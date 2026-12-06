"""Is the class-mix drift of 'blurred' / 'dark' test images explained by galaxy size? Compare predicted class mix
blurred vs unblurred within the same area quintile (area is nearly blur-invariant), and dark vs normal likewise."""
import numpy as np, pandas as pd
from pathlib import Path
S = Path('/tmp/claude-1000/s/595351790101/scratchpad'); W = Path.home()/'AN2DL-HP-foundation/outputs/runs/hp'
ref = pd.read_csv(W/'weight_edit_20261204/inputs/k21_submit/S-next-13_k21ctl42-43-44_tpu_b/probabilities.csv').set_index('id')
pred = ref[[f'p{i}' for i in range(10)]].to_numpy().argmax(1); ids = ref.index
nz = pd.read_csv(S/'x58/test_noise.csv').set_index('id').reindex(ids)
kh = pd.read_csv(S/'x58/test_khat.csv').set_index('id').khat.reindex(ids)
sky = pd.read_csv(W/'grey_swap_20261129/test_stats.csv').set_index('id').med.reindex(ids)
d = pd.DataFrame({'pred': pred, 'area': nz.area.values, 'flux': nz.flux.values, 'kh': kh.values, 'sky': sky.values}, index=ids)
d['aq'] = pd.qcut(d.area, 5, labels=False)
def mix(x): return np.bincount(x, minlength=10) / max(len(x), 1)
for name, A, B in [('blurred kh>1.6 vs kh<1.35', d.kh > 1.6, d.kh < 1.35), ('dark sky<30 vs 30-55', d.sky < 30, (d.sky >= 30) & (d.sky <= 55))]:
    print(f'\n== {name}: within-area-quintile difference of predicted class mix (pts), size-matched')
    tot = np.zeros(10); wsum = 0
    for q in range(5):
        a, b = d[A & (d.aq == q)], d[B & (d.aq == q)]
        dd = 100 * (mix(a.pred.values) - mix(b.pred.values)); tot += dd * len(a); wsum += len(a)
        print(f' area q{q} nA {len(a):5d} nB {len(b):5d}  ' + ' '.join(f'{x:+5.1f}' for x in dd))
    tot /= wsum
    print(f' size-matched avg (weighted by group A)  ' + ' '.join(f'{x:+5.1f}' for x in tot), ' TV %.1f pts' % (0.5 * np.abs(tot).sum()))
    raw = 100 * (mix(d[A].pred.values) - mix(d[B].pred.values))
    print(f' raw (unmatched)                         ' + ' '.join(f'{x:+5.1f}' for x in raw), ' TV %.1f pts' % (0.5 * np.abs(raw).sum()))
    print(' share of group A per area quintile', np.round(np.bincount(d[A].aq.astype(int), minlength=5) / A.sum(), 2), 'group B', np.round(np.bincount(d[B].aq.astype(int), minlength=5) / B.sum(), 2))
