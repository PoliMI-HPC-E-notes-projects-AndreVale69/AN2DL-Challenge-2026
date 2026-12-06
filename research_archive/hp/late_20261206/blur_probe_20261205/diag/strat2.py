import numpy as np, pandas as pd
from pathlib import Path
S = Path('/tmp/claude-1000/s/595351790101/scratchpad'); W = Path.home()/'AN2DL-HP-foundation/outputs/runs/hp'
I = W/'weight_edit_20261204/inputs'; F = I/'dell_final'; PC = [f'p{i}' for i in range(10)]
ref = pd.read_csv(I/'k21_submit/S-next-13_k21ctl42-43-44_tpu_b/probabilities.csv').set_index('id'); ids = ref.index
def P(p): return pd.read_csv(p).set_index('id').loc[ids, PC].to_numpy()
T = I/'score/kaggle/dl_k21/out'; tid = pd.read_csv(T/'test_ids.csv').id
mem = {'blend13b': ref[PC].to_numpy(), 'hp6': P(F/'final_s_next7_20261130/hp6_rgb_probabilities.csv'),
       'ctl': np.mean([pd.DataFrame(np.load(T/f'ctl_s{s}/test_fold{f}.npy'), index=tid).loc[ids].to_numpy() for s in (42,43,44) for f in (1,2,3,4)], 0),
       'lp': np.mean([P(F/f'final_lp_20261201/d2_s{s}_probabilities.csv') for s in (42,43,44)], 0),
       'cnb': np.mean([P(F/f'final_cnb_20261130/d2_s{s}_probabilities.csv') for s in (42,43)], 0),
       'cnl': np.mean([P(F/f'final_cnl_20261130/d2_s{s}_probabilities.csv') for s in (42,43,44)], 0)}
nz = pd.read_csv(S/'x58/test_noise.csv').set_index('id').reindex(ids)
kh = pd.read_csv(S/'x58/test_khat.csv').set_index('id').khat.reindex(ids).to_numpy()
sky = pd.read_csv(W/'grey_swap_20261129/test_stats.csv').set_index('id').med.reindex(ids).to_numpy()
aq = pd.qcut(nz.area, 5, labels=False).to_numpy()
def drift(pred, A, B):
    tot = np.zeros(10); n = 0
    for q in range(5):
        a, b = A & (aq == q), B & (aq == q)
        tot += (np.bincount(pred[a], minlength=10)/a.sum() - np.bincount(pred[b], minlength=10)/b.sum()) * a.sum(); n += a.sum()
    return 100 * tot / n
for name, A, B in [('blurred(kh>1.6) - unblurred(kh<1.35)', kh > 1.6, kh < 1.35), ('dark(sky<30) - normal(30-55)', sky < 30, (sky >= 30) & (sky <= 55)),
                   ('strong blur(kh>2.2) - unblurred', kh > 2.2, kh < 1.35)]:
    print(f'\n== size-matched drift of predicted class mix, {name}  (nA={A.sum()})')
    print(f'{"member":9s} ' + ' '.join(f'{c:>5d}' for c in range(10)) + '   TV')
    for m, p in mem.items():
        d = drift(p.argmax(1), A, B); print(f'{m:9s} ' + ' '.join(f'{x:+5.1f}' for x in d) + f'  {0.5*np.abs(d).sum():4.1f}')
