"""Label-free test diagnostic: does S-next-13b predict a different class mix on corrupted test subgroups?
If corruptions were applied independently of class, every subgroup should show the same class mix."""
import numpy as np, pandas as pd
from pathlib import Path
S = Path('/tmp/claude-1000/s/595351790101/scratchpad'); W = Path.home()/'AN2DL-HP-foundation/outputs/runs/hp'
I = W/'weight_edit_20261204/inputs'; F = I/'dell_final'; PC = [f'p{i}' for i in range(10)]
ref = pd.read_csv(I/'k21_submit/S-next-13_k21ctl42-43-44_tpu_b/probabilities.csv').set_index('id')
ids = ref.index
def P(p): return pd.read_csv(p).set_index('id').loc[ids, PC].to_numpy()
T = I/'score/kaggle/dl_k21/out'; tid = pd.read_csv(T/'test_ids.csv').id
mem = {'blend13b': ref[PC].to_numpy(),
       'hp6': P(F/'final_s_next7_20261130/hp6_rgb_probabilities.csv'),
       'ctl': np.mean([pd.DataFrame(np.load(T/f'ctl_s{s}/test_fold{f}.npy'), index=tid).loc[ids].to_numpy() for s in (42,43,44) for f in (1,2,3,4)], 0),
       'lp': np.mean([P(F/f'final_lp_20261201/d2_s{s}_probabilities.csv') for s in (42,43,44)], 0),
       'cnb': np.mean([P(F/f'final_cnb_20261130/d2_s{s}_probabilities.csv') for s in (42,43)], 0),
       'cnl': np.mean([P(F/f'final_cnl_20261130/d2_s{s}_probabilities.csv') for s in (42,43,44)], 0)}
rgb = pd.read_csv(W/'kaggle_d2arms_20261130/bundle7/test_rgb_order.csv').set_index('id').loc[ids, 'order']
sky = pd.read_csv(W/'grey_swap_20261129/test_stats.csv').set_index('id').loc[ids, 'med']
kh = pd.read_csv(S/'x58/test_khat.csv').set_index('id').khat.reindex(ids)
nz = pd.read_csv(S/'x58/test_noise.csv').set_index('id').reindex(ids)
rho1 = nz[['acfR_01','acfG_01','acfB_01','acfR_10','acfG_10','acfB_10']].mean(1)
groups = {
 'all': np.ones(len(ids), bool),
 'RGB identity': (rgb == 'RGB').to_numpy(), 'RGB permuted (argmax)': (rgb != 'RGB').to_numpy(),
 'sky dark <30': (sky < 30).to_numpy(), 'sky normal 30-55': ((sky >= 30) & (sky <= 55)).to_numpy(), 'sky bright >55': (sky > 55).to_numpy(),
 'unblurred khat<1.35': (kh < 1.35).to_numpy(), 'blurred khat>1.6': (kh > 1.6).to_numpy(),
}
tr = pd.read_csv(Path.home()/'AN2DL-Challenge-2026/data/train.csv')
cm = pd.read_csv(S/'x58/clean_modes.csv'); clean = tr[tr.id.isin(cm.id)]
prior = np.bincount(clean.label, minlength=10) / len(clean)
print('clean train prior %  ', ' '.join(f'{100*x:5.1f}' for x in prior), ' n', len(clean))
for m in ('blend13b', 'hp6', 'cnl'):
    p = mem[m]; a = p.argmax(1)
    print(f'\n== {m}: predicted class mix (%) per subgroup; conf = mean max prob; agreeHP6/CNL = argmax agreement')
    print(f'{"subgroup":24s} {"n":>6s} ' + ' '.join(f'{c:>5d}' for c in range(10)) + '   conf  agHP6 agCNL')
    for g, msk in groups.items():
        h = np.bincount(a[msk], minlength=10) / msk.sum()
        print(f'{g:24s} {msk.sum():6d} ' + ' '.join(f'{100*x:5.1f}' for x in h) +
              f'  {p[msk].max(1).mean():.3f}  {(mem["hp6"][msk].argmax(1)==a[msk]).mean():.3f} {(mem["cnl"][msk].argmax(1)==a[msk]).mean():.3f}')
# member pair agreement by subgroup (accuracy proxy)
print('\n== pairwise argmax agreement by subgroup')
pairs = [('hp6','cnl'),('hp6','lp'),('lp','cnl'),('cnb','cnl'),('ctl','cnl'),('hp6','ctl')]
print(f'{"subgroup":24s} ' + ' '.join(f'{a+"-"+b:>9s}' for a,b in pairs))
for g, msk in groups.items():
    print(f'{g:24s} ' + ' '.join(f'{(mem[a][msk].argmax(1)==mem[b][msk].argmax(1)).mean():9.3f}' for a,b in pairs))
np.save(S/'diag/groups.npy', np.stack(list(groups.values())))
