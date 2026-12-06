import numpy as np, pandas as pd
from pathlib import Path
S = Path('/tmp/claude-1000/s/595351790101/scratchpad')
kh = pd.read_csv(S/'x58/test_khat.csv').set_index('id').khat
nz = pd.read_csv(S/'x58/test_noise.csv').set_index('id')
sky = pd.read_csv(Path.home()/'AN2DL-HP-foundation/outputs/runs/hp/grey_swap_20261129/test_stats.csv').set_index('id').med
d = nz.join(kh, how='left').join(sky.rename('skymed'))
d['blur'] = np.where(d.khat > 1.6, 'blurred', np.where(d.khat < 1.35, 'unblurred', 'mid'))
d.loc[d.khat.isna(), 'blur'] = 'nan(grey?)'
d['rho1'] = d[['acfR_01','acfG_01','acfB_01','acfR_10','acfG_10','acfB_10']].mean(axis=1)
d['rho2'] = d[['acfR_02','acfG_02','acfB_02','acfR_20','acfG_20','acfB_20']].mean(axis=1)
print(d.blur.value_counts().to_dict())
q = lambda s: ' '.join(f'{x:8.2f}' for x in s.quantile([.1,.25,.5,.75,.9]))
for c in ['flux','r50','r90','area','cen_off','skymed','noise_G','rho1','rho2','sky_frac']:
    print(f'{c:9s}', ' | '.join(f'{g[:9]:9s} {q(d.loc[d.blur==g, c])}' for g in ('unblurred','blurred')))
# train clean modes for reference: mode mix
tm = pd.read_csv(S/'x58/clean_modes.csv'); print('train clean mode mix', tm['mode'].value_counts(normalize=True).round(3).to_dict())
