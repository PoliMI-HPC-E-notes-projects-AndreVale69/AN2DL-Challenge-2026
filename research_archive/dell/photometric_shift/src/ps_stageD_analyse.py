"""Stage D analysis: matched arms vs the in-loop control (policy 'none'), same fold/seed.
Clean metric = D4 on clean fold 4 (primary, same protocol as W7 control); robustness = C4 benchmarks."""
import sys, json, glob
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from ps_metrics import metrics, paired_bootstrap, mf1
O = Path(__file__).resolve().parents[1]; RUNS = O / 'runs'
BENCH = ['perm_RBG', 'perm_GRB', 'perm_GBR', 'perm_BRG', 'perm_BGR', 'grayscale', 'sat_2.0', 'gamma_0.5', 'gamma_2.0', 'blur_1.0', 'blur_1.5', 'mixture_A']
rows = []
for d in sorted(RUNS.glob('PSD-*')):
    if not (d / 'eval_mixture_A_c4.npy').exists(): continue
    pol, rest = d.name[4:].split('_fold'); fold, seed = rest.split('_seed'); seed = int(seed)
    ctrl = RUNS / f'PSD-none_fold{fold}_seed{seed}'
    ids = pd.read_csv(d / 'eval_ids.csv'); y = ids.label.to_numpy(); g = ids.group.to_numpy()
    p = np.load(d / 'eval_clean_d4.npy'); pc = np.load(ctrl / 'eval_clean_d4.npy')
    r = metrics(y, p); b = paired_bootstrap(y, pc.argmax(1), p.argmax(1), g, reps=1000); bm = paired_bootstrap(y, pc.argmax(1), p.argmax(1), g, fn=mf1, reps=1000)
    row = dict(policy=pol, fold=int(fold), seed=seed, clean_wF1=r['weighted_f1'], clean_mF1=r['macro_f1'], clean_acc=r['accuracy'], clean_nll=r['nll'],
               d_clean_wF1=b['delta'], d_clean_lo=b['ci95'][0], d_clean_hi=b['ci95'][1], d_clean_mF1=bm['delta'],
               min_class_f1=min(r['per_class_f1']), f1_c0=r['per_class_f1'][0], f1_c4=r['per_class_f1'][4])
    cfg = json.loads((d / 'config.json').read_text()); row.update(train_s=cfg.get('training_seconds'), updates=cfg.get('updates'), exposures=cfg.get('exposures'))
    rb = []
    for c in BENCH:
        q = np.load(d / f'eval_{c}_c4.npy'); row[f'{c}'] = metrics(y, q)['weighted_f1']; rb.append(row[c])
    row['bench_mean'] = float(np.mean(rb)); row['perm_mean'] = float(np.mean([row[c] for c in BENCH if c.startswith('perm_')]))
    qa = np.load(ctrl / 'eval_mixture_A_c4.npy'); qb = np.load(d / 'eval_mixture_A_c4.npy')
    bb = paired_bootstrap(y, qa.argmax(1), qb.argmax(1), g, reps=1000); row.update(d_mixA=bb['delta'], d_mixA_lo=bb['ci95'][0], d_mixA_hi=bb['ci95'][1])
    rows.append(row)
R = pd.DataFrame(rows); R.to_csv(O / 'results/stageD_results.csv', index=False)
pd.set_option('display.width', 260)
print(R[['policy', 'fold', 'seed', 'clean_wF1', 'd_clean_wF1', 'd_clean_lo', 'd_clean_hi', 'clean_mF1', 'd_clean_mF1', 'min_class_f1', 'perm_mean', 'grayscale', 'blur_1.0', 'blur_1.5', 'gamma_2.0', 'mixture_A', 'd_mixA', 'd_mixA_lo', 'd_mixA_hi', 'bench_mean', 'train_s']].round(3).to_string())
if R.seed.nunique() > 1:
    print(R.groupby(['fold', 'policy'])[['clean_wF1', 'd_clean_wF1', 'clean_mF1', 'perm_mean', 'mixture_A', 'bench_mean']].agg(['mean', 'std']).round(4).to_string())
