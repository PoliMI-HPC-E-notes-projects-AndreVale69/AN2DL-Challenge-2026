"""Reproduction check (frozen rule): Wave8 rerun of Shared C4/N0 fold 4 vs archived wave4 baseline_seed43_fold4."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from w8_common import *  # noqa
_, va = members(4); y = va.label.to_numpy()
d, md = wc.verify_baseline(4); old = wc.check_probs(pd.read_csv(d / 'ordinary.csv'), va)
nd = O / 'runs/shared_c4_N0_seed43_fold4'; new = wc.check_probs(pd.read_csv(nd / 'ordinary.csv'), va)
ho, hn = j(d / 'history.json'), j(nd / 'history.json')
r = dict(max_abs_prob=float(np.abs(old - new).max()), mean_abs_prob=float(np.abs(old - new).mean()), argmax_agreement=float((old.argmax(1) == new.argmax(1)).mean()),
         wf1_archived=extra_metrics(y, old)['weighted_f1'], wf1_rerun=extra_metrics(y, new)['weighted_f1'],
         max_abs_train_loss_diff=float(max(abs(a['train_loss'] - b['train_loss']) for a, b in zip(ho, hn))),
         epoch1_train_loss=[ho[0]['train_loss'], hn[0]['train_loss']], archived_checkpoint_sha256=md['checkpoint_sha256'], rerun_checkpoint_sha256=sha(nd / 'last.pt'),
         note='CUDA kernels are not forced deterministic in either run (same default settings); tiny floating-point differences compound over 2000 updates.')
r['wf1_diff'] = r['wf1_rerun'] - r['wf1_archived']; r['accepted'] = bool(abs(r['wf1_diff']) <= .01 and r['argmax_agreement'] >= .95)
dump(O / 'metrics/reproduction_check.json', r); print(json.dumps(r, indent=1))
