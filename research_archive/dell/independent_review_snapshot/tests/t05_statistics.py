"""T05 - statistical re-analysis of existing development OOF probabilities (no new predictions, no fold0).

  a. Recompute headline metrics (Dell 3-seed D4, HP seed42, HP70/Dell30) from saved probabilities.
  b. Pooled-OOF vs mean-of-fold weighted F1.
  c. Nested leave-one-fold-out selection over the exact Wave4 candidate grid (weights read from
     ensemble_candidates.csv): pick the best arm on 3 folds, score it on the 4th. Compares the
     honest nested estimate with the retrospective best-arm score (selection optimism).
  d. Group bootstrap of HP70/Dell30 - HP (2000 reps, seed 42) to reproduce the reported interval,
     plus per-fold deltas.
  e. Label-shift sensitivity: weighted F1 under importance re-weighting of the OOF set to alternative
     class priors derived only from the training data (all 4328 labels; non-grey; uniform).
  f. Independent ECE(15 equal-width bins) / NLL recomputation for HP seed42.
Usage: python t05_statistics.py <worktree-root>
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, log_loss
R = Path(sys.argv[1]); W4 = R/'outputs/runs/dell/wave4/oof_v1'; W3 = R/'outputs/runs/dell/wave3/adaptive_confirmation'
PC = [f'p{i}' for i in range(10)]; res = {}
def load(p):
    f = pd.read_csv(p).sort_values('id').reset_index(drop=True); return f, f[PC].to_numpy(float)
ref, _ = load(W4/'hp2.csv'); y = ref.label.to_numpy(); fold = ref.fold.to_numpy(); grp = ref.group.to_numpy()
def wf1(p, ix=slice(None), w=None): return f1_score(y[ix], p[ix].argmax(1), average='weighted', sample_weight=None if w is None else w[ix])
M = {}
for n in ('hp2', 'dell', 'physical', 'frozen_hp', 'hp1', 'hp3', 'hp4', 'hp5'):
    f, p = load(W4/f'{n}.csv'); assert (f.id == ref.id).all() and (f.label == ref.label).all(); M[n] = p
f, p = load(W3/'seed_mean_oof.csv'); assert (f.id == ref.id).all(); res['a_dell_seed_mean_wf1'] = wf1(p)
res['a_dell_member_equals_seed_mean'] = bool(np.allclose(p, M['dell']))
res['a_hp2_wf1'] = wf1(M['hp2']); res['a_hp70_dell30_wf1'] = wf1(.7 * M['hp2'] + .3 * M['dell'])
res['b_pooled_vs_foldmean'] = {n: dict(pooled=wf1(M[n]), fold_mean=float(np.mean([wf1(M[n], fold == k) for k in (1, 2, 3, 4)])), fold_sd=float(np.std([wf1(M[n], fold == k) for k in (1, 2, 3, 4)], ddof=1))) for n in ('hp2', 'dell')}
# c. nested selection over the actual Wave4 grid
cand = pd.read_csv(W4/'ensemble_candidates.csv'); arms = {r.name: json.loads(r.weights) for r in cand.itertuples()}
arms = {k: v for k, v in arms.items() if all(m in M for m in v)}
P = {k: sum(w * M[m] for m, w in v.items()) for k, v in arms.items()}
res['c_n_arms'] = len(arms)
full = {k: wf1(p) for k, p in P.items()}; best = max(full, key=full.get)
res['c_retrospective_best'] = dict(arm=best, wf1=full[best])
pred = np.empty(len(y), int); picks = {}
for k in (1, 2, 3, 4):
    tr = fold != k; sc = {a: wf1(p, tr) for a, p in P.items()}; a = max(sc, key=sc.get); picks[k] = a; pred[fold == k] = P[a][fold == k].argmax(1)
res['c_nested_picks'] = picks; res['c_nested_wf1'] = f1_score(y, pred, average='weighted')
res['c_selection_optimism'] = full[best] - res['c_nested_wf1']
res['c_hp2_only_wf1'] = full.get('hp2')
# d. bootstrap
rng = np.random.default_rng(42); groups = [np.flatnonzero(grp == g) for g in np.unique(grp)]
a_pred, b_pred = M['hp2'].argmax(1), (.7 * M['hp2'] + .3 * M['dell']).argmax(1); bs = []
for _ in range(2000):
    ix = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
    bs.append(f1_score(y[ix], b_pred[ix], average='weighted') - f1_score(y[ix], a_pred[ix], average='weighted'))
res['d_hp70dell30_minus_hp_delta'] = f1_score(y, b_pred, average='weighted') - f1_score(y, a_pred, average='weighted')
res['d_bootstrap_95ci'] = [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
res['d_per_fold_delta'] = {k: wf1(.7 * M['hp2'] + .3 * M['dell'], fold == k) - wf1(M['hp2'], fold == k) for k in (1, 2, 3, 4)}
# e. label shift sensitivity
man = pd.read_csv(R/'outputs/manifests/data_manifest_v1.csv')
src = np.bincount(y, minlength=10) / len(y)
priors = dict(oof_clean=src, all_4328=np.bincount(man.label, minlength=10) / len(man),
              non_grey=np.bincount(man[~man.grey & ~man.blank].label, minlength=10) / (~man.grey & ~man.blank).sum(), uniform=np.full(10, .1))
out = {}
for pn, pr in priors.items():
    w = (pr / src)[y]
    out[pn] = {n: round(f1_score(y, q.argmax(1), average='weighted', sample_weight=w), 4) for n, q in [('hp2', M['hp2']), ('dell', M['dell']), ('hp70_dell30', .7 * M['hp2'] + .3 * M['dell']), ('physical', M['physical'])]}
res['e_label_shift_wf1'] = out
res['e_per_class_recall_hp2'] = {int(c): round(float((M['hp2'].argmax(1)[y == c] == c).mean()), 3) for c in range(10)}
# f. calibration recompute
q = M['hp2']; conf = q.max(1); cor = q.argmax(1) == y; e = np.linspace(0, 1, 16); ece = 0.
for j in range(15):
    ix = (conf >= e[j]) & ((conf < e[j + 1]) if j < 14 else (conf <= 1))
    if ix.any(): ece += ix.mean() * abs(conf[ix].mean() - cor[ix].mean())
res['f_hp2_ece15'] = ece; res['f_hp2_nll'] = log_loss(y, q, labels=np.arange(10))
print(json.dumps(res, indent=1, default=float))
