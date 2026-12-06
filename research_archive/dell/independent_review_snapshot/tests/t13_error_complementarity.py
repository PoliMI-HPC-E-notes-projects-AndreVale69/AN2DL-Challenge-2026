"""T13 - descriptive error/complementarity analysis of complete development OOF predictions (folds 1-4, 2,382 clean images).

No fitting: no weights, no thresholds, no specialist models. The only combination shown is a PRE-SPECIFIED
equal-probability average of the three deep families (not selected on these data) to describe rescue/harm.
Members (all fixed-schedule, out-of-fold):
  HP3  HP DINOv2-B 1 block CLS, seeds 42/43/44 mean (received_wave3_final three_seed_ensemble)
  HP1  HP seed 42 (oof_v1/hp2.csv);  HP2B two-block seed 42 (HP-W3-011)
  DELL EfficientNetV2-S 3-seed D4 (seed_mean_oof);  X58 Shared C4 seed 42 (folds 1-3 wave2 bundles + fold 4 wave1)
  PHYS 36-feature logistic (oof_v1/physical.csv)
Usage: python t13_error_complementarity.py <main-root> <out-dir>
"""
import sys, json, itertools
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
M, O = Path(sys.argv[1]), Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True)
R = M/'outputs/runs'; G = R/'dell/wave4/final_gate'; PC = [f'p{i}' for i in range(10)]
NAMES = {0: 'disturbed', 1: 'merging', 2: 'round smooth', 3: 'in-between smooth', 4: 'cigar', 5: 'barred spiral', 6: 'unbarred tight', 7: 'unbarred loose', 8: 'edge-on no bulge', 9: 'edge-on bulge'}
man = pd.read_csv(M/'outputs/manifests/data_manifest_v1.csv')
ref = man[~man.grey & ~man.blank & (man.overlay_decision == 'clean') & (man.fold != 0)][['id', 'label', 'fold', 'group']].sort_values('id').reset_index(drop=True)
def load(paths):
    f = pd.concat([pd.read_csv(p) for p in paths]).sort_values('id').reset_index(drop=True)
    assert f.id.is_unique and len(f) == len(ref) and (f.id.values == ref.id.values).all(), paths
    for k in ('label', 'fold'):
        if k in f: assert (f[k].values == ref[k].values).all(), (paths, k)
    P = f[PC].to_numpy(float); assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-4); return P
X58 = [G/'x58_completed_folds12/outputs/runs/x58/wave2/fixed/shared_fold1_seed42/ordinary.csv', G/'x58_completed_folds12/outputs/runs/x58/wave2/fixed/shared_fold2_seed42/ordinary.csv',
       G/'x58_completed_fold3/outputs/runs/x58/wave2/fixed/shared_fold3_seed42/ordinary.csv', R/'x58/received_wave1_fixed_schedule_20261125/fold4/X58-010_shared_c4_128_seed42/ordinary.csv']
P = dict(HP3=load([R/'hp/received_wave3_final_20261125/train_oof/three_seed_ensemble/probabilities.csv']), HP1=load([R/'dell/wave4/oof_v1/hp2.csv']),
         HP2B=load([R/'hp/received_wave3_final_20261125/train_oof/HP-W3-011_b2_cls_seed42/probabilities.csv']), DELL=load([R/'dell/wave3/adaptive_confirmation/seed_mean_oof.csv']),
         X58=load(X58), PHYS=load([R/'dell/wave4/oof_v1/physical.csv']))
P['EQ3'] = (P['HP3'] + P['DELL'] + P['X58']) / 3  # pre-specified, not tuned
y = ref.label.to_numpy(); fold = ref.fold.to_numpy(); grp = ref.group.to_numpy(); pred = {k: v.argmax(1) for k, v in P.items()}; res = {}
# 1 overall + per-fold
res['overall'] = {k: dict(weighted_f1=round(f1_score(y, q, average='weighted'), 4), macro_f1_10=round(f1_score(y, q, labels=range(10), average='macro', zero_division=0), 4), accuracy=round(float((q == y).mean()), 4),
                          fold_weighted=[round(f1_score(y[fold == f], q[fold == f], average='weighted'), 4) for f in (1, 2, 3, 4)]) for k, q in pred.items()}
# 2 per-class F1 / recall
pc = pd.DataFrame({k: f1_score(y, q, labels=range(10), average=None, zero_division=0) for k, q in pred.items()}, index=[f'{c} {NAMES[c]}' for c in range(10)]).round(3)
rc = pd.DataFrame({k: [(q[y == c] == c).mean() for c in range(10)] for k, q in pred.items()}, index=pc.index).round(3)
pc['n'] = np.bincount(y, minlength=10); pc.to_csv(O/'per_class_f1.csv'); rc.to_csv(O/'per_class_recall.csv')
# 3 paired group bootstrap of per-class F1 differences (descriptive, 10 classes x 2 contrasts, unadjusted)
rng = np.random.default_rng(42); groups = [np.flatnonzero(grp == g) for g in np.unique(grp)]; B = 1000; diffs = {('DELL', 'HP3'): [], ('X58', 'HP3'): [], ('DELL', 'X58'): []}
for _ in range(B):
    ix = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
    f = {k: f1_score(y[ix], pred[k][ix], labels=range(10), average=None, zero_division=0) for k in ('HP3', 'DELL', 'X58')}
    for a, b in diffs: diffs[a, b].append(f[a] - f[b])
cls_cmp = []
for (a, b), v in diffs.items():
    v = np.array(v); point = pc[a].to_numpy() - pc[b].to_numpy()
    for c in range(10): cls_cmp.append(dict(contrast=f'{a}-{b}', cls=f'{c} {NAMES[c]}', delta=round(float(point[c]), 3), lo=round(float(np.quantile(v[:, c], .025)), 3), hi=round(float(np.quantile(v[:, c], .975)), 3)))
pd.DataFrame(cls_cmp).to_csv(O/'per_class_contrasts.csv', index=False)
# 4 confusion matrices (counts) for the three deep families + physical
for k in ('HP3', 'DELL', 'X58', 'PHYS', 'EQ3'): pd.DataFrame(confusion_matrix(y, pred[k], labels=range(10)), index=range(10), columns=range(10)).to_csv(O/f'confusion_{k}.csv')
# 5 pairwise complementarity
err = {k: pred[k] != y for k in pred}; pairs = []
for a, b in itertools.combinations(['HP3', 'DELL', 'X58', 'PHYS', 'HP2B'], 2):
    ea, eb = err[a], err[b]
    pairs.append(dict(a=a, b=b, disagreement=round(float((pred[a] != pred[b]).mean()), 3), error_phi=round(float(np.corrcoef(ea, eb)[0, 1]), 3), both_wrong=int((ea & eb).sum()),
                      same_wrong_label=int((ea & eb & (pred[a] == pred[b])).sum()), a_wrong_b_right=int((ea & ~eb).sum()), b_wrong_a_right=int((eb & ~ea).sum())))
pd.DataFrame(pairs).to_csv(O/'pairwise_complementarity.csv', index=False)
fam = ['HP3', 'DELL', 'X58']; nwrong = sum(err[k].astype(int) for k in fam)
res['family_error_counts'] = {f'{i}_of_3_wrong': int((nwrong == i).sum()) for i in range(4)}
res['oracle_any_family_right_accuracy'] = round(float((nwrong < 3).mean()), 4)
res['all_three_same_wrong_label'] = int(((nwrong == 3) & (pred['HP3'] == pred['DELL']) & (pred['DELL'] == pred['X58'])).sum())
# 6 rescue/harm of the pre-specified equal average relative to HP3, by class
r = (pred['HP3'] != y) & (pred['EQ3'] == y); h = (pred['HP3'] == y) & (pred['EQ3'] != y)
res['eq3_vs_hp3'] = dict(rescued=int(r.sum()), harmed=int(h.sum()), by_class={NAMES[c]: [int(r[y == c].sum()), int(h[y == c].sum())] for c in range(10)})
# 7 high-confidence mistakes
hc = {}
for k in ('HP3', 'DELL', 'X58', 'EQ3'):
    conf = P[k].max(1); w = err[k] & (conf >= .9); hc[k] = dict(n=int(w.sum()), share_of_errors=round(float(w.sum() / err[k].sum()), 3),
                                                              top_pairs=pd.Series([f'{a}->{b}' for a, b in zip(y[w], pred[k][w])]).value_counts().head(6).to_dict())
res['high_confidence_mistakes'] = hc
shared_hc = (err['HP3'] & (P['HP3'].max(1) >= .9)) & (err['DELL'] & (P['DELL'].max(1) >= .9)) & (err['X58'] & (P['X58'].max(1) >= .8)) & (pred['HP3'] == pred['DELL']) & (pred['DELL'] == pred['X58'])
cand = ref[shared_hc].assign(pred=pred['HP3'][shared_hc], conf_hp=P['HP3'].max(1)[shared_hc].round(3), conf_dell=P['DELL'].max(1)[shared_hc].round(3), conf_x58=P['X58'].max(1)[shared_hc].round(3))
cand.to_csv(O/'consensus_confident_disagreements_with_label.csv', index=False)
res['consensus_confident_disagreements'] = dict(n=int(shared_hc.sum()), label_to_pred=pd.Series([f'{a}->{b}' for a, b in zip(cand.label, cand.pred)]).value_counts().to_dict())
# 8 difficult distinctions: symmetric confusion rate within each pair, and agreement of the confusion across families
pairs_hard = [(0, 1), (2, 3), (5, 6), (6, 7), (5, 7), (8, 9), (4, 8)]; hard = []
for a, b in pairs_hard:
    m = np.isin(y, [a, b]); row = dict(pair=f'{a}/{b} {NAMES[a]} vs {NAMES[b]}', n=int(m.sum()))
    for k in ('HP3', 'DELL', 'X58', 'PHYS', 'EQ3'):
        cm = confusion_matrix(y, pred[k], labels=range(10)); row[k] = round((cm[a, b] + cm[b, a]) / m.sum(), 3)
    sw = m & np.isin(pred['HP3'], [a, b]) & np.isin(pred['DELL'], [a, b]) & np.isin(pred['X58'], [a, b])
    conf_all = sw & (pred['HP3'] != y) & (pred['DELL'] != y) & (pred['X58'] != y)
    row['all3_confuse'] = int(conf_all.sum()); row['any_confuse'] = int((m & ((pred['HP3'] != y) & np.isin(pred['HP3'], [a, b]) | (pred['DELL'] != y) & np.isin(pred['DELL'], [a, b]) | (pred['X58'] != y) & np.isin(pred['X58'], [a, b]))).sum())
    hard.append(row)
pd.DataFrame(hard).to_csv(O/'difficult_pairs.csv', index=False)
# 9 physical features: rescue potential
res['physical'] = dict(right_when_HP3_wrong=int((err['HP3'] & ~err['PHYS']).sum()), HP3_errors=int(err['HP3'].sum()), right_when_all3_wrong=int(((nwrong == 3) & ~err['PHYS']).sum()), all3_wrong=int((nwrong == 3).sum()),
                       error_phi_with_HP3=float(np.corrcoef(err['HP3'], err['PHYS'])[0, 1]).__round__(3))
# 10 class-0 analysis
m0 = y == 0
res['class0_disturbed'] = {k: pd.Series(pred[k][m0]).value_counts().sort_index().to_dict() for k in ('HP3', 'DELL', 'X58', 'PHYS')}
json.dump(res, open(O/'summary.json', 'w'), indent=1, default=str)
print(json.dumps(res, indent=1, default=str)); print(pc.to_string()); print(pd.DataFrame(pairs).to_string(index=False)); print(pd.DataFrame(hard).to_string(index=False))
print(pd.DataFrame(cls_cmp).to_string(index=False))
