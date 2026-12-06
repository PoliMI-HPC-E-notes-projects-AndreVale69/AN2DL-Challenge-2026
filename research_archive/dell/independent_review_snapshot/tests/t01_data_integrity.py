"""T01 - data/split/manifest invariants (read-only, CPU, no images read).

Checks independently of the project's own contract code:
  * manifest, split and official train.csv agree on labels; hashes match
  * duplicate groups never span folds
  * conservative clean counts (2985 / 603 / 2382) and group counts
  * final_train.csv used by the running Dell job == conservative clean set
  * the training-prefix id list written by the running job == final_train.csv
  * accepted grey corrections never cross folds / groups and are dev-only
  * class composition of clean vs full set (selection effect)
Usage: python t01_data_integrity.py <worktree-root>
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(sys.argv[1])
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
res = {}
man, spl = R/'outputs/manifests/data_manifest_v1.csv', R/'outputs/splits/split_v1.csv'
res['manifest_sha_ok'] = sha(man) == '99caedaf0b40c0588842b82c819d60d6e68b7edadf8b255e5c3b00b7721655b9'
res['split_sha_ok'] = sha(spl) == 'bad273c3a8f3e6e651359f2450c9636250bc3a6f0c0ec7e555d650e46e63c9db'
m = pd.read_csv(man); s = pd.read_csv(spl).set_index('id').loc[m.id].reset_index(); t = pd.read_csv(R/'data/train.csv').set_index('id').loc[m.id].reset_index()
res['n_rows'] = len(m)
res['labels_manifest_eq_split'] = bool((m.label.values == s.label.values).all())
res['labels_manifest_eq_official'] = bool((m.label.values == t.label.values).all())
for k in ('fold', 'group', 'grey'): res[f'{k}_manifest_eq_split'] = bool((m[k].values == s[k].values).all())
res['max_folds_per_group'] = int(m.groupby('group').fold.nunique().max())
res['group_size_split_consistent'] = bool((m.groupby('group').id.transform('size').values == s.group_size.values).all())
clean = ~m.grey & ~m.blank & (m.overlay_decision == 'clean')
c = m[clean]
res['clean_total'] = int(clean.sum()); res['clean_fold0'] = int((c.fold == 0).sum()); res['clean_dev'] = int((c.fold != 0).sum())
res['clean_dev_groups'] = int(c[c.fold != 0].group.nunique())
res['clean_groups_with_multiple_clean'] = int((c.groupby('group').size() > 1).sum())
# label consistency inside clean multi-member groups (should be identical if true duplicates)
mg = c.groupby('group').label.nunique()
res['clean_groups_with_conflicting_labels'] = int((mg > 1).sum())
res['overlay_decisions'] = m.overlay_decision.value_counts().to_dict()
res['grey_total'] = int(m.grey.sum()); res['blank_ids'] = m[m.blank].id.tolist()
gsize = m.groupby('group').id.transform('size')
res['grey_singletons'] = int((m.grey & (gsize == 1)).sum())
res['grey_singletons_by_fold'] = m[m.grey & (gsize == 1)].fold.value_counts().sort_index().to_dict()
# final training manifest of the running job
o = R/'outputs/runs/dell/independent_submission_v1'
f = pd.read_csv(o/'final_train.csv')
cc = c[['id', 'label', 'fold', 'group']].sort_values('id').reset_index(drop=True)
res['final_train_sha'] = sha(o/'final_train.csv')
res['final_train_equals_clean'] = bool(f.sort_values('id').reset_index(drop=True).equals(cc))
pid = o/'training_prefix/ids.csv'
if pid.exists():
    res['prefix_ids_equal_final_train'] = bool(pd.read_csv(pid).equals(f.sort_values('id').reset_index(drop=True)))
for sd in (42, 43, 44):
    p = o/f'seed_{sd}/train_ids.csv'
    if p.exists(): res[f'seed{sd}_train_ids_equal_final_train'] = bool(pd.read_csv(p).equals(f.sort_values('id').reset_index(drop=True)))
# grey corrections
gp = R/'outputs/runs/dell/wave2/grey_pair_audit_v2/grey_corrections_v2.csv'
if gp.exists():
    g = pd.read_csv(gp); ga = g[g.accepted]
    mi = m.set_index('id')
    res['corrections_accepted'] = len(ga)
    res['corrections_fold0'] = int((ga.fold == 0).sum())
    res['corrections_grey_fold_eq_clean_fold'] = bool((mi.loc[ga.grey_id, 'fold'].values == mi.loc[ga.clean_id, 'fold'].values).all())
    res['corrections_grey_group_eq_clean_group'] = bool((mi.loc[ga.grey_id, 'group'].values == mi.loc[ga.clean_id, 'group'].values).all())
    res['corrections_grey_is_grey'] = bool(mi.loc[ga.grey_id, 'grey'].all())
    res['corrections_clean_is_clean'] = bool(clean.set_axis(m.id).loc[ga.clean_id].all())
    sw = pd.crosstab(mi.loc[ga.grey_id, 'label'].values, ga.proposed_label.values)
    res['corrections_label_map'] = {f'{a}->{b}': int(sw.loc[a, b]) for a in sw.index for b in sw.columns if sw.loc[a, b]}
# class composition
full = m.label.value_counts(normalize=True).sort_index(); cl = c.label.value_counts(normalize=True).sort_index()
distinct = m[~m.grey & ~m.blank].label.value_counts(normalize=True).sort_index()
res['class_prior'] = pd.DataFrame(dict(all_4328=full, non_grey_non_blank=distinct, clean_2985=cl)).round(4).to_dict()
print(json.dumps(res, indent=1, default=str))
