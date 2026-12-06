"""T10 - dataset v2 PROPOSAL tables (nothing adopted; v1 split/manifest untouched; train images only).

Inputs : read-only train cache, manifest v1, T07 candidate table (exhaustive scan).
Steps  :
 1. Regenerate the exact v1 DIRECT edge list (notebook-01 cells 29/31; T06 proved exact reproduction).
 2. Classify every v1 edge: confirmed duplicate (T07 rule), overlay-template false positive,
    weak clean-clean false positive (the visually verified edge-on chains), or unconfirmed-kept.
 3. Build two graphs:
      dup_cluster_v2  = components of CONFIRMED duplicate pairs only (for label reasoning);
      split_group_v2  = components of (v1 edges - proven false positives) U new confirmed edges
                        (for fold assignment; conservative: unverifiable v1 links are kept).
 4. Per-grey pair table: clean source(s), partner cleanliness (conservative-clean vs only non-grey),
    label relation, agreement with the 721 accepted corrections.
 5. Two fold proposals:
      DEV-ONLY (usable now without fold-0 information): v1 folds unchanged; flags grey copies whose
        source lies in another fold, to be EXCLUDED from any dev experiment that uses greys.
      DATASET-WIDE (future, needs fold membership of fold-0 images, never their labels/outcomes):
        every image of a split_group_v2 keeps the v1 fold of its conservative-clean member(s);
        greys follow their source. Clean images never change fold.
Usage: python t10_dataset_v2_proposal.py <repo-root> <review-dir>
"""
import sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd
import scipy.ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
R, O = Path(sys.argv[1]), Path(sys.argv[2]); A = O/'artifacts'; V2 = O/'dataset_v2_proposal'; V2.mkdir(exist_ok=True)
man = pd.read_csv(R/'outputs/manifests/data_manifest_v1.csv'); N = len(man); idx = {k: i for i, k in enumerate(man.id)}
X = np.load(R/'outputs/cache/train_u8.npy', mmap_mode='r')
def z(v): v = v - v.mean(1, keepdims=True); return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
def dih(a, t): a = np.rot90(a, t % 4, axes=(-2, -1)); return a[..., ::-1] if t >= 4 else a
gray = np.empty((N, 256, 256), np.float32)
for i in range(0, N, 256): gray[i:i+256] = X[i:i+256].astype(np.float32).mean(3)
thumb = nd.gaussian_filter(gray.reshape(-1, 64, 4, 64, 4).mean((2, 4)), (0, 1, 1))
base = z(thumb.reshape(N, -1)); coarse = np.full((N, N), -1, np.float32)
for t in range(8): coarse = np.maximum(coarse, base @ z(dih(thumb, t).reshape(N, -1)).T)
np.fill_diagonal(coarse, -1); cand = np.argsort(-coarse, axis=1)[:, :10]
band = np.empty_like(gray)
for i in range(0, N, 256):
    b = nd.gaussian_filter(gray[i:i+256], (0, 1.5, 1.5)) - nd.gaussian_filter(gray[i:i+256], (0, 6, 6)); band[i:i+256] = z(b.reshape(len(b), -1)).reshape(b.shape)
def bs(i, j): return max(float((band[i] * dih(band[j], t)).sum()) for t in range(8))
E = {}
for i in range(N):
    for j in cand[i]:
        s = bs(i, int(j))
        if s > .6: E[(min(i, j), max(i, j))] = max(s, E.get((min(i, j), max(i, j)), 0))
_, g1 = connected_components(coo_matrix((np.ones(len(E)), tuple(np.array(list(E)).T)), shape=(N, N)), directed=False)
same = pd.crosstab(g1, man.group.values); assert ((same > 0).sum(1) == 1).all() and ((same > 0).sum(0) == 1).all(), 'v1 not reproduced'
cand7 = pd.read_csv(A/'proposed_duplicate_pairs_v2_candidates.csv'); conf = pd.read_csv(O/'proposed_duplicate_pairs_v2.csv')
key = lambda a, b: (min(idx[a], idx[b]), max(idx[a], idx[b]))
s1 = {key(a, b): s for a, b, s in zip(cand7.a, cand7.b, cand7.s1_asinh32_d4)}
confirmed = {key(a, b) for a, b, st in zip(conf.a, conf.b, conf.status) if st == 'confirmed_duplicate'}
grey = man.grey.to_numpy(); ovl = (man.overlay_decision != 'clean').to_numpy(); blank = man.blank.to_numpy()
cleanc = ~grey & ~blank & ~ovl
edges = []
for (i, j), b in E.items():
    if (i, j) in confirmed: c = 'confirmed_duplicate'
    elif not grey[i] and not grey[j] and (ovl[i] or ovl[j]): c = 'overlay_template_false_positive'
    elif cleanc[i] and cleanc[j] and s1.get((i, j), 0) < .95: c = 'weak_clean_clean_false_positive'
    else: c = 'unconfirmed_kept'
    edges.append(dict(a=man.id[i], b=man.id[j], v1_band=round(b, 4), s1=round(s1.get((i, j), np.nan), 4), cls=c, grey_a=grey[i], grey_b=grey[j], overlay_a=ovl[i], overlay_b=ovl[j], label_a=man.label[i], label_b=man.label[j], fold_a=man.fold[i], fold_b=man.fold[j]))
ed = pd.DataFrame(edges); ed.to_csv(V2/'v1_direct_edges_classified.csv', index=False)
new = conf[(conf.status == 'confirmed_duplicate') & conf.new_vs_v1]
def comps(pairs):
    a = [idx[p] for p, _ in pairs]; b = [idx[q] for _, q in pairs]
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(N, N)), directed=False)[1]
dup = comps([(a, b) for a, b, st in zip(conf.a, conf.b, conf.status) if st == 'confirmed_duplicate'])
keep = ed[ed.cls.isin(['confirmed_duplicate', 'unconfirmed_kept'])]
split = comps(list(zip(keep.a, keep.b)) + list(zip(new.a, new.b)))
g = man[['id', 'label', 'fold', 'group', 'grey', 'blank', 'overlay_decision']].copy()
g['conservative_clean'] = cleanc; g['dup_cluster_v2'] = dup; g['split_group_v2'] = split
# grey -> partners
cp = conf[conf.status == 'confirmed_duplicate']
rows = []
for gi in man.id[grey]:
    p = cp[(cp.a == gi) | (cp.b == gi)]
    partners = [b if a == gi else a for a, b in zip(p.a, p.b)]
    ng = [q for q in partners if not grey[idx[q]]]; cc = [q for q in ng if cleanc[idx[q]]]
    src = cc[0] if len(cc) == 1 else (None if not cc else ';'.join(cc))
    gl = int(man.label[idx[gi]])
    sl = sorted({int(man.label[idx[q]]) for q in ng})
    rel = 'no_nongrey_partner' if not ng else ('swap' if all({gl, s} in ({2, 3}, {5, 6}) for s in sl) else ('equal' if sl == [gl] else 'other'))
    rows.append(dict(grey_id=gi, grey_label=gl, grey_fold=int(man.fold[idx[gi]]), n_nongrey_partners=len(ng), n_clean_partners=len(cc),
                     nongrey_partners=';'.join(ng), clean_partners=';'.join(cc), partner_labels=';'.join(map(str, sl)), relation=rel,
                     source_folds=';'.join(sorted({str(man.fold[idx[q]]) for q in ng})), cross_fold=any(man.fold[idx[q]] != man.fold[idx[gi]] for q in ng),
                     source_in_fold0=any(man.fold[idx[q]] == 0 for q in ng), partner_overlay_only=bool(ng) and not cc))
gp = pd.DataFrame(rows)
acc = pd.read_csv(R/'outputs/runs/dell/wave2/grey_pair_audit_v2/grey_corrections_v2.csv'); acc = acc[acc.accepted].set_index('grey_id')
gp['in_721_accepted'] = gp.grey_id.isin(acc.index)
gp['agrees_with_721'] = [(r.grey_id not in acc.index) or (acc.loc[r.grey_id, 'clean_id'] in r.clean_partners.split(';')) for r in gp.itertuples()]
gp.to_csv(V2/'grey_pairs_v2.csv', index=False)
# fold proposals
g['dev_only_exclude_grey'] = False
for r in gp.itertuples():
    if r.cross_fold or r.n_nongrey_partners == 0: g.loc[idx[r.grey_id], 'dev_only_exclude_grey'] = True
fold_v2 = g.fold.copy(); reason = pd.Series('v1', index=g.index)
for sg, x in g.groupby('split_group_v2'):
    cf = x[x.conservative_clean].fold.unique()
    if len(cf) == 1:
        mv = x.index[x.fold != cf[0]]; fold_v2[mv] = cf[0]; reason[mv] = 'follow_clean_source'
    elif len(cf) > 1: reason[x.index] = 'CONFLICT_clean_in_multiple_folds'
g['fold_v2_dataset_wide'] = fold_v2; g['fold_v2_reason'] = reason
g.to_csv(V2/'proposed_groups_and_folds_v2.csv', index=False)
# group label statistics, reconciling '731 conflicting groups'
def kind(x):
    if (x.overlay_decision != 'clean').all() and not x.grey.any(): return 'overlay_only'
    if x.grey.any(): return 'contains_grey'
    return 'nongrey_no_overlay' if (x.overlay_decision == 'clean').all() else 'mixed_overlay'
v1k = man.groupby('group').filter(lambda x: len(x) > 1).groupby('group').apply(lambda x: pd.Series(dict(kind=kind(x), conflict=x.label.nunique() > 1)), include_groups=False)
multi_clean = g[g.conservative_clean].groupby('group').filter(lambda x: len(x) > 1)
mc = []
for gid, x in multi_clean.groupby('group'):
    ids = list(x.id); genuine = all(key(a, b) in confirmed for a in ids for b in ids if a < b)
    mc.append(dict(group_v1=int(gid), members=';'.join(ids), labels='/'.join(map(str, x.label)), label_conflict=x.label.nunique() > 1, genuine_duplicate=genuine,
                   split_groups_v2=x.split_group_v2.nunique(), dup_clusters_v2=x.dup_cluster_v2.nunique()))
mc = pd.DataFrame(mc); mc.to_csv(V2/'multi_clean_groups_reconciliation.csv', index=False)
fold_span_v1 = g.groupby('dup_cluster_v2').fold.nunique()
res = dict(
    v1_direct_edges=len(ed), v1_edge_classes=ed.cls.value_counts().to_dict(),
    v1_multi_member_groups=int(len(v1k)), v1_conflicting_groups=int(v1k.conflict.sum()),
    v1_conflicting_by_kind=v1k[v1k.conflict].kind.value_counts().to_dict(), v1_groups_by_kind=v1k.kind.value_counts().to_dict(),
    multi_clean_groups=mc[['group_v1', 'labels', 'label_conflict', 'genuine_duplicate']].to_dict('records'),
    multi_clean_summary=dict(total=len(mc), genuine_conflicting=int((mc.genuine_duplicate & mc.label_conflict).sum()), fp_conflicting=int((~mc.genuine_duplicate & mc.label_conflict).sum()),
                             fp_consistent=int((~mc.genuine_duplicate & ~mc.label_conflict).sum()), genuine_consistent=int((mc.genuine_duplicate & ~mc.label_conflict).sum())),
    greys=int(grey.sum()), greys_with_nongrey_partner=int((gp.n_nongrey_partners > 0).sum()), greys_with_conservative_clean_partner=int((gp.n_clean_partners > 0).sum()),
    greys_only_overlay_or_uncertain_partner=int(gp.partner_overlay_only.sum()), greys_with_multiple_clean_partners=int((gp.n_clean_partners > 1).sum()),
    grey_relation=gp.relation.value_counts().to_dict(), greys_cross_fold=int(gp.cross_fold.sum()), greys_source_in_fold0_but_grey_in_dev=int((gp.source_in_fold0 & (gp.grey_fold != 0)).sum()),
    greys_in_fold0_with_dev_source=int(((gp.grey_fold == 0) & gp.cross_fold).sum()),
    accepted_721_agree_with_v2_source=int(gp[gp.in_721_accepted].agrees_with_721.sum()),
    dup_clusters_v2_multi=int((pd.Series(dup).value_counts() > 1).sum()), split_groups_v2_multi=int((pd.Series(split).value_counts() > 1).sum()),
    split_groups_v2_spanning_v1_folds=int((g.groupby('split_group_v2').fold.nunique() > 1).sum()),
    dataset_wide_fold_changes=g.fold_v2_reason.value_counts().to_dict(),
    dataset_wide_changed_by_fold=pd.crosstab(g.fold[g.fold != g.fold_v2_dataset_wide], g.fold_v2_dataset_wide[g.fold != g.fold_v2_dataset_wide]).to_dict(),
    clean_images_changing_fold=int((g.conservative_clean & (g.fold != g.fold_v2_dataset_wide)).sum()),
    dev_only_excluded_greys=int(g.dev_only_exclude_grey.sum()),
    split_groups_v2_spanning_folds_after_v2=int((g.groupby('split_group_v2').fold_v2_dataset_wide.nunique() > 1).sum()))
for f in ('v1_direct_edges_classified.csv', 'grey_pairs_v2.csv', 'proposed_groups_and_folds_v2.csv', 'multi_clean_groups_reconciliation.csv'):
    res.setdefault('sha256', {})[f] = hashlib.sha256((V2/f).read_bytes()).hexdigest()
json.dump(res, open(V2/'summary.json', 'w'), indent=1, default=str); print(json.dumps(res, indent=1, default=str))
