"""T07 - exhaustive, noise/gain-robust duplicate detection and proposed pair manifest (train only).

Stage 1 (retrieval, exhaustive - no top-k): sky-subtracted, noise-scaled asinh grey thumbnails at
32x32, Pearson correlation maximised over D4, computed for ALL 9.4M pairs (dense matmul, ~20 s).
Stage 2 (verification): the ORIGINAL notebook-01 band-pass score (DoG 1.5-6, full res, max over D4)
for every pair with stage-1 similarity >= S1 (default 0.90).
Stage 3 (independent check): pixel-level residual after least-squares affine photometric fit
y = a*x + b on the best D4 transform (robust to the grey gain/offset), reported as RMSE and R^2.
Outputs proposed_duplicate_pairs_v2.csv with every candidate pair and its evidence, plus a summary.
Usage: python t07_robust_duplicates.py <repo-root> <artifacts-dir> [S1]
"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import scipy.ndimage as nd
torch.set_num_threads(2)
R, A = Path(sys.argv[1]), Path(sys.argv[2]); S1 = float(sys.argv[3]) if len(sys.argv) > 3 else .90
t0 = time.perf_counter()
X = np.load(R/'outputs/cache/train_u8.npy', mmap_mode='r'); man = pd.read_csv(R/'outputs/manifests/data_manifest_v1.csv')
N = len(man)
def z(v): v = v - v.mean(1, keepdims=True); return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
def dih(a, t): a = np.rot90(a, t % 4, axes=(-2, -1)); return a[..., ::-1] if t >= 4 else a
gray = np.empty((N, 256, 256), np.float32)
for i in range(0, N, 256): gray[i:i+256] = X[i:i+256].astype(np.float32).mean(3)
# stage 1
ring = np.concatenate([gray[:, :8].reshape(N, -1), gray[:, -8:].reshape(N, -1), gray[:, :, :8].reshape(N, -1), gray[:, :, -8:].reshape(N, -1)], 1)
sky = np.median(ring, 1); sd = ring.std(1) + 1e-3
th = np.arcsinh((gray - sky[:, None, None]) / sd[:, None, None]).reshape(N, 32, 8, 32, 8).mean((2, 4))
x = torch.from_numpy(th.astype(np.float32))
def nrm(v): v = v.reshape(len(v), -1); v = v - v.mean(1, keepdim=True); return v / v.norm(dim=1, keepdim=True).clamp_min(1e-6)
base = nrm(x); S = None
for f in (0, 1):
    for k in range(4):
        s = base @ nrm(torch.rot90(torch.flip(x, (-1,)) if f else x, k, (-2, -1))).T
        S = s if S is None else torch.maximum(S, s)
S = S.numpy(); S = np.maximum(S, S.T); np.fill_diagonal(S, -1)
iu = np.triu_indices(N, 1); keep = S[iu] >= S1; I, J = iu[0][keep], iu[1][keep]
t1 = time.perf_counter() - t0
# stage 2: original band-pass score on the candidate pairs
band = np.empty_like(gray)
for i in range(0, N, 256):
    b = nd.gaussian_filter(gray[i:i+256], (0, 1.5, 1.5)) - nd.gaussian_filter(gray[i:i+256], (0, 6, 6)); band[i:i+256] = z(b.reshape(len(b), -1)).reshape(b.shape)
bs = np.empty(len(I), np.float32); bt = np.empty(len(I), np.int8)
for n, (i, j) in enumerate(zip(I, J)):
    v = [float((band[i] * dih(band[j], t)).sum()) for t in range(8)]; bt[n] = int(np.argmax(v)); bs[n] = max(v)
t2 = time.perf_counter() - t0
# stage 3: affine photometric residual at the best transform (only for pairs passing either score)
def affine(i, j, t):
    a = gray[i].ravel(); b = dih(gray[j], t).ravel().copy()
    # fit the brighter-sky image as a*other+b so the gain is >= 1 for grey copies
    if np.median(a) < np.median(b): a, b = b, a
    M = np.stack([b, np.ones_like(b)], 1); coef, *_ = np.linalg.lstsq(M, a, rcond=None); r = a - M @ coef
    ok = (a < 250) & (a > 0)  # exclude clipped pixels
    return float(coef[0]), float(coef[1]), float(np.sqrt(np.mean(r[ok] ** 2))), float(1 - r[ok].var() / a[ok].var())
grp = man.group.to_numpy(); fold = man.fold.to_numpy(); lab = man.label.to_numpy(); grey = man.grey.to_numpy(); ovl = man.overlay_decision.to_numpy(); blank = man.blank.to_numpy()
d = pd.DataFrame(dict(a=man.id.values[I], b=man.id.values[J], s1_asinh32_d4=S[I, J], s2_dog_band=bs, best_d4=bt,
                      same_group_v1=grp[I] == grp[J], fold_a=fold[I], fold_b=fold[J], label_a=lab[I], label_b=lab[J], grey_a=grey[I], grey_b=grey[J],
                      overlay_a=ovl[I], overlay_b=ovl[J], blank_a=blank[I], blank_b=blank[J]))
d['pair_type'] = np.select([d.grey_a & d.grey_b, d.grey_a ^ d.grey_b], ['grey-grey', 'clean-grey'], 'nongrey-nongrey')
d['swap_pattern'] = [{int(p), int(q)} in ({2, 3}, {5, 6}) for p, q in zip(d.label_a, d.label_b)]
sel = (d.s2_dog_band > .6) | (d.s1_asinh32_d4 >= .97)
aff = [affine(man.index[man.id == r.a][0], man.index[man.id == r.b][0], int(r.best_d4)) if s else (np.nan,) * 4 for r, s in zip(d.itertuples(), sel)]
d[['gain', 'offset', 'affine_rmse', 'affine_r2']] = np.array(aff)
d['decision'] = np.select([(d.s2_dog_band > .6) & (d.s1_asinh32_d4 >= .95), (d.s2_dog_band > .6) | (d.s1_asinh32_d4 >= .97)], ['duplicate', 'review'], 'not_duplicate')
d['new_vs_v1'] = (d.decision == 'duplicate') & ~d.same_group_v1
d.sort_values(['decision', 's2_dog_band'], ascending=[True, False]).to_csv(A/'proposed_duplicate_pairs_v2_candidates.csv', index=False)
dup = d[d.decision == 'duplicate']
# original v1 link recall: every v1 group pair among non-blank images that our pipeline confirms
v1pairs = man.groupby('group').filter(lambda x: len(x) > 1)
v1n = sum(len(x) * (len(x) - 1) // 2 for _, x in v1pairs.groupby('group'))
# proposed groups v2 = connected components of (v1 groups) U (new duplicate links)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
idx = {k: i for i, k in enumerate(man.id)}
ea = [idx[a] for a in dup.a] + list(range(N)); first = man.reset_index().groupby('group')['index'].first(); eb = [idx[b] for b in dup.b] + list(first.loc[grp].values)
_, g2 = connected_components(coo_matrix((np.ones(len(ea)), (ea, eb)), shape=(N, N)), directed=False)
v2 = man[['id', 'label', 'fold', 'group', 'grey', 'blank', 'overlay_decision']].copy(); v2['group_v2'] = g2
v2['folds_in_group_v2'] = v2.groupby('group_v2').fold.transform('nunique')
v2.to_csv(A/'proposed_groups_v2.csv', index=False)
clean = ~man.grey & ~man.blank & (man.overlay_decision == 'clean')
gs = v2.groupby('group_v2').id.transform('size')
has_nongrey = v2.assign(ng=~v2.grey).groupby('group_v2').ng.transform('any')
res = dict(S1=S1, n_candidates=int(len(d)), stage1_seconds=t1, stage2_seconds=t2 - t1, total_seconds=time.perf_counter() - t0,
           decisions=d.decision.value_counts().to_dict(),
           duplicate_by_type=dup.pair_type.value_counts().to_dict(),
           duplicate_in_same_v1_group=int(dup.same_group_v1.sum()), duplicate_new=int(dup.new_vs_v1.sum()),
           new_by_type=dup[dup.new_vs_v1].pair_type.value_counts().to_dict(),
           new_cross_fold=int((dup.new_vs_v1 & (dup.fold_a != dup.fold_b)).sum()),
           new_swap_pattern=int((dup.new_vs_v1 & dup.swap_pattern).sum()),
           new_clean_clean=int((dup.new_vs_v1 & (dup.pair_type == 'nongrey-nongrey') & dup.overlay_a.eq('clean') & dup.overlay_b.eq('clean')).sum()),
           v1_pairs_total=int(v1n), v1_pairs_confirmed_duplicate=int(dup.same_group_v1.sum()),
           review_pairs=d[d.decision == 'review'][['a', 'b', 's1_asinh32_d4', 's2_dog_band', 'pair_type', 'same_group_v1', 'label_a', 'label_b', 'affine_r2']].round(4).to_dict('records')[:40],
           v2_groups_spanning_folds=int(v2.groupby('group_v2').fold.nunique().gt(1).sum()),
           v2_images_in_fold_spanning_groups=int((v2.folds_in_group_v2 > 1).sum()),
           v2_clean_images_in_fold_spanning_groups=int(((v2.folds_in_group_v2 > 1) & clean.values).sum()),
           greys_without_nongrey_partner_v2=int((man.grey.values & ~has_nongrey.values).sum()),
           greys_without_nongrey_partner_v1=int((man.grey & ~man.assign(ng=~man.grey).groupby('group').ng.transform('any')).sum()),
           dup_affine_gain_clean_grey=dup[dup.pair_type == 'clean-grey'].gain.describe().round(3).to_dict(),
           dup_affine_r2_quantiles=dup.affine_r2.quantile([0, .01, .5]).round(4).to_dict())
json.dump(res, open(A/'t07_summary.json', 'w'), indent=1, default=str); print(json.dumps(res, indent=1, default=str))
