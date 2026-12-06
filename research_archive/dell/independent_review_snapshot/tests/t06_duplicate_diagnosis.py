"""T06 - reproduce the original notebook-01 duplicate detector and diagnose the 76 missed pairs.

Re-implements cells 29/31 of src/01_dataset_reading.ipynb verbatim (64x64 blurred thumbnails,
top-10 D4 Pearson retrieval, DoG(1.5,6) full-resolution D4 verification, link > 0.6) on the
read-only train cache outputs/cache/train_u8.npy (train images only), then for every missed pair
reports: coarse similarity, rank of the partner in each direction, whether it was retrieved, and the
band-pass verification score. Also scores alternative verification bands to show which stage failed.
Usage: python t06_duplicate_diagnosis.py <repo-root> <artifacts-dir>
"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
import scipy.ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
R, A = Path(sys.argv[1]), Path(sys.argv[2])
t0 = time.perf_counter()
X = np.load(R/'outputs/cache/train_u8.npy', mmap_mode='r'); assert X.shape == (4328, 256, 256, 3)
man = pd.read_csv(R/'outputs/manifests/data_manifest_v1.csv'); tr = pd.read_csv(R/'data/train.csv')
assert (man.id.values == tr.id.values).all()  # cache row order == train.csv == manifest
def z(v): v = v - v.mean(1, keepdims=True); return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
def dih(a, t): a = np.rot90(a, t % 4, axes=(-2, -1)); return a[..., ::-1] if t >= 4 else a
gray = np.empty((4328, 256, 256), np.float32)
for i in range(0, 4328, 256): gray[i:i+256] = X[i:i+256].astype(np.float32).mean(3)
thumb = nd.gaussian_filter(gray.reshape(-1, 64, 4, 64, 4).mean((2, 4)), (0, 1, 1))
base = z(thumb.reshape(len(thumb), -1)); coarse = np.full((4328, 4328), -1, np.float32)
for t in range(8): coarse = np.maximum(coarse, base @ z(dih(thumb, t).reshape(len(thumb), -1)).T)
np.fill_diagonal(coarse, -1)
cand = np.argsort(-coarse, axis=1)[:, :10]
band = np.empty_like(gray)  # chunked to bound RAM; identical to the notebook's whole-stack filter
for i in range(0, 4328, 256):
    b = nd.gaussian_filter(gray[i:i+256], (0, 1.5, 1.5)) - nd.gaussian_filter(gray[i:i+256], (0, 6, 6))
    band[i:i+256] = z(b.reshape(len(b), -1)).reshape(b.shape)
def bscore(i, j, b=band): return max(float((b[i] * dih(b[j], t)).sum()) for t in range(8))
ps = np.array([[bscore(i, j) for j in cand[i]] for i in range(4328)], np.float32)
ii, kk = np.where(ps > .6)
_, grp = connected_components(coo_matrix((np.ones(len(ii)), (ii, cand[ii, kk])), shape=(4328, 4328)), directed=False)
# group identity up to relabelling
same = pd.crosstab(grp, man.group.values); repro = bool(((same > 0).sum(1) == 1).all() and ((same > 0).sum(0) == 1).all())
res = dict(reproduced_original_grouping_exactly=repro, seconds_original_pipeline=time.perf_counter() - t0)
idx = {k: i for i, k in enumerate(man.id)}
miss = pd.read_csv(A/'t02_missed_pairs_annotated.csv')
rank = np.argsort(np.argsort(-coarse, axis=1), axis=1)  # rank of column j in row i (0 = best)
# alternative verification bands (computed only for needed images)
need = sorted({idx[x] for x in miss.grey_id} | {idx[x] for x in miss.clean_id})
alt = {}
for name, (s1, s2) in dict(dog_3_8=(3, 8), dog_2_6=(2, 6)).items():
    b = np.zeros_like(band)
    b[need] = z((nd.gaussian_filter(gray[need], (0, s1, s1)) - nd.gaussian_filter(gray[need], (0, s2, s2))).reshape(len(need), -1)).reshape(len(need), 256, 256)
    alt[name] = b
rows = []
for r in miss.itertuples():
    g, c = idx[r.grey_id], idx[r.clean_id]
    rows.append(dict(grey_id=r.grey_id, clean_id=r.clean_id, sim_t02=r.sim, coarse=float(coarse[g, c]), rank_g_to_c=int(rank[g, c]), rank_c_to_g=int(rank[c, g]),
                     retrieved=bool(rank[g, c] < 10 or rank[c, g] < 10), band_1p5_6=bscore(g, c), band_3_8=bscore(g, c, alt['dog_3_8']), band_2_6=bscore(g, c, alt['dog_2_6']),
                     grey_sky=float(np.median(gray[g][:16])), clean_sky=float(np.median(gray[c][:16])),
                     clean_peak=float(np.percentile(gray[c], 99.5)), grey_sat_frac=float((X[g] >= 254).any(2).mean())))
d = pd.DataFrame(rows); d.to_csv(A/'t06_missed_pair_diagnosis.csv', index=False)
# reference: same statistics for detected clean-grey pairs (accepted corrections)
g = pd.read_csv(R/'outputs/runs/dell/wave2/grey_pair_audit_v2/grey_corrections_v2.csv'); g = g[g.accepted]
ref = [bscore(idx[a], idx[b]) for a, b in zip(g.grey_id, g.clean_id)]
refrank = [int(min(rank[idx[a], idx[b]], rank[idx[b], idx[a]])) for a, b in zip(g.grey_id, g.clean_id)]
res.update(n_missed=len(d), missed_retrieved=int(d.retrieved.sum()), missed_not_retrieved=int((~d.retrieved).sum()),
           missed_band_gt_0p6=int((d.band_1p5_6 > .6).sum()), missed_band_quantiles=d.band_1p5_6.quantile([0, .25, .5, .75, 1]).round(3).to_dict(),
           missed_min_rank_quantiles=d[['rank_g_to_c', 'rank_c_to_g']].min(1).quantile([0, .25, .5, .75, 1]).to_dict(),
           missed_coarse_quantiles=d.coarse.quantile([0, .5, 1]).round(4).to_dict(),
           detected_band_quantiles=pd.Series(ref).quantile([0, .01, .05, .5]).round(3).to_dict(), detected_min_rank_max=int(max(refrank)),
           missed_band_3_8_quantiles=d.band_3_8.quantile([0, .25, .5, 1]).round(3).to_dict(),
           missed_band_2_6_quantiles=d.band_2_6.quantile([0, .25, .5, 1]).round(3).to_dict(),
           failure_mode=pd.Series(np.where(~d.retrieved, 'not_retrieved_top10', np.where(d.band_1p5_6 <= .6, 'retrieved_but_band_below_0.6', 'retrieved_and_passed(?)'))).value_counts().to_dict())
# clean-clean conflicting groups: within-group scores
c = man[~man.grey & ~man.blank & (man.overlay_decision == 'clean')]
multi = c.groupby('group').filter(lambda x: len(x) > 1)
gg = []
for gid, x in multi.groupby('group'):
    ids = [idx[i] for i in x.id]
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            gg.append(dict(group=gid, a=x.id.iloc[a], b=x.id.iloc[b], label_a=int(x.label.iloc[a]), label_b=int(x.label.iloc[b]), band=bscore(ids[a], ids[b]), coarse=float(coarse[ids[a], ids[b]])))
# all group members (incl. grey/overlay) for these groups
full = man[man.group.isin(multi.group.unique())][['id', 'label', 'fold', 'group', 'grey', 'overlay_decision']]
full.to_csv(A/'t06_multi_clean_groups_members.csv', index=False)
pd.DataFrame(gg).to_csv(A/'t06_clean_clean_within_group.csv', index=False)
res['seconds_total'] = time.perf_counter() - t0
json.dump(res, open(A/'t06_summary.json', 'w'), indent=1, default=str); print(json.dumps(res, indent=1, default=str))
print(pd.DataFrame(gg).to_string(index=False))
