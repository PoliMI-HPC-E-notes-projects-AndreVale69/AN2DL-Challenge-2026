"""T02 - independent near-duplicate scan across duplicate groups / folds (CPU, train images only).

Method (deliberately different from the project's DoG/top-10 pipeline):
  grey-scale mean of RGB -> subtract border-ring median -> asinh stretch (scale-invariant to gain)
  -> 32x32 area downsample -> zero-mean/unit-norm -> max cosine over the 8 D4 transforms.
Positive reference: accepted clean->grey pairs (known duplicates).
Output: distribution of known-duplicate similarity, top cross-group pairs, cross-fold pairs above the
known-duplicate 1st percentile, and a contact sheet for visual inspection.
Usage: python t02_cross_fold_duplicates.py <worktree-root> <out-dir>
"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
torch.set_num_threads(2)
R, O = Path(sys.argv[1]), Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True)
m = pd.read_csv(R/'outputs/manifests/data_manifest_v1.csv')
m = m[~m.blank].reset_index(drop=True)
t = time.perf_counter()
def thumb(i):
    with Image.open(R/'data/train'/f'{i}.png') as im: a = np.asarray(im.convert('RGB'), np.float32).mean(2)
    ring = np.concatenate([a[:8].ravel(), a[-8:].ravel(), a[:, :8].ravel(), a[:, -8:].ravel()])
    a = a - np.median(ring); a = np.arcsinh(a / (np.std(ring) + 1e-3))
    a = a.reshape(32, 8, 32, 8).mean((1, 3))
    return a
X = np.stack([thumb(i) for i in m.id]).astype(np.float32)
load_s = time.perf_counter() - t
x = torch.from_numpy(X)
def norm(v): v = v.reshape(len(v), -1); v = v - v.mean(1, keepdim=True); return v / v.norm(dim=1, keepdim=True).clamp_min(1e-6)
base = norm(x)
views = [norm(torch.rot90(x if f == 0 else torch.flip(x, (-1,)), k, (-2, -1))) for f in (0, 1) for k in range(4)]
S = base @ views[0].T
for v in views[1:]: S = torch.maximum(S, base @ v.T)  # max over D4 of the second argument
S = S.numpy()
S = np.maximum(S, S.T); np.fill_diagonal(S, -1)
grp, fold, grey = m.group.to_numpy(), m.fold.to_numpy(), m.grey.to_numpy()
clean = (~m.grey & (m.overlay_decision == 'clean')).to_numpy()
idx = {k: i for i, k in enumerate(m.id)}
g = pd.read_csv(R/'outputs/runs/dell/wave2/grey_pair_audit_v2/grey_corrections_v2.csv'); g = g[g.accepted]
pos = np.array([S[idx[a], idx[b]] for a, b in zip(g.clean_id, g.grey_id)])
same = grp[:, None] == grp[None, :]
iu = np.triu_indices(len(m), 1)
cross = ~same[iu]
cs = S[iu][cross]
q = dict(known_dup_min=float(pos.min()), known_dup_p01=float(np.quantile(pos, .01)), known_dup_p05=float(np.quantile(pos, .05)), known_dup_median=float(np.median(pos)),
         cross_group_max=float(cs.max()), cross_group_p9999=float(np.quantile(cs, .9999)), cross_group_p999=float(np.quantile(cs, .999)), n_cross_pairs=int(cross.sum()), load_seconds=load_s, total_seconds=time.perf_counter() - t)
thr = q['known_dup_p01']
a, b = iu[0][cross], iu[1][cross]
sel = cs >= min(thr, np.sort(cs)[-50])
top = pd.DataFrame(dict(a=m.id.values[a[sel]], b=m.id.values[b[sel]], sim=cs[sel], fold_a=fold[a[sel]], fold_b=fold[b[sel]], label_a=m.label.values[a[sel]], label_b=m.label.values[b[sel]],
                        clean_a=clean[a[sel]], clean_b=clean[b[sel]], grey_a=grey[a[sel]], grey_b=grey[b[sel]])).sort_values('sim', ascending=False)
top.to_csv(O/'t02_top_cross_group_pairs.csv', index=False)
hi = top[top.sim >= thr]
q['cross_group_pairs_above_known_p01'] = int(len(hi))
q['cross_fold_pairs_above_known_p01'] = int((hi.fold_a != hi.fold_b).sum())
q['cross_fold_clean_clean_above_known_p01'] = int(((hi.fold_a != hi.fold_b) & hi.clean_a & hi.clean_b).sum())
q['cross_fold_clean_clean_dev_vs_fold0_above_p01'] = int(((hi.fold_a != hi.fold_b) & hi.clean_a & hi.clean_b & ((hi.fold_a == 0) | (hi.fold_b == 0))).sum())
json.dump(q, open(O/'t02_summary.json', 'w'), indent=1); print(json.dumps(q, indent=1)); print(top.head(25).to_string(index=False))
# contact sheet of the 12 most similar cross-group pairs (raw RGB, downsampled) for visual check
rows = top.head(12)
sheet = Image.new('RGB', (2 * 128 + 10, 12 * 128), 'white')
for r, (_, p) in enumerate(rows.iterrows()):
    for c, i in enumerate((p.a, p.b)):
        with Image.open(R/'data/train'/f'{i}.png') as im: sheet.paste(im.convert('RGB').resize((128, 128)), (c * 138, r * 128))
sheet.save(O/'t02_top_pairs_sheet.png')
