"""Stage C — (1) morphology-preservation audit of candidate transforms, (2) example grids,
(3) inference-time permutation canonicalisation evaluated on fold-4 development images.

(1) Uses the project's own 36 scalar morphology descriptors (src/galaxy_features.py,
    notebook 05) computed on transformed vs original clean TRAINING images (folds 1-3).
    Change is expressed in units of the between-galaxy SD of each descriptor, so 0.1 means
    the transform moves the descriptor by 10% of the natural population spread.
(3) The canonicaliser is a per-image deterministic function: it estimates the channel order
    from the sky-noise chroma ellipse (centres obtained by permuting clean TRAINING images)
    and undoes it. No test statistic is used. Evaluated with known ground truth on fold 4.
"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).parent))
import ps_transforms as T, ps_features as PF
ROOT = Path(__file__).resolve().parents[5]; O = ROOT / 'outputs/runs/dell/photometric_shift'
sys.path.insert(0, str(ROOT / 'src'))
CENTRES = {'RGB': 19.77, 'RBG': 40.23, 'GRB': -19.77, 'GBR': 79.69, 'BRG': -40.23, 'BGR': -79.69}

def detect_perm(img, min_aniso=0.10, min_margin=4.0):
    f = PF.feats(img)
    a, an = f['sn_chroma_angle'], f['sn_chroma_aniso']
    d = {k: abs((a - c + 90) % 180 - 90) for k, c in CENTRES.items()}
    s = sorted(d.values()); best = min(d, key=d.get)
    if not np.isfinite(a) or an < min_aniso or s[1] - s[0] < min_margin: return 'RGB', False
    return best, True

def canonicalise(img):
    name, ok = detect_perm(img)
    if name == 'RGB': return img, name
    perm = T.PERMS[name]; inv = np.argsort(perm)
    return np.ascontiguousarray(img[..., inv]), name

AUDIT = {'perm_GBR': [('permute', 'GBR')], 'perm_BGR': [('permute', 'BGR')], 'grayscale': [('saturation', 0.)], 'sat_2.0': [('saturation', 2.)],
         'gamma_0.5': [('gamma', .5)], 'gamma_0.7': [('gamma', .7)], 'gamma_1.4': [('gamma', 1.4)], 'gamma_2.0': [('gamma', 2.)],
         'gain_0.6': [('brightness', .6)], 'blur_0.7': [('blur', .7)], 'blur_1.0': [('blur', 1.)], 'blur_1.5': [('blur', 1.5)], 'hue_+0.15': [('hue', .15)],
         'gain_rgb_0.8_1_1.25': [('gain', [0.8, 1.0, 1.25])]}

def _audit_one(args):
    import galaxy_features as gf
    i, img = args
    out = {'identity': gf.extract_features(img)}
    for k, s in AUDIT.items(): out[k] = gf.extract_features(T.apply(img, s))
    return out

def audit(n=200):
    man = pd.read_csv(ROOT / 'outputs/manifests/data_manifest_v1.csv')
    d = man[(~man.grey) & (~man.blank) & (man.overlay_decision == 'clean') & man.fold.isin([1, 2, 3])].sort_values('id')
    d = d.groupby('label', group_keys=False).apply(lambda g: g.sample(min(len(g), n // 10), random_state=0))
    X = np.load(ROOT / 'outputs/cache/train_u8.npy', mmap_mode='r'); ix = {k: j for j, k in enumerate(pd.read_csv(ROOT / 'data/train.csv').id)}
    t = time.perf_counter()
    with Pool(12) as p: res = p.map(_audit_one, [(i, np.asarray(X[ix[i]])) for i in d.id])
    ref = pd.DataFrame([r['identity'] for r in res])
    scal = [c for c in ref.columns if not c.startswith(('hog_', 'psd_'))]
    allf = pd.read_csv(ROOT / 'outputs/features/features_v1_plain.csv')
    sd = allf[scal].std().replace(0, np.nan)
    rows = []
    for k in AUDIT:
        tf = pd.DataFrame([r[k] for r in res])
        z = ((tf[scal] - ref[scal]).abs() / sd).median()
        groups = {'shape (axis ratio, ecc., Fourier m2/m4)': ['axis_ratio', 'eccentricity', 'axis_ratio_in', 'axis_ratio_out', 'fourier_m2_in', 'fourier_m4_in', 'fourier_m2_out'],
                  'size/concentration': ['r20', 'r50', 'r80', 'concentration', 'central_light_frac'],
                  'asymmetry/clumpiness (fine structure)': ['asymmetry', 'smoothness', 'gini', 'm20', 'fourier_m1_in', 'fourier_m3_in', 'fourier_m1_out', 'fourier_m3_out'],
                  'spiral/bar (pitch, twist, second peak)': ['pitch_inner', 'pitch_outer', 'pa_twist', 'peak2_ratio', 'peak2_sep'],
                  'colour': ['colour_rb', 'colour_gb', 'colour_rb_inner_minus_all']}
        r = {'transform': k, 'median_all_scalar': float(z.median())}
        for gname, cols in groups.items(): r[gname] = float(z[[c for c in cols if c in z.index]].median())
        rows.append(r)
    A = pd.DataFrame(rows); A.to_csv(O / 'results/stageC_morphology_audit.csv', index=False)
    print(A.round(3).to_string(), f'\n{time.perf_counter() - t:.0f}s', flush=True)

def examples():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    man = pd.read_csv(ROOT / 'outputs/manifests/data_manifest_v1.csv')
    d = man[(~man.grey) & (~man.blank) & (man.overlay_decision == 'clean') & man.fold.isin([1, 2, 3])]
    pick = [d[d.label == k].sample(1, random_state=5).id.iloc[0] for k in (5, 6, 7, 9, 1)]
    X = np.load(ROOT / 'outputs/cache/train_u8.npy', mmap_mode='r'); ix = {k: j for j, k in enumerate(pd.read_csv(ROOT / 'data/train.csv').id)}
    cols = [('original', []), ('perm GBR', [('permute', 'GBR')]), ('perm BGR', [('permute', 'BGR')]), ('gamma 0.5', [('gamma', .5)]), ('gamma 2.0', [('gamma', 2.)]),
            ('sat 2.0', [('saturation', 2.)]), ('blur σ=1.0', [('blur', 1.)]), ('blur σ=1.5', [('blur', 1.5)]), ('grayscale', [('saturation', 0.)])]
    fig, ax = plt.subplots(len(pick), len(cols), figsize=(2 * len(cols), 2.1 * len(pick)))
    for r, i in enumerate(pick):
        img = np.asarray(X[ix[i]])
        for c, (n, s) in enumerate(cols):
            ax[r, c].imshow(T.apply(img, s)[64:192, 64:192]); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0: ax[r, c].set_title(n, fontsize=9)
        ax[r, 0].set_ylabel(f'{i}\nclass {int(man.set_index("id").label[i])}', fontsize=8)
    plt.suptitle('Training-only augmentation candidates (central 128 px crop, clean training images)', fontsize=10)
    plt.tight_layout(); plt.savefig(O / 'figures/C1_augmentation_examples.png', dpi=80); plt.close()

def canon_eval():
    """Detector accuracy with known ground truth + predictions of existing models after canonicalisation."""
    import ps_models as M
    from ps_stageB import fold4, conditions, transform, mixture_spec
    d = fold4(); X = np.load(ROOT / 'outputs/cache/train_u8.npy', mmap_mode='r'); ix = {k: j for j, k in enumerate(pd.read_csv(ROOT / 'data/train.csv').id)}
    base = [np.asarray(X[ix[i]]) for i in d.id]; C = conditions()
    conds = ['identity', 'perm_RBG', 'perm_GRB', 'perm_GBR', 'perm_BRG', 'perm_BGR', 'mixture_A', 'blur_1.0', 'gamma_2.0', 'sat_2.0', 'grayscale']
    acc = {}; imgs = {}
    for c in conds:
        tim = [transform(im, i, C[c]) for im, i in zip(base, d.id)]
        with Pool(12) as p: det = p.map(detect_perm, tim)
        names = [n for n, _ in det]
        if c.startswith('perm_'): truth = [c[5:]] * len(d)
        elif c == 'mixture_A': truth = [next((p for n, p in mixture_spec(i) if n == 'permute'), 'RGB') for i in d.id]
        else: truth = ['RGB'] * len(d)
        acc[c] = dict(correct=float(np.mean([a == b for a, b in zip(names, truth)])), determined=float(np.mean([ok for _, ok in det])),
                      changed_when_true_identity=float(np.mean([a != 'RGB' for a, b in zip(names, truth) if b == 'RGB'])) if 'RGB' in truth else None)
        imgs[c] = [np.ascontiguousarray(im[..., np.argsort(T.PERMS[n])]) if n != 'RGB' else im for im, n in zip(tim, names)]
        print(c, acc[c], flush=True)
    (O / 'results/stageC_canonicaliser_accuracy.json').write_text(json.dumps(acc, indent=1))
    P = O / 'results/stageB_probs'
    for name in ['dell', 'hp', 'x58']:
        m = M.build(name)
        for c in conds:
            out = P / f'{name}__canon_{c}.npy'
            if not out.exists(): np.save(out, M.predict(m, imgs[c]).astype(np.float32))
        del m

if __name__ == '__main__':
    what = sys.argv[1:] or ['audit', 'examples']
    if 'audit' in what: audit()
    if 'examples' in what: examples()
    if 'canon' in what: canon_eval()
