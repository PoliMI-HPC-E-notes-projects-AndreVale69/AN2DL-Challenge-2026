"""Stage A — statistical comparison of training and (unlabelled) test photometry.

Descriptive use of test pixels only: no model, augmentation or threshold that will be
used for training/prediction is fitted on test data. Null distributions/thresholds come
from clean development training images (folds 1-4; fold 0 stays locked).
Outputs go to outputs/runs/dell/photometric_shift/results/stageA_* and figures/.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[5]
O = ROOT / 'outputs/runs/dell/photometric_shift'; RES = O / 'results'; FIG = O / 'figures'
rng = np.random.default_rng(42)
PERM_CENTRES = {'RGB': 19.77, 'RBG': 40.23, 'GRB': -19.77, 'GBR': 79.69, 'BRG': -40.23, 'BGR': -79.69}  # simulated medians (train images)

def load():
    tr = pd.read_csv(RES / 'features_train.csv'); te = pd.read_csv(RES / 'features_test.csv')
    m = pd.read_csv(ROOT / 'outputs/manifests/data_manifest_v1.csv').set_index('id').loc[tr.id]
    tr['label'] = m.label.values; tr['fold'] = m.fold.values; tr['group'] = m.group.values
    tr['subset'] = np.select([m.blank.values, m.grey.values, m.overlay_decision.values != 'clean'], ['blank', 'grey', 'overlay'], 'clean')
    for d in (tr, te):
        d['sky_lum'] = d[['sky_r', 'sky_g', 'sky_b']].mean(axis=1)
        d['log_sky'] = np.log(d.sky_lum.clip(lower=1)); d['log_chroma'] = np.log(d.sn_chroma_ratio)
        d['noise_per_sky'] = np.log(d.ns_fine / d.sky_lum.clip(lower=1))
    return tr, te

def angdist(a, b):
    d = (a - b + 90) % 180 - 90; return np.abs(d)

def perm_class(d, min_aniso=0.10):
    names = list(PERM_CENTRES); A = np.stack([angdist(d.sn_chroma_angle.values, PERM_CENTRES[n]) for n in names], 1)
    k = A.argmin(1); lab = np.array(names)[k]
    s = np.sort(A, 1); margin = s[:, 1] - s[:, 0]
    lab = np.where((d.sn_chroma_aniso.values < min_aniso) | (margin < 4), 'undetermined', lab)
    return lab

def detectors(c, d, alpha):
    """Two-sided (or one-sided) train-null thresholds at level alpha on clean dev training images."""
    out = {}
    lo, hi = c.log_sky.quantile([alpha / 2, 1 - alpha / 2]); out['intensity'] = (d.log_sky < lo) | (d.log_sky > hi)
    lo, hi = c.log_chroma.quantile([alpha / 2, 1 - alpha / 2]); out['saturation'] = (d.log_chroma < lo) | (d.log_chroma > hi)
    hi = c.ns_mid_fine.quantile(1 - alpha); out['blur'] = d.ns_mid_fine > hi
    lo, hi = c.noise_per_sky.quantile([alpha / 2, 1 - alpha / 2]); out['noise_per_sky'] = (d.noise_per_sky < lo) | (d.noise_per_sky > hi)
    p = perm_class(d); out['permutation'] = pd.Series((p != 'RGB') & (p != 'undetermined'), index=d.index)
    return pd.DataFrame(out)

def smd(a, b):
    s = np.sqrt((a.var() + b.var()) / 2); return (b.mean() - a.mean()) / s if s > 0 else np.nan

def boot_ci(f, a, b, n=500):
    v = [f(a.sample(len(a), replace=True, random_state=i), b.sample(len(b), replace=True, random_state=10_000 + i)) for i in range(n)]
    return np.percentile(v, [2.5, 97.5]).tolist()

def domain_auc(Xa, Xb, seed=42, importance=False, cols=None):
    X = np.vstack([Xa, Xb]); y = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
    w = np.where(y == 1, len(Xa) / len(Xb), 1.0)
    p = np.zeros(len(y)); imps = []
    for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)):
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15, random_state=seed)
        clf.fit(X[a], y[a], sample_weight=w[a]); p[b] = clf.predict_proba(X[b])[:, 1]
        if importance and k == 0:
            sub = rng.choice(b, min(3000, len(b)), replace=False)
            r = permutation_importance(clf, X[sub], y[sub], scoring='roc_auc', n_repeats=5, random_state=seed)
            imps = r.importances_mean
    auc = roc_auc_score(y, p)
    bs = []
    for i in range(300):
        ii = rng.integers(0, len(y), len(y)); bs.append(roc_auc_score(y[ii], p[ii]))
    return dict(auc=float(auc), ci95=np.percentile(bs, [2.5, 97.5]).tolist(), n_train=int(len(Xa)), n_test=int(len(Xb))), p, (dict(zip(cols, map(float, imps))) if importance else None)

def main():
    tr, te = load()
    c = tr[(tr.subset == 'clean') & (tr.fold != 0)].copy()
    alld = tr[tr.fold != 0].copy()
    R = {}
    # ------------------------------------------------------------------ effect sizes
    feats = ['log_sky', 'sn_luma', 'ns_fine', 'ns_mid_fine', 'log_chroma', 'sn_chroma_angle', 'noise_per_sky', 'ncorr_rg', 'ncorr_bg',
             'col_rg', 'col_bg', 'core_rg', 'grad_rg', 'slope_rg', 'slope_bg', 'fg_sat_mean', 'fg_a', 'fg_b', 'fg_hue',
             'glob_mean_r', 'glob_mean_g', 'glob_mean_b', 'glob_sat_mean', 'peak_lum', 'peak_snr', 'fg_contrast', 'sat_any',
             'fg_area', 'r50', 'r90', 'centroid_off']
    rows = []
    for f in feats:
        a, b = c[f].dropna(), te[f].dropna()
        ks = stats.ks_2samp(a, b)
        w1 = stats.wasserstein_distance(a, b) / a.std()
        rows.append(dict(feature=f, train_median=a.median(), test_median=b.median(), train_iqr=a.quantile(.75) - a.quantile(.25), test_iqr=b.quantile(.75) - b.quantile(.25),
                         smd=smd(a, b), smd_ci=boot_ci(smd, a, b, 200), ks_D=ks.statistic, ks_p=ks.pvalue, w1_over_sd=w1,
                         sd_ratio=b.std() / a.std(), test_out_99=float(((b < a.quantile(.005)) | (b > a.quantile(.995))).mean())))
    E = pd.DataFrame(rows); E.to_csv(RES / 'stageA_effect_sizes.csv', index=False)
    # per-class null check: the sky-noise descriptors must not depend on morphology
    pcs = c.groupby('label')[['sn_chroma_angle', 'log_chroma', 'log_sky', 'ns_mid_fine', 'noise_per_sky']].median()
    kw = {f: float(stats.kruskal(*[g[f].values for _, g in c.groupby('label')]).pvalue) for f in pcs.columns}
    eta = {}
    for f in pcs.columns:
        gm = c[f].mean(); ssb = sum(len(g) * (g[f].mean() - gm) ** 2 for _, g in c.groupby('label')); eta[f] = float(ssb / ((c[f] - gm) ** 2).sum())
    pcs.to_csv(RES / 'stageA_sky_descriptors_by_class.csv')
    R['sky_descriptor_class_dependence'] = dict(kruskal_p=kw, eta_squared=eta)
    # ------------------------------------------------------------------ permutation classes
    for name, d in [('train_clean', c), ('train_grey', tr[tr.subset == 'grey']), ('test', te)]:
        R[f'perm_counts_{name}'] = pd.Series(perm_class(d)).value_counts().to_dict()
    te['perm'] = perm_class(te); c['perm'] = perm_class(c)
    # cross-check with galaxy colour: G-channel should be the middle flux in natural renders
    def g_middle(d):
        Fr, Fg, Fb = np.exp(d.col_rg), 1.0, np.exp(d.col_bg)
        return ((Fg >= np.minimum(Fr, Fb)) & (Fg <= np.maximum(Fr, Fb)))
    R['g_middle_fraction'] = dict(train_clean=float(g_middle(c).mean()), **{f'test_{k}': float(g_middle(te[te.perm == k]).mean()) for k in PERM_CENTRES})
    # ------------------------------------------------------------------ detectors & union at several alphas
    det = {}
    for alpha in (0.002, 0.01, 0.05):
        Dc = detectors(c, c, alpha); Dt = detectors(c, te, alpha)
        det[alpha] = dict(train_null={k: float(v.mean()) for k, v in Dc.items()} | {'any': float(Dc.any(axis=1).mean())},
                          test={k: float(v.mean()) for k, v in Dt.items()} | {'any': float(Dt.any(axis=1).mean())},
                          test_any_excess=float((Dt.any(axis=1).mean() - Dc.any(axis=1).mean()) / (1 - Dc.any(axis=1).mean())))
        if alpha == 0.01:
            Dt01 = Dt
    R['detectors'] = {str(k): v for k, v in det.items()}
    co = Dt01.astype(int); R['detector_cooccurrence'] = (co.T @ co / len(co)).round(4).to_dict()
    R['n_families_hist'] = co.sum(axis=1).value_counts().sort_index().to_dict()
    te = pd.concat([te, Dt01.add_prefix('det_')], axis=1); te['det_any'] = Dt01.any(axis=1)
    te[['id', 'perm'] + [k for k in te if k.startswith('det_')]].to_csv(RES / 'stageA_test_detections.csv', index=False)
    # ------------------------------------------------------------------ candidate definitions of "57%"
    cand = {}
    def frac(mask_t, mask_c): return dict(test=float(mask_t.mean()), train_clean_null=float(mask_c.mean()))
    for ref_name, ref in [('clean', c), ('all_dev_incl_grey_overlay', alld)]:
        for f in ['glob_mean_r', 'glob_mean_g', 'glob_mean_b']:
            lo, hi = ref[f].quantile([.025, .975]); cand[f'{f} outside {ref_name} 95% range'] = frac((te[f] < lo) | (te[f] > hi), (c[f] < lo) | (c[f] > hi))
        mu = ref[['glob_mean_r', 'glob_mean_g', 'glob_mean_b']].mean().values; S = np.cov(ref[['glob_mean_r', 'glob_mean_g', 'glob_mean_b']].T.values)
        def mah(d): x = d[['glob_mean_r', 'glob_mean_g', 'glob_mean_b']].values - mu; return np.einsum('ij,jk,ik->i', x, np.linalg.inv(S), x)
        thr = stats.chi2.ppf(.95, 3); cand[f'mean RGB Mahalanobis > chi2_95 ({ref_name})'] = frac(mah(te) > thr, mah(c) > thr)
        thr = np.quantile(mah(ref), .95); cand[f'mean RGB Mahalanobis > empirical q95 ({ref_name})'] = frac(mah(te) > thr, mah(c) > thr)
    for f in ['fg_a', 'fg_b', 'fg_hue', 'col_rg', 'col_bg', 'fg_sat_mean', 'glob_sat_mean', 'ncorr_bg']:
        lo, hi = c[f].quantile([.025, .975]); cand[f'{f} outside clean 95% range'] = frac((te[f] < lo) | (te[f] > hi), (c[f] < lo) | (c[f] > hi))
    gc = c.glob_mean_r - c.glob_mean_b; gt = te.glob_mean_r - te.glob_mean_b
    cand['R-B mean difference sign differs from train majority'] = frac(np.sign(gt) != np.sign(gc.median()), np.sign(gc) != np.sign(gc.median()))
    dom_r = np.argmax(te[['glob_mean_r', 'glob_mean_g', 'glob_mean_b']].values, 1); dom_c = np.argmax(c[['glob_mean_r', 'glob_mean_g', 'glob_mean_b']].values, 1)
    cand['dominant mean channel != train majority channel'] = frac(dom_r != np.bincount(dom_c).argmax(), dom_c != np.bincount(dom_c).argmax())
    cand['sky not in train core [31,37)'] = frac(~te.sky_lum.between(31, 37, inclusive='left'), ~c.sky_lum.between(31, 37, inclusive='left'))
    for a in ('0.002', '0.01', '0.05'):
        cand[f'any explicit corruption family detected (alpha={a})'] = dict(test=det[float(a)]['test']['any'], train_clean_null=det[float(a)]['train_null']['any'])
    R['candidate_57_definitions'] = cand
    # ------------------------------------------------------------------ domain classifiers
    groups = {'all_photometric': ['log_sky', 'sn_luma', 'ns_fine', 'ns_mid_fine', 'ns_coarse_fine', 'log_chroma', 'sn_chroma_angle', 'sn_chroma_aniso', 'noise_per_sky', 'ncorr_rg', 'ncorr_bg', 'ncorr_rb',
                                     'col_rg', 'col_bg', 'core_rg', 'core_bg', 'grad_rg', 'grad_bg', 'slope_rg', 'slope_bg', 'loglog_rg', 'loglog_bg', 'fg_sat_mean', 'fg_a', 'fg_b', 'glob_mean_r', 'glob_mean_g', 'glob_mean_b',
                                     'glob_sat_mean', 'peak_lum', 'peak_snr', 'fg_contrast', 'sat_any', 'sky_rg', 'sky_bg', 'frac0_g', 'frac255_g'],
              'sky_noise_only (object independent)': ['log_sky', 'sn_luma', 'ns_fine', 'ns_mid_fine', 'ns_coarse_fine', 'log_chroma', 'sn_chroma_angle', 'sn_chroma_aniso', 'noise_per_sky', 'ncorr_rg', 'ncorr_bg', 'ncorr_rb', 'sky_rg', 'sky_bg'],
              'galaxy_colour_only': ['col_rg', 'col_bg', 'core_rg', 'core_bg', 'grad_rg', 'grad_bg', 'slope_rg', 'slope_bg', 'fg_sat_mean', 'fg_a', 'fg_b'],
              'structure_only (size/shape proxies)': ['fg_area', 'fg_frac', 'r50', 'r90', 'centroid_off']}
    DA = {}
    te_sub = te.sample(6000, random_state=1)
    resid = te[~te.det_any]
    resid_sub = resid.sample(min(6000, len(resid)), random_state=1)
    for gname, cols in groups.items():
        r, _, imp = domain_auc(c[cols].values, te_sub[cols].values, importance=(gname == 'all_photometric'), cols=cols)
        DA[gname + ' | train_clean vs test'] = r
        if imp: R['domain_importance_all_photometric'] = dict(sorted(imp.items(), key=lambda kv: -kv[1])[:15])
        r2, _, _ = domain_auc(c[cols].values, resid_sub[cols].values)
        DA[gname + ' | train_clean vs test WITHOUT detected corruptions'] = r2
    # grey/overlay contamination: compare all-dev training vs clean training against test
    cols = groups['all_photometric']
    DA['all_photometric | train_ALL_dev (incl grey/overlay) vs test'] = domain_auc(alld[cols].values, te_sub[cols].values)[0]
    # control: two halves of clean training (should be ~0.5)
    h = c.sample(frac=1, random_state=3); DA['all_photometric | clean train half A vs half B (null)'] = domain_auc(h.iloc[:len(h)//2][cols].values, h.iloc[len(h)//2:][cols].values)[0]
    R['domain_classifiers'] = DA
    # ------------------------------------------------------------------ class composition (predicted) and transform association
    sub = pd.read_csv(ROOT / 'outputs/runs/dell/wave6/prepared_candidates/hp_dell_70/submission.csv').set_index('id').loc[te.id]
    te['pred'] = sub.label.values
    R['predicted_test_class_mix_hp_dell_70'] = te.pred.value_counts(normalize=True).sort_index().round(4).to_dict()
    R['train_clean_dev_class_mix'] = c.label.value_counts(normalize=True).sort_index().round(4).to_dict()
    R['train_all_class_mix'] = tr.label.value_counts(normalize=True).sort_index().round(4).to_dict()
    ct = pd.crosstab(te.pred, te.det_any, normalize='columns'); ct.to_csv(RES / 'stageA_predclass_by_corruption.csv')
    chi = stats.chi2_contingency(pd.crosstab(te.pred, te.det_any))
    R['predicted_class_vs_detected_corruption_chi2'] = dict(chi2=float(chi.statistic), p=float(chi.pvalue), cramers_v=float(np.sqrt(chi.statistic / len(te) / 9)))
    # class-conditional check: within predicted class, galaxy colour shift for undetected test images vs train class
    cc = []
    for k in range(10):
        a = c[c.label == k]; b = te[(te.pred == k) & ~te.det_any]
        cc.append(dict(cls=k, n_train=len(a), n_test_undetected=len(b), smd_col_rg=smd(a.col_rg, b.col_rg), smd_col_bg=smd(a.col_bg, b.col_bg), smd_fg_a=smd(a.fg_a, b.fg_a), smd_r50=smd(a.r50, b.r50)))
    pd.DataFrame(cc).to_csv(RES / 'stageA_classconditional_undetected.csv', index=False)
    (RES / 'stageA_summary.json').write_text(json.dumps(R, indent=1, default=float))
    figures(c, tr, te)
    print(json.dumps({k: R[k] for k in ('detectors', 'domain_classifiers', 'n_families_hist')}, indent=1, default=float))

def figures(c, tr, te):
    X = np.load(ROOT / 'outputs/cache/test_u8.npy', mmap_mode='r'); idx = {i: k for k, i in enumerate(te.id)}
    Xt = np.load(ROOT / 'outputs/cache/train_u8.npy', mmap_mode='r'); idt = {i: k for k, i in enumerate(tr.id)}
    rows = [('train clean', c.sample(7, random_state=0), Xt, idt)]
    for p in ['RBG', 'GRB', 'GBR', 'BRG', 'BGR']:
        rows.append((f'test perm {p}', te[(te.perm == p) & ~te.det_intensity & ~te.det_blur & ~te.det_saturation].sample(7, random_state=0), X, idx))
    rows.append(('test saturation', te[te.det_saturation & (te.perm == 'RGB')].sample(7, random_state=0), X, idx))
    rows.append(('test intensity', te[te.det_intensity & (te.perm == 'RGB')].sample(7, random_state=0), X, idx))
    rows.append(('test blur', te[te.det_blur & (te.perm == 'RGB')].sample(7, random_state=0), X, idx))
    rows.append(('test undetected', te[~te.det_any].sample(7, random_state=0), X, idx))
    fig, ax = plt.subplots(len(rows), 7, figsize=(14, 2.1 * len(rows)))
    for r, (name, d, A, ix) in enumerate(rows):
        for k, (_, row) in enumerate(d.iterrows()):
            ax[r, k].imshow(A[ix[row.id]]); ax[r, k].set_xticks([]); ax[r, k].set_yticks([])
            ax[r, k].set_title(f'{row.id}', fontsize=6)
        ax[r, 0].set_ylabel(name, fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / 'A2_examples_by_family.png', dpi=75); plt.close()

if __name__ == '__main__':
    main()
