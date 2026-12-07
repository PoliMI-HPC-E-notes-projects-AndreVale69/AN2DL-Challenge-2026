"""Stage A label-free normalisation diagnostics on the 2104 strict development images (CPU only).
Per image/channel: denominators under N0/N1/N2 for clean and corrupted copies; galaxy outskirts, colour index and
sky-texture amplitude in normalised space (clean vs blur 0.7). N1 uses the k-model calibrated on the image's
complementary training folds (never on its own fold). Labels/modes only used for stratified reporting.
Outputs metrics/normdiag/*.csv, normdiag.json, gallery_class0.png."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from w8_common import *  # noqa
from concurrent.futures import ThreadPoolExecutor
OUT = Path(os.environ.get('W8_DIAG_OUT', O / 'metrics/normdiag')); OUT.mkdir(parents=True, exist_ok=True)  # override only for smoke tests
CONDS = ['blur_0.5', 'blur_0.7', 'blur_1.0', 'blur_1.5', 'skyblur_0.7', 'galblur_0.7', 'noise_8']
NORMS = ['N0', 'N1', 'N2']


def regions(r):
    """Galaxy mask (feathered src_mask>0.5), bright core and faint outskirts, at 128 px (2x2 box)."""
    lum = r.astype(np.float32).mean(2); x, sn = sky_sigma0(r); sky = np.mean([s[0] for s in sn]); sig = np.mean([s[1] for s in sn])
    m = src_mask(r)[..., 0] > .5; sm = ndi.gaussian_filter(lum, 1.5)
    core = m & (sm > sky + 10 * sig); out = m & ~core & (sm > sky + 0.5 * sig)
    ds = lambda b: b.reshape(128, 2, 128, 2).mean((1, 3)) > .5
    sky_r = ~ndi.binary_dilation(m, iterations=8)  # whole-image sky away from the source mask
    return ds(m), ds(core), ds(out), ds(sky_r)


def one(args):
    k, rid, fold, kms = args
    raw, _, _ = PREP; r = np.asarray(raw[k]); rows = []
    dens = {}
    for cond in ['identity'] + CONDS:
        rr = r if cond == 'identity' else transform(r, rid, cond)
        for n in NORMS:
            dens[cond, n] = denominators(rr, n, kms[fold])[2]
    m, core, out, sky = regions(r)
    imgs = {(cond, n): normalise(r if cond == 'identity' else transform(r, rid, cond), n, kms[fold]) for cond in ('identity', 'blur_0.7', 'skyblur_0.7') for n in NORMS}
    for n in NORMS:
        s0 = dens['identity', n]
        row = dict(id=rid, fold=fold, norm=n, floor_hits=int(sum(v <= .5 for v in s0)), finite=bool(np.isfinite(imgs['identity', n]).all()), **{f'sigma_c{c}': s0[c] for c in range(3)})
        for cond in CONDS:
            for c in range(3):
                row[f'logratio_{cond}_c{c}'] = float(np.log(dens[cond, n][c] / s0[c]))
        a = imgs['identity', n]
        for cond in ('blur_0.7', 'skyblur_0.7'):
            b = imgs[cond, n]; tg = cond.split('_')[0]
            row[f'outskirt_ratio_{tg}'] = float(b[:, out].mean() / max(a[:, out].mean(), 1e-6)) if out.sum() >= 5 else np.nan
            row[f'core_ratio_{tg}'] = float(b[:, core].mean() / max(a[:, core].mean(), 1e-6)) if core.sum() >= 5 else np.nan
            row[f'colour_shift_RmB_{tg}'] = float(np.median(b[0, m] - b[2, m]) - np.median(a[0, m] - a[2, m])) if m.sum() >= 5 else np.nan
            row[f'sky_std_ratio_{tg}'] = float(b[:, sky].std(axis=1).mean() / max(a[:, sky].std(axis=1).mean(), 1e-6))
        row['colour_RmB_clean'] = float(np.median(a[0, m] - a[2, m])) if m.sum() >= 5 else np.nan
        row['outskirt_mean_clean'] = float(a[:, out].mean()) if out.sum() >= 5 else np.nan
        row['outskirt_px'] = int(out.sum()); row['galaxy_px'] = int(m.sum())
        rows.append(row)
    return rows


def gallery(a, kms):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    raw, _, ix = PREP; sel = a[(a.label == 0) & a.fold.eq(4)].sort_values('id').head(6)
    cols = [('identity', 'N0'), ('blur_0.7', 'N0'), ('identity', 'N2'), ('blur_0.7', 'N2'), ('blur_0.7', 'N1'), ('skyblur_0.7', 'N0')]
    fig, ax = plt.subplots(len(sel), len(cols), figsize=(2.2 * len(cols), 2.2 * len(sel)))
    for i, (rid, f) in enumerate(zip(sel.id, sel.fold)):
        r = np.asarray(raw[ix.get_loc(rid)])
        for jx, (cond, n) in enumerate(cols):
            z = normalise(r if cond == 'identity' else transform(r, rid, cond), n, kms[f]).transpose(1, 2, 0)
            ax[i, jx].imshow(np.clip(z / 4.0, 0, 1)); ax[i, jx].set_xticks([]); ax[i, jx].set_yticks([])
            if i == 0: ax[i, jx].set_title(f'{n} {cond}', fontsize=8)
        ax[i, 0].set_ylabel(rid, fontsize=7)
    fig.suptitle('Class 0 (fold 4), fixed display scale asinh/4: N0 inflates blurred sky/outskirts; N2 does not', fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / 'gallery_class0.png', dpi=110); plt.close(fig)


if __name__ == '__main__':
    PREP = wc.prepare(); a = strict(); raw, clean, ix = PREP
    if os.environ.get('W8_DIAG_LIMIT'):  # smoke test only
        a = a.groupby('label', group_keys=False).head(int(os.environ['W8_DIAG_LIMIT'])).reset_index(drop=True)
    kms = {f: kmodel_for(f) for f in (1, 2, 3, 4)}
    t = time.time()
    with ThreadPoolExecutor(int(os.environ.get('W8_THREADS', 4))) as pl:
        rows = [x for rr in pl.map(one, [(ix.get_loc(i), i, f, kms) for i, f in zip(a.id, a.fold)]) for x in rr]
    d = pd.DataFrame(rows); d.to_csv(OUT / 'per_image_raw.csv', index=False)
    modes = pd.read_csv(Path.home() / 'an2dl_imgform/train_modes.csv').set_index('id')['mode']
    d['label'] = d.id.map(a.set_index('id')['label']); d['mode'] = d.id.map(modes); d.to_csv(OUT / 'per_image.csv', index=False)
    summ = {}
    for n, g in d.groupby('norm'):
        s = dict(floor_hit_images_frac=float((g.floor_hits > 0).mean()), nonfinite=int((~g.finite).sum()))
        for cond in CONDS:
            v = g[[f'logratio_{cond}_c{c}' for c in range(3)]].to_numpy()
            s[f'median_abs_logratio_{cond}'] = float(np.median(np.abs(v))); s[f'median_ratio_{cond}'] = float(np.exp(np.median(v)))
            s[f'p90_abs_logratio_{cond}'] = float(np.quantile(np.abs(v), .9))
        for k in ['outskirt_ratio_blur', 'core_ratio_blur', 'colour_shift_RmB_blur', 'sky_std_ratio_blur', 'outskirt_ratio_skyblur', 'colour_shift_RmB_skyblur', 'sky_std_ratio_skyblur']:
            s[k + '_median'] = float(g[k].median()); s[k + '_class0_median'] = float(g[g.label == 0][k].median())
            s[k + '_by_mode'] = {str(m_): float(x) for m_, x in g.groupby('mode')[k].median().items()}
        s['abs_colour_shift_blur_by_class'] = {int(c): float(x) for c, x in g.groupby('label').colour_shift_RmB_blur.apply(lambda z: z.abs().median()).items()}
        s['outskirt_ratio_blur_by_class'] = {int(c): float(x) for c, x in g.groupby('label').outskirt_ratio_blur.median().items()}
        s['median_ratio_blur_0.7_by_mode'] = {str(m_): float(np.exp(np.median(gg[[f'logratio_blur_0.7_c{c}' for c in range(3)]].to_numpy()))) for m_, gg in g.groupby('mode')}
        s['sigma_c_median_by_mode'] = {str(m_): [float(gg[f'sigma_c{c}'].median()) for c in range(3)] for m_, gg in g.groupby('mode')}
        summ[n] = s
    # clean-image change N2 vs N0 (what retraining will see)
    p0 = d[d.norm == 'N0'].set_index('id'); p2 = d[d.norm == 'N2'].set_index('id')
    rat = np.log(p2[[f'sigma_c{c}' for c in range(3)]].to_numpy() / p0[[f'sigma_c{c}' for c in range(3)]].to_numpy())
    summ['N2_vs_N0_clean'] = dict(median_ratio=float(np.exp(np.median(rat))), by_mode={str(m_): float(np.exp(np.median(rat[(p0['mode'] == m_).to_numpy()]))) for m_ in sorted(p0['mode'].dropna().unique())},
                                  channel_ratio_spread_median=float(np.median(rat.max(1) - rat.min(1))),
                                  colour_index_clean_N0_vs_N2_corr=float(np.corrcoef(p0.colour_RmB_clean.fillna(0), p2.colour_RmB_clean.fillna(0))[0, 1]))
    sel = dict(N0_median_abs_logratio_blur07=summ['N0']['median_abs_logratio_blur_0.7'])
    for n in ('N1', 'N2'):
        sel[n] = dict(median_abs_logratio_blur07=summ[n]['median_abs_logratio_blur_0.7'], criterion_a=summ[n]['median_abs_logratio_blur_0.7'] <= summ['N0']['median_abs_logratio_blur_0.7'] / 3,
                      criterion_b=summ[n]['floor_hit_images_frac'] <= .01 and summ[n]['nonfinite'] == 0)
    sel['selected'] = 'N2' if (sel['N2']['criterion_a'] and sel['N2']['criterion_b']) else 'N1' if (sel['N1']['criterion_a'] and sel['N1']['criterion_b']) else None
    summ['selection'] = sel; summ['seconds'] = time.time() - t; summ['kmodels'] = {f: j(CACHE / f'kmodel_fold{f}.json') for f in (1, 2, 3, 4)}
    dump(OUT / 'normdiag.json', summ); print(json.dumps(sel), flush=True)
    gallery(a, kms); print('DONE', round(time.time() - t), flush=True)
