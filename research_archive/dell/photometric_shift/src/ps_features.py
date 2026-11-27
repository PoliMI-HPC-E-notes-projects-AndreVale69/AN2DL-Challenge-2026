"""Stage A — per-image photometric and forensic descriptors (train + test).

Descriptive only: no parameter is fitted on any image set here. Every feature is a
fixed function of one image. Run from the repository root:
    uv run --locked --no-sync python outputs/runs/dell/photometric_shift/src/ps_features.py
Inputs : outputs/cache/{train,test}_u8.npy (uint8 N x 256 x 256 x 3, verified against PNGs below)
Output : outputs/runs/dell/photometric_shift/results/features_{train,test}.parquet/csv
"""
import os, sys, time, json
os.environ.setdefault('OMP_NUM_THREADS', '1')
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from PIL import Image

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / 'outputs/runs/dell/photometric_shift/results'
B = 16  # border ring width used as sky estimate (same as notebook 01 §8)

def _ring(a):
    return np.concatenate([a[:B].reshape(-1, *a.shape[2:]), a[-B:].reshape(-1, *a.shape[2:]),
                           a[B:-B, :B].reshape(-1, *a.shape[2:]), a[B:-B, -B:].reshape(-1, *a.shape[2:])])

def srgb_to_lab(rgb):
    """rgb in [0,1], (...,3) -> CIE L*a*b* (D65)."""
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)

def hsv(rgb):
    mx = rgb.max(-1); mn = rgb.min(-1); d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-9), 0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    h = np.zeros_like(mx)
    m = d > 1e-9
    rr = m & (mx == r); gg = m & (mx == g) & ~rr; bb = m & ~rr & ~gg
    h[rr] = ((g - b)[rr] / d[rr]) % 6; h[gg] = (b - r)[gg] / d[gg] + 2; h[bb] = (r - g)[bb] / d[bb] + 4
    return h * 60, s, mx

def circ_mean_deg(h, w=None):
    t = np.deg2rad(h); w = np.ones_like(t) if w is None else w
    return float(np.rad2deg(np.arctan2((w * np.sin(t)).sum(), (w * np.cos(t)).sum())) % 360)

def feats(img):
    a = img.astype(np.float32)
    f = {}
    # --- naive global statistics (what a quick analysis would compute) ---
    for k, c in enumerate('rgb'):
        f[f'glob_mean_{c}'] = float(a[..., k].mean()); f[f'glob_std_{c}'] = float(a[..., k].std())
    hh, ss, vv = hsv(a / 255.)
    f['glob_sat_mean'] = float(ss.mean()); f['glob_val_mean'] = float(vv.mean())
    lab = srgb_to_lab(a / 255.)
    f['glob_L'] = float(lab[..., 0].mean()); f['glob_a'] = float(lab[..., 1].mean()); f['glob_b'] = float(lab[..., 2].mean())
    # --- sky (border ring) ---
    L0 = a.mean(-1)
    ring = _ring(a)
    sky = np.median(ring, 0)
    for k, c in enumerate('rgb'):
        f[f'sky_{c}'] = float(sky[k])
    f['sky_rg'] = float(sky[0] - sky[1]); f['sky_bg'] = float(sky[2] - sky[1])
    # high-pass residual noise per channel and inter-channel noise correlation
    res = a - ndi.uniform_filter(a, size=(3, 3, 1), mode='reflect')
    rr = _ring(res)
    sig = 1.4826 * np.median(np.abs(rr - np.median(rr, 0)), 0) * np.sqrt(9 / 8)
    for k, c in enumerate('rgb'):
        f[f'noise_{c}'] = float(sig[k])
    f['noise_lum'] = float(sig.mean())
    f['noise_ratio_rg'] = float(np.log((sig[0] + 1e-3) / (sig[1] + 1e-3)))
    f['noise_ratio_bg'] = float(np.log((sig[2] + 1e-3) / (sig[1] + 1e-3)))
    ok = (np.abs(rr) < 5 * np.maximum(sig, 0.5)).all(1)
    q = rr[ok]
    if len(q) > 100 and q.std(0).min() > 1e-6:
        C = np.corrcoef(q.T)
        f['ncorr_rg'] = float(C[0, 1]); f['ncorr_bg'] = float(C[1, 2]); f['ncorr_rb'] = float(C[0, 2])
    else:
        f['ncorr_rg'] = f['ncorr_bg'] = f['ncorr_rb'] = np.nan
    # Sky-noise opponent decomposition (object independent): luma vs chroma noise.
    # Saturation scaling multiplies chroma noise, hue rotation rotates the chroma
    # noise ellipse, brightness/contrast scale luma noise; galaxy morphology plays no role.
    T = np.array([[1, 1, 1], [1, -1, 0], [1, 1, -2]], np.float64) / np.array([[np.sqrt(3)], [np.sqrt(2)], [np.sqrt(6)]])
    o = q.astype(np.float64) @ T.T if len(q) > 100 else np.zeros((0, 3))
    if len(o) > 100:
        sl = o[:, 0].std(); Cc = np.cov(o[:, 1:].T)
        ev = np.linalg.eigvalsh(Cc)
        f['sn_luma'] = float(sl)
        f['sn_chroma_ratio'] = float(np.sqrt(np.trace(Cc) / 2) / max(sl, 1e-6))
        f['sn_chroma_angle'] = float(np.degrees(0.5 * np.arctan2(2 * Cc[0, 1], Cc[0, 0] - Cc[1, 1])))
        f['sn_chroma_aniso'] = float((ev[1] - ev[0]) / max(ev.sum(), 1e-9))
    else:
        f['sn_luma'] = f['sn_chroma_ratio'] = f['sn_chroma_angle'] = f['sn_chroma_aniso'] = np.nan
    # Multi-scale sky-noise spectrum: white noise -> fixed ratios; blur suppresses the
    # finest scale first, gain/contrast scale every band equally.
    sc = []
    for s in (1, 2, 4):
        hp = L0 - ndi.uniform_filter(L0, 3) if s == 1 else ndi.uniform_filter(L0, 2 * s + 1) - ndi.uniform_filter(L0, 4 * s + 1)
        r_ = _ring(hp); sc.append(1.4826 * np.median(np.abs(r_ - np.median(r_))) + 1e-6)
    f['ns_fine'] = float(sc[0]); f['ns_mid_fine'] = float(sc[1] / sc[0]); f['ns_coarse_fine'] = float(sc[2] / sc[0])
    # --- quantisation / histogram forensics (whole image, per channel) ---
    for k, c in enumerate('rgb'):
        v = img[..., k].ravel()
        lo, hi = np.percentile(v, [1, 99.5]).astype(int)
        h = np.bincount(v, minlength=256)[lo:hi + 1]
        f[f'empty_bins_{c}'] = float((h == 0).mean()) if hi > lo else 0.0
        f[f'n_unique_{c}'] = float(len(np.unique(v)))
        f[f'frac255_{c}'] = float((v >= 255).mean()); f[f'frac0_{c}'] = float((v == 0).mean())
    f['sat_any'] = float((img >= 250).any(-1).mean())
    f['min_val'] = float(img.min()); f['max_val'] = float(img.max())
    # --- galaxy segmentation (central connected component) ---
    L = a.mean(-1)
    Ls = ndi.gaussian_filter(L, 1.5)
    rs = _ring(Ls)
    med = np.median(rs); mad = 1.4826 * np.median(np.abs(rs - med)) + 1e-3
    m = Ls > med + 4 * mad
    lab_, n = ndi.label(m)
    cy = cx = 128
    if n:
        cen = Ls[96:160, 96:160]
        py, px = np.unravel_index(np.argmax(cen), cen.shape); py += 96; px += 96
        lid = lab_[py, px]
        if lid == 0:
            lid = np.bincount(lab_[112:144, 112:144].ravel(), minlength=n + 1)[1:].argmax() + 1
        gm = lab_ == lid
        gm = ndi.binary_fill_holes(gm)
    else:
        gm = np.zeros_like(m)
    f['seg_fail'] = float(gm.sum() < 30)
    if gm.sum() < 30:
        yy, xx = np.mgrid[:256, :256]; gm = (yy - 128) ** 2 + (xx - 128) ** 2 < 12 ** 2
    f['fg_area'] = float(gm.sum()); f['fg_frac'] = float(gm.mean())
    sub = a - sky  # sky-subtracted
    g = sub[gm]
    Lg = g.mean(1)
    F = np.maximum(g.sum(0), 1e-3)
    f['flux_lum'] = float(np.log(max(Lg.sum(), 1e-3)))
    f['col_rg'] = float(np.log(F[0] / F[1])); f['col_bg'] = float(np.log(F[2] / F[1]))
    order = np.argsort(Lg)
    n_ = len(order)
    core = order[int(0.9 * n_):]; outer = order[:int(0.5 * n_)]
    Fc = np.maximum(g[core].sum(0), 1e-3); Fo = g[outer].sum(0)
    f['core_rg'] = float(np.log(Fc[0] / Fc[1])); f['core_bg'] = float(np.log(Fc[2] / Fc[1]))
    Fo = np.maximum(Fo, 1e-3)
    f['outer_rg'] = float(np.log(Fo[0] / Fo[1])) if Fo.min() > 1 else np.nan
    f['outer_bg'] = float(np.log(Fo[2] / Fo[1])) if Fo.min() > 1 else np.nan
    f['grad_rg'] = f['core_rg'] - f['outer_rg'] if np.isfinite(f['outer_rg']) else np.nan
    f['grad_bg'] = f['core_bg'] - f['outer_bg'] if np.isfinite(f['outer_bg']) else np.nan
    # channel regression slopes over galaxy pixels (sky-subtracted), colour of the linear relation
    G = g[:, 1]
    vg = (G * G).sum() + 1e-6
    f['slope_rg'] = float((g[:, 0] * G).sum() / vg); f['slope_bg'] = float((g[:, 2] * G).sum() / vg)
    # nonlinearity between channels: log-log slope on bright galaxy pixels
    br = (g > 3 * np.maximum(sig, 1)).all(1)
    if br.sum() > 30:
        lg = np.log(g[br])
        x = lg[:, 1] - lg[:, 1].mean()
        f['loglog_rg'] = float((x * (lg[:, 0] - lg[:, 0].mean())).sum() / (x * x).sum())
        f['loglog_bg'] = float((x * (lg[:, 2] - lg[:, 2].mean())).sum() / (x * x).sum())
    else:
        f['loglog_rg'] = f['loglog_bg'] = np.nan
    if len(g) > 10 and g.std(0).min() > 1e-6:
        C = np.corrcoef(g.T); f['pcorr_rg'] = float(C[0, 1]); f['pcorr_bg'] = float(C[1, 2])
    else:
        f['pcorr_rg'] = f['pcorr_bg'] = np.nan
    # intensity / dynamic range
    pk = np.percentile(Lg, 99.5)
    f['peak_lum'] = float(pk); f['peak_snr'] = float(pk / max(sig.mean(), 0.3))
    f['median_fg'] = float(np.median(Lg)); f['fg_contrast'] = float(np.median(Lg) / max(pk, 1e-3))
    f['p50_p99_ratio'] = float((np.percentile(L, 50) - med) / max(np.percentile(L, 99.9) - med, 1e-3))
    f['core_sat_frac'] = float((img[gm] >= 250).any(1).mean())
    # galaxy-pixel HSV / LAB on raw values (includes sky pedestal)
    hg, sg, vg_ = hh[gm], ss[gm], vv[gm]
    f['fg_sat_mean'] = float(sg.mean()); f['fg_hue'] = circ_mean_deg(hg, sg); f['fg_val'] = float(vg_.mean())
    lg_ = lab[gm]
    f['fg_a'] = float(lg_[:, 1].mean()); f['fg_b'] = float(lg_[:, 2].mean()); f['fg_L'] = float(lg_[:, 0].mean())
    # sky-pixel chroma
    hs_, ss_, _ = hsv(ring / 255.)
    f['sky_sat'] = float(ss_.mean())
    # size proxies (light-weighted radius from galaxy centroid)
    yy, xx = np.nonzero(gm)
    w = np.maximum(Lg, 0); ws = w.sum() + 1e-6
    my, mx = (yy * w).sum() / ws, (xx * w).sum() / ws
    rad = np.hypot(yy - my, xx - mx)
    o = np.argsort(rad); cw = np.cumsum(w[o]) / ws
    f['r50'] = float(rad[o][np.searchsorted(cw, 0.5)]); f['r90'] = float(rad[o][min(np.searchsorted(cw, 0.9), len(o) - 1)])
    f['centroid_off'] = float(np.hypot(my - 128, mx - 128))
    return f

def work(args):
    path, i0, i1 = args
    X = np.load(path, mmap_mode='r')
    return [feats(np.asarray(X[i])) for i in range(i0, i1)]

def run(split, ids, procs):
    path = ROOT / f'outputs/cache/{split}_u8.npy'
    X = np.load(path, mmap_mode='r'); assert len(X) == len(ids)
    # verify the cache against the original PNGs on a fixed sample
    rng = np.random.default_rng(0)
    for i in rng.choice(len(ids), 8, replace=False):
        assert np.array_equal(np.asarray(Image.open(ROOT / f'data/{split}/{ids[i]}.png').convert('RGB')), X[i]), ids[i]
    chunks = [(path, s, min(s + 64, len(ids))) for s in range(0, len(ids), 64)]
    t = time.perf_counter()
    with Pool(procs) as p:
        rows = [r for part in p.map(work, chunks) for r in part]
    df = pd.DataFrame(rows); df.insert(0, 'id', ids)
    df.to_csv(OUT / f'features_{split}.csv', index=False)
    print(split, df.shape, f'{time.perf_counter() - t:.1f}s', flush=True)
    return time.perf_counter() - t

if __name__ == '__main__':
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    tr = pd.read_csv(ROOT / 'data/train.csv').id.tolist()
    te = pd.read_csv(ROOT / 'data/sample_submission.csv').id.tolist()
    t1 = run('train', tr, procs); t2 = run('test', te, procs)
    json.dump(dict(train_seconds=t1, test_seconds=t2, processes=procs), open(OUT / 'features_timing.json', 'w'))
