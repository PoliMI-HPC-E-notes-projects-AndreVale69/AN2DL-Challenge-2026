"""Wave 8 shared inputs and normalisers. Development only: strict folds 1-4, fold 0 locked, no test images.

Reused unchanged (imported): Wave5 strict manifest / raw 256px uint8 cache / wave4 N0 clean cache / transforms,
Wave6 HP6 strict seed-42 OOF loader and metric helpers. New: normalisers N1, N2, sky/galaxy-only blur.

Normalisers (all: per-channel sky = border-ring median [gf.sky_and_noise, ring 16 px]; then asinh(./3); 2x2 box):
  N0  denominator = 1.4826 * MAD of the 16-px border ring (original X58; blur shrinks it -> image inflated).
  N1  denominator = N0 sigma * sqrt(k_hat), log k_hat = HGB(rho1_c, rho2_c, c) from the sky-residual texture,
      calibrated label-free on the TRAINING folds only (synthetic blur grid) -- ~an2dl_imgform/x58_deployable_fix.py.
  N2  denominator = white-equivalent LOW-FREQUENCY noise: 8 x MAD-sigma of differences between adjacent 8x8 block
      means in the same ring (differences cancel smooth sky gradients). A blur of sigma<=1 px barely changes
      noise power at >=8 px scales, so N2 is approximately blur-invariant without any learned correction.
"""
from pathlib import Path
import sys, os, json, time, hashlib, datetime, math, subprocess
O = Path(__file__).resolve().parents[1]; X = O.parent; ROOT = X.parents[2]
W4 = X / 'wave4'; W5 = X / 'wave5_overnight_robustness_20261126'; W6 = X / 'wave6_morphology_recovery_20261127'; W7 = X / 'wave7_low_dose_robustness_20261127'
sys.path.insert(0, str(W6 / 'src'))
import w6_common as w6  # noqa: E402
from w6_common import wc, wb, np, pd, torch, train, gf, T, C, PC, PERMS, extra_metrics, members, strict, sha, j, dump, metric  # noqa
from scipy import ndimage as ndi  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

PROT = j(O / 'configs/protocol.json') if (O / 'configs/protocol.json').exists() else None
CACHE = O / 'cache'; CACHE.mkdir(exist_ok=True)
CAL_GRID = [0.0, 0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5]   # identical to imgform deployable fix


def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()


def finish(z):  # z: HxWx3 float32 in noise units
    return gf.asinh_stretch(z, 3.).reshape(128, 2, 128, 2, 3).mean((1, 3)).transpose(2, 0, 1).astype(np.float32)


def sky_sigma0(r):
    x = r.astype(np.float32); return x, [gf.sky_and_noise(x[..., c], None) for c in range(3)]


def sigma_lf(xc, B=8):
    """White-equivalent low-frequency noise sigma from adjacent BxB block-mean differences in the 16-px ring."""
    n = xc.shape[0] // B; bm = xc.reshape(n, B, n, B).mean((1, 3)); rows = [0, 1, n - 2, n - 1]
    d = np.concatenate([np.diff(bm[rows, :], axis=1).ravel(), np.diff(bm[:, rows], axis=0).ravel()])
    return max(float(B * 1.4826 * np.median(np.abs(d)) / np.sqrt(2)), 0.5)


def denominators(r, norm, kmodel=None):
    x, sn = sky_sigma0(r)
    if norm == 'N0':
        s = [sn[c][1] for c in range(3)]
    elif norm == 'N2':
        s = [sigma_lf(x[..., c]) for c in range(3)]
    elif norm == 'N1':
        t = tex(r); k = khat(kmodel, t); s = [sn[c][1] * float(np.sqrt(k[c])) for c in range(3)]
    else:
        raise ValueError(norm)
    return x, [sn[c][0] for c in range(3)], s


def normalise(r, norm, kmodel=None):
    r = np.asarray(r); assert r.shape == (256, 256, 3) and r.dtype == np.uint8
    if norm == 'N0':
        return wc.normalized(r)          # bit-identical to the Wave4/5 cache path
    x, sky, s = denominators(r, norm, kmodel)
    return finish(np.stack([(x[..., c] - sky[c]) / s[c] for c in range(3)], -1))


# ---- N1 texture model (functions copied from ~/an2dl_imgform/x58_deployable_fix.py, team-internal, unchanged) ----
def tex(r):
    """per-channel (rho1, rho2, border-MAD sigma) of uint8 image r."""
    f = r.astype(np.float32); lum = f.mean(2)
    b = np.concatenate([lum[:16].ravel(), lum[-16:].ravel(), lum[:, :16].ravel(), lum[:, -16:].ravel()])
    sky = np.median(b); sg = 1.4826 * np.median(np.abs(np.diff(lum[:16], axis=1))) / np.sqrt(2) + 1e-3
    valid = ~ndi.binary_dilation(ndi.gaussian_filter(lum, 2) > sky + 1.5 * sg, iterations=6)
    valid &= ~ndi.binary_dilation(r.max(2) >= 254, iterations=3)
    out = []
    for c in range(3):
        res = f[..., c] - ndi.uniform_filter(f[..., c], 15)
        rr = []
        for dy, dx in ((0, 1), (1, 0), (0, 2), (2, 0)):
            a = res[:256 - dy, :256 - dx]; bb = res[dy:, dx:]; m = valid[:256 - dy, :256 - dx] & valid[dy:, dx:]
            a, bb = a[m] - a[m].mean(), bb[m] - bb[m].mean(); rr.append((a * bb).mean() / np.sqrt((a * a).mean() * (bb * bb).mean()))
        out.append((0.5 * (rr[0] + rr[1]), 0.5 * (rr[2] + rr[3]), gf.sky_and_noise(f[..., c], None)[1]))
    return out


def gblur(r, s):
    return r if s == 0 else np.clip(np.rint(ndi.gaussian_filter(r.astype(np.float32), (s, s, 0))), 0, 255).astype(np.uint8)


def calib_rows(r, rid):
    rng = np.random.default_rng(wc.seed_of(rid, "calib")); s = float(rng.choice(CAL_GRID[1:])) if rng.random() < .85 else 0.0
    t0 = tex(r); t1 = tex(gblur(r, s))
    return [(t1[c][0], t1[c][1], c, np.log(t0[c][2] ** 2 / t1[c][2] ** 2)) for c in range(3)]


def khat(model, t):
    X_ = np.array([[t[c][0], t[c][1], c] for c in range(3)]); return np.clip(np.exp(model.predict(X_)), 1.0, None)


def kmodel_for(fold, pool=None):
    """Label-free calibration on the strict TRAINING folds of `fold` only; cached by fold."""
    import pickle
    p = CACHE / f'kmodel_fold{fold}.pkl'
    if p.exists():
        return pickle.loads(p.read_bytes())
    raw, _, ix = wc.prepare(); tr, _ = members(fold); ci = ix.get_indexer(tr.id)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as pl:
        cr = np.array([x for rr in pl.map(lambda q: calib_rows(np.asarray(raw[q[0]]), q[1]), zip(ci, tr.id)) for x in rr])
    mk = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(cr[:, :3], cr[:, 3])
    p.write_bytes(pickle.dumps(mk)); dump(CACHE / f'kmodel_fold{fold}.json', dict(rows=len(cr), train_r2=float(mk.score(cr[:, :3], cr[:, 3])),
         calibration_ids_sha256=hashlib.sha256('\n'.join(tr.id).encode()).hexdigest(), utc=now()))
    return mk


# ---- corruptions (raw uint8 domain). Existing Wave5 transforms reused; sky/galaxy-only blur as in imgform ----
def src_mask(r):
    lum = r.astype(np.float32).mean(2)
    b = np.concatenate([lum[:16].ravel(), lum[-16:].ravel(), lum[:, :16].ravel(), lum[:, -16:].ravel()])
    sky = np.median(b); sig = 1.4826 * np.median(np.abs(np.diff(lum[:16], axis=1))) / np.sqrt(2) + 1e-3
    m = ndi.binary_dilation(ndi.gaussian_filter(lum, 2) > sky + 1.5 * sig, iterations=4)
    return np.clip(ndi.gaussian_filter(m.astype(np.float32), 2), 0, 1)[..., None]


def u8(x): return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def transform(r, rid, cond):
    r = np.asarray(r)
    if cond.startswith('skyblur_') or cond.startswith('galblur_'):
        s = float(cond.split('_')[1]); f = r.astype(np.float32); bl = ndi.gaussian_filter(f, (s, s, 0)); m = src_mask(r)
        return u8(m * f + (1 - m) * bl) if cond.startswith('sky') else u8(m * bl + (1 - m) * f)
    return wc.transform(r, rid, cond)


BENCH = ['identity', 'blur_0.7', 'blur_1.0', 'blur_1.5', 'skyblur_0.7', 'galblur_0.7', 'mixture_A', 'noise_8', 'gain_0.6', 'gain_1.5',
         'grayscale', *[f'perm_{p}' for p in PERMS], 'rotation90', 'rotation180', 'rotation270']
SNAP_BENCH = ['identity', 'blur_0.7', 'skyblur_0.7', 'mixture_A']


def rendered(norm, fold, cond):
    """Benchmark inputs for the held-out fold, rendered once per (normaliser, fold, condition) and cached on disk."""
    p = CACHE / f'bench_{norm}_fold{fold}_{cond}.npy'
    if p.exists():
        return np.load(p, mmap_mode='r')
    raw, clean, ix = wc.prepare(); _, va = members(fold); vi = ix.get_indexer(va.id); assert vi.min() >= 0
    km = kmodel_for(fold) if norm == 'N1' else None
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(int(os.environ.get('W8_THREADS', 4))) as pl:
        x = np.stack(list(pl.map(lambda q: normalise(transform(raw[q[0]], q[1], cond), norm, km), zip(vi, va.id))))
    if norm == 'N0' and cond == 'identity':
        assert np.array_equal(x, clean[vi]), 'N0 render differs from wave4 cache'
    tmp = p.with_suffix(f'.{os.getpid()}.partial.npy'); np.save(tmp, x); tmp.rename(p); return np.load(p, mmap_mode='r')  # deterministic content; pid tmp avoids writer races


def train_cache(norm, fold=None):
    """Training/eval inputs (all 2104 strict dev images, clean). N0 = verified Wave4 cache; N1 per fold."""
    raw, clean, ix = wc.prepare()
    if norm == 'N0':
        return clean, ix
    p = CACHE / (f'train_N1_fold{fold}.npy' if norm == 'N1' else 'train_N2.npy')
    if not p.exists():
        km = kmodel_for(fold) if norm == 'N1' else None
        a = strict(); tmp = p.with_suffix('.partial.npy'); x = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float32, shape=(len(a), 3, 128, 128))
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(int(os.environ.get('W8_THREADS', 4))) as pl:
            for i, z in enumerate(pl.map(lambda k: normalise(raw[k], norm, km), range(len(a)))):
                x[i] = z
        x.flush(); del x; tmp.rename(p); dump(p.with_suffix('.json'), dict(sha256=sha(p), norm=norm, fold=fold, membership_sha256=sha(W4 / 'strict_manifest.csv'), source_sha256=sha(Path(__file__)), utc=now()))
    m = j(p.with_suffix('.json')); assert m['sha256'] == sha(p)
    return np.load(p, mmap_mode='r'), ix


def resource():
    s = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,temperature.gpu', '--format=csv,noheader,nounits'], text=True).strip()
    u, m, t = map(int, s.split(',')); import shutil
    return dict(utc=now(), gpu_util=u, gpu_mib=m, gpu_temp=t, free_gib=shutil.disk_usage(O).free / 2 ** 30, load=os.getloadavg()[0],
                mem_available_gib=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))) / 2 ** 20)
