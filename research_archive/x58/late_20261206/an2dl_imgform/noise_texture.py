"""Label-blind image-formation measurements: sky-noise autocorrelation and galaxy extent.

Hypothesis: SPAGHETTI images were cut out with a galaxy-dependent pixel scale and
resampled to 256 px. Resampling leaves a fingerprint in the *sky noise*: upsampled
images have spatially correlated noise, downsampled/native ones are nearly white.
If so, the noise ACF encodes the native pixel scale, i.e. how much the galaxy was
magnified -- information about physical angular size that the classifier never sees
explicitly and that blur augmentation / test blur would overwrite.

Per image and channel we record sky level, robust noise, normalised ACF of the
sky residual at lags 1..4 and a fine/mid band power ratio; plus galaxy extent.
No labels are read here.
"""
import sys, os, numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from multiprocessing import Pool

ROOT = sys.argv[1]; SPLIT = sys.argv[2]; OUT = sys.argv[3]
LAGS = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (0, 3), (3, 0), (0, 4), (4, 0)]


def acf(res, valid, dy, dx):
    a = res[: res.shape[0] - dy, : res.shape[1] - dx]
    b = res[dy:, dx:]
    m = valid[: valid.shape[0] - dy, : valid.shape[1] - dx] & valid[dy:, dx:]
    if m.sum() < 500:
        return np.nan
    a, b = a[m], b[m]
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean()))


def measure(path):
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    lum = img.mean(2)
    border = np.concatenate([lum[:16].ravel(), lum[-16:].ravel(), lum[:, :16].ravel(), lum[:, -16:].ravel()])
    sky = np.median(border)
    # robust noise from first differences in the border (white-noise equivalent)
    sig = 1.4826 * np.median(np.abs(np.diff(lum[:16], axis=1))) / np.sqrt(2) + 1e-3
    sm = ndi.gaussian_filter(lum, 2)
    src = sm > sky + 3 * sig / 2.0          # smoothed noise ~ sig/(2*sqrt(pi)*2)
    src = ndi.binary_dilation(src, iterations=6)
    valid = ~src
    sat = (img.max(2) >= 254)
    valid &= ~ndi.binary_dilation(sat, iterations=3)
    rec = {"id": os.path.basename(path)[:-4], "sky": sky, "sig_diff": sig, "sky_frac": valid.mean()}
    for ci, cn in enumerate("RGB"):
        ch = img[..., ci]
        res = ch - ndi.uniform_filter(ch, 15)  # remove smooth background only
        v = res[valid]
        rec[f"noise_{cn}"] = 1.4826 * np.median(np.abs(v - np.median(v))) if v.size else np.nan
        for dy, dx in LAGS:
            rec[f"acf{cn}_{dy}{dx}"] = acf(res, valid, dy, dx)
    # band power on the luminance sky residual (FFT of masked field, crude)
    res = lum - ndi.uniform_filter(lum, 15)
    f = np.where(valid, res, 0.0)
    P = np.abs(np.fft.fftshift(np.fft.fft2(f))) ** 2
    yy, xx = np.indices(P.shape); r = np.hypot(yy - 128, xx - 128) / 128.0
    fine = P[(r > 0.6) & (r < 0.95)].mean(); mid = P[(r > 0.2) & (r < 0.4)].mean()
    rec["fine_mid"] = float(fine / (mid + 1e-9))
    # galaxy extent: connected component nearest centre
    lab, n = ndi.label(sm > sky + 3 * sig / 2.0)
    if n:
        cy = cx = 128
        d = ndi.distance_transform_edt(lab == 0, return_indices=True)[1]
        k = lab[d[0][cy, cx], d[1][cy, cx]]
        comp = lab == k
        w = np.clip(lum - sky, 0, None) * comp
        tot = w.sum()
        ys, xs = np.nonzero(comp)
        my = (w.sum(1) @ np.arange(256)) / max(tot, 1e-6); mx = (w.sum(0) @ np.arange(256)) / max(tot, 1e-6)
        rr = np.hypot(yy - my, xx - mx)[comp]; ww = w[comp]
        o = np.argsort(rr); c = np.cumsum(ww[o]) / max(ww.sum(), 1e-6)
        rec.update(area=int(comp.sum()), r50=float(rr[o][np.searchsorted(c, .5)]),
                   r90=float(rr[o][min(np.searchsorted(c, .9), len(o) - 1)]),
                   cen_off=float(np.hypot(my - 128, mx - 128)), flux=float(tot))
    return rec


if __name__ == "__main__":
    files = sorted(os.path.join(ROOT, SPLIT, f) for f in os.listdir(os.path.join(ROOT, SPLIT)) if f.endswith(".png"))
    with Pool(int(os.environ.get("NPROC", 8))) as p:
        rows = p.map(measure, files, chunksize=32)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("wrote", OUT, len(rows))
