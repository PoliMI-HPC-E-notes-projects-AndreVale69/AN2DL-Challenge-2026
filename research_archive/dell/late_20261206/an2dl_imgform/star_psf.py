"""Label-blind PSF measurement: FWHM (pixels) of compact, unsaturated, isolated point sources.

If the noise-ACF modes are resampling regimes, stars (same physical PSF, ~1.1-1.3 arcsec in
DECaLS-like data) must appear wider in pixels when the cutout was upsampled.
"""
import sys, os, numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from multiprocessing import Pool
ROOT, SPLIT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
yy, xx = np.mgrid[-6:7, -6:7]


def measure(path):
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32); lum = img.mean(2)
    border = np.concatenate([lum[:16].ravel(), lum[-16:].ravel(), lum[:, :16].ravel(), lum[:, -16:].ravel()])
    sky = np.median(border); sig = 1.4826 * np.median(np.abs(border - sky)) + 1e-3
    sat = img.max(2) >= 250
    mx = ndi.maximum_filter(lum, 9) == lum
    cand = np.argwhere(mx & (lum > sky + 6 * sig) & ~ndi.binary_dilation(sat, iterations=4))
    fw = []
    for y, x in cand:
        if not (10 <= y < 246 and 10 <= x < 246) or np.hypot(y - 128, x - 128) < 40:
            continue
        s = lum[y - 6:y + 7, x - 6:x + 7] - sky
        pk = s[6, 6]
        if (s > 0.5 * pk).sum() > 60:       # extended: not a star
            continue
        # isolation: annulus at r 5-6 should be faint
        r = np.hypot(yy, xx)
        if np.median(s[(r >= 5) & (r <= 6)]) > 0.08 * pk:
            continue
        w = np.clip(s, 0, None) * (r <= 4)
        t = w.sum()
        cy, cx = (w * yy).sum() / t, (w * xx).sum() / t
        m2 = (w * ((yy - cy) ** 2 + (xx - cx) ** 2)).sum() / t / 2.0   # per-axis variance (truncated)
        # half-max area estimate (less biased by truncation)
        hm = (s > 0.5 * pk).sum()
        fw.append((2 * np.sqrt(hm / np.pi), 2.355 * np.sqrt(m2), pk / sig))
    rec = {"id": os.path.basename(path)[:-4], "n_star": len(fw)}
    if fw:
        a = np.array(fw); rec.update(fwhm_hm=float(np.median(a[:, 0])), fwhm_mom=float(np.median(a[:, 1])), star_snr=float(np.median(a[:, 2])))
    return rec


if __name__ == "__main__":
    d = os.path.join(ROOT, SPLIT); files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".png"))
    with Pool(int(os.environ.get("NPROC", 14))) as p: rows = p.map(measure, files, chunksize=32)
    pd.DataFrame(rows).to_csv(OUT, index=False); print("wrote", OUT, len(rows))
