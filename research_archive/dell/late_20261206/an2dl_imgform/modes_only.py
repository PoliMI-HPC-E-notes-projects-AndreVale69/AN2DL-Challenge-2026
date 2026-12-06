"""Same sky-noise lag-1 ACF / mode assignment as X58 ~/an2dl_imgform/noise_texture.py (label-blind)."""
import sys, os, numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from multiprocessing import Pool
ROOT = sys.argv[1]


def acf(res, valid, dy, dx):
    a = res[: res.shape[0] - dy, : res.shape[1] - dx]; b = res[dy:, dx:]
    m = valid[: valid.shape[0] - dy, : valid.shape[1] - dx] & valid[dy:, dx:]
    if m.sum() < 500: return np.nan
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean()))


def measure(path):
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32); lum = img.mean(2)
    border = np.concatenate([lum[:16].ravel(), lum[-16:].ravel(), lum[:, :16].ravel(), lum[:, -16:].ravel()])
    sky = np.median(border); sig = 1.4826 * np.median(np.abs(np.diff(lum[:16], axis=1))) / np.sqrt(2) + 1e-3
    valid = ~ndi.binary_dilation(ndi.gaussian_filter(lum, 2) > sky + 3 * sig / 2.0, iterations=6)
    valid &= ~ndi.binary_dilation(img.max(2) >= 254, iterations=3)
    v = []
    for ci in range(3):
        res = img[..., ci] - ndi.uniform_filter(img[..., ci], 15)
        v += [acf(res, valid, 0, 1), acf(res, valid, 1, 0)]
    return os.path.basename(path)[:-4], float(np.nanmean(v))


if __name__ == "__main__":
    d = os.path.join(ROOT, "train"); files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".png"))
    with Pool(12) as p: rows = p.map(measure, files, chunksize=32)
    df = pd.DataFrame(rows, columns=["id", "acf1"])
    df["mode"] = np.where(df.acf1 < 0.235, "A", np.where(df.acf1 < 0.415, "B", "C"))
    df.to_csv(os.path.expanduser("~/an2dl_imgform/train_modes.csv"), index=False); print(df["mode"].value_counts())
