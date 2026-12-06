"""Deployable, label-free blur compensation for noise-normalised CNNs (X58), cross-fitted by fold.

Calibration (no labels): blur strict-development images of the *other three* folds with
sigma in a grid, measure per channel the sky-residual lag-1/lag-2 ACF and the border-MAD noise
(the X58 normaliser's own estimator); learn k = sigma_noise_before^2 / sigma_noise_after^2 from
(rho1, rho2). Unblurred images map to k ~ 1 automatically.
Deployment per image: k_hat from its own texture.
  V1 knorm   : normalise by sigma_meas * sqrt(k_hat)  (pixels unchanged)
  V2 krenoise: add white noise of variance sigma_meas^2 (k_hat - 1), then the ordinary pipeline
Evaluated OOF on the frozen X58 seed-43 strict baselines.
"""
import sys, os, time
sys.path.insert(0, "/home/andre/AN2DL-X58/outputs/runs/x58/wave5_overnight_robustness_20261126/src")
from common import *
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import f1_score
torch.set_num_threads(int(os.environ.get("NT", 5)))
FOLDS = [int(f) for f in os.environ.get("FOLDS", "1,2,3,4").split(",")]
OUT = Path("/home/andre/an2dl_imgform/x58_fix"); OUT.mkdir(exist_ok=True)
GRID = [0.0, 0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5]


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


def blur(r, s): return r if s == 0 else np.clip(np.rint(ndi.gaussian_filter(r.astype(np.float32), (s, s, 0))), 0, 255).astype(np.uint8)


def calib_rows(r, rid):
    rng = np.random.default_rng(seed_of(rid, "calib")); s = float(rng.choice(GRID[1:])) if rng.random() < .85 else 0.0
    t0 = tex(r); t1 = tex(blur(r, s)); rows = []
    for c in range(3):
        rows.append((t1[c][0], t1[c][1], c, np.log(t0[c][2] ** 2 / t1[c][2] ** 2)))
    return rows


def norm_sig(r, sig):
    x = r.astype(np.float32); out = np.empty_like(x)
    for c in range(3):
        sky, _ = gf.sky_and_noise(x[..., c], None); out[..., c] = (x[..., c] - sky) / sig[c]
    return gf.asinh_stretch(out, 3.).reshape(128, 2, 128, 2, 3).mean((1, 3)).transpose(2, 0, 1).astype(np.float32)


def render(r, rid, model_k):
    out = {}
    for s in (0.0, 0.7, 1.0):
        b = blur(np.asarray(r), s); t = tex(b)
        X = np.array([[t[c][0], t[c][1], c] for c in range(3)])
        k = np.clip(np.exp(model_k.predict(X)), 1.0, None)
        sig = np.array([t[c][2] for c in range(3)])
        tag = f"s{s}"
        if s > 0: out[tag] = normalized(b)
        out[tag + "_knorm"] = norm_sig(b, sig * np.sqrt(k))
        z = np.random.default_rng(seed_of(rid, "krenoise" + tag)).normal(0, 1, b.shape).astype(np.float32) * (sig * np.sqrt(k - 1))
        out[tag + "_krenoise"] = normalized(np.clip(np.rint(b.astype(np.float32) + z), 0, 255).astype(np.uint8))
        out[tag + "_khat"] = k
    return out


if __name__ == "__main__":
    raw, clean, ix = prepare(); a = strict(); dev = torch.device("cpu"); rows = []
    for fold in FOLDS:
        t = time.time()
        cal = a[a.fold.ne(fold)]; ci = ix.get_indexer(cal.id)
        with ThreadPoolExecutor(6) as pool:
            cr = [x for rr in pool.map(lambda p: calib_rows(np.asarray(raw[p[0]]), p[1]), zip(ci, cal.id)) for x in rr]
        cr = np.array(cr); mk = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(cr[:, :3], cr[:, 3])
        print("fold", fold, "calibration rows", len(cr), "train R2 %.3f" % mk.score(cr[:, :3], cr[:, 3]), round(time.time() - t), "s", flush=True)
        d, meta = verify_baseline(fold); _, va = members(fold)
        net = model("baseline"); ck = torch.load(d / "last.pt", map_location="cpu", weights_only=False); net.load_state_dict(ck["model"]); net.eval()
        vi = ix.get_indexer(va.id)
        with ThreadPoolExecutor(6) as pool:
            R = list(pool.map(lambda p: render(raw[p[0]], p[1], mk), zip(vi, va.id)))
        kh = pd.DataFrame({tag: [np.mean(r[tag + "_khat"]) for r in R] for tag in ("s0.0", "s0.7", "s1.0")}, index=va.id)
        kh.to_csv(OUT / f"khat_fold{fold}.csv"); print("fold", fold, "median k_hat", kh.median().round(3).to_dict(), flush=True)
        for nm in [k for k in R[0] if not k.endswith("_khat")]:
            p, _ = train.predict(net, np.stack([r[nm] for r in R]), dev, 32, False)
            q = va[C].copy(); q[PC] = p; q["cond"] = nm; rows.append(q)
        print("fold", fold, "done", round(time.time() - t), "s", flush=True)
    allp = pd.concat(rows, ignore_index=True); allp.to_csv(OUT / f"x58_fix_folds{''.join(map(str, FOLDS))}.csv", index=False)
    for nm, g in allp.groupby("cond", sort=False):
        print(f"{nm:16s} wF1 {f1_score(g.label, g[PC].to_numpy().argmax(1), average='weighted'):.4f}", flush=True)
