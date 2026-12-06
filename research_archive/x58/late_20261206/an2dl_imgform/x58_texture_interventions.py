"""Causal decomposition of blur damage on the frozen X58 Shared-C4 seed-43 strict baselines.

Inference only, each fold's checkpoint scores only its own held-out strict fold (OOF).
Conditions (sigma = 0.7, the test-like blur):
  identity        reproduction check
  blur            full Gaussian blur (= X58 benchmark 'blur_0.7')
  blur_oraclenorm full blur but SNR normalisation uses the noise of the *unblurred* image
                  -> removes the normalisation-inflation pathway
  skyblur         blur only outside a feathered source mask (galaxy pixels unchanged)
  skyblur_oraclenorm
  galblur_oraclenorm blur only the galaxy, sky texture untouched, oracle normalisation
                  -> pure morphological information loss
  blur_renoise    full blur + fresh white noise restoring each channel's sky sigma
                  (deployable: needs no oracle)
  renoise         identity + the same fresh noise (control for the extra noise)
"""
import sys, os, json, time
sys.path.insert(0, "/home/andre/AN2DL-X58/outputs/runs/x58/wave5_overnight_robustness_20261126/src")
from common import *  # members, prepare, T, train, model, torch, np, pd, gf, verify_baseline, C, PC
from scipy import ndimage as ndi
from sklearn.metrics import f1_score

SIG = 0.7
OUT = Path("/home/andre/an2dl_imgform/x58_texture"); OUT.mkdir(exist_ok=True)
torch.set_num_threads(int(os.environ.get("NT", 8)))


def sky_noise(r):
    return [gf.sky_and_noise(r[..., c].astype(np.float32), None) for c in range(3)]


def norm_with(r, sn):
    x = r.astype(np.float32); out = np.empty_like(x)
    for c in range(3):
        out[..., c] = (x[..., c] - sn[c][0]) / sn[c][1]
    return gf.asinh_stretch(out, 3.).reshape(128, 2, 128, 2, 3).mean((1, 3)).transpose(2, 0, 1).astype(np.float32)


def src_mask(r):
    lum = r.astype(np.float32).mean(2)
    b = np.concatenate([lum[:16].ravel(), lum[-16:].ravel(), lum[:, :16].ravel(), lum[:, -16:].ravel()])
    sky = np.median(b); sig = 1.4826 * np.median(np.abs(np.diff(lum[:16], axis=1))) / np.sqrt(2) + 1e-3
    m = ndi.binary_dilation(ndi.gaussian_filter(lum, 2) > sky + 1.5 * sig, iterations=4)
    return np.clip(ndi.gaussian_filter(m.astype(np.float32), 2), 0, 1)[..., None]


def u8(x): return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def conditions(r, rid):
    r = np.asarray(r); f = r.astype(np.float32)
    bl = ndi.gaussian_filter(f, (SIG, SIG, 0)); m = src_mask(r)
    sn0 = sky_noise(r)
    out = {"identity": norm_with(r, sn0)}
    b8 = u8(bl); out["blur"] = normalized(b8); out["blur_oraclenorm"] = norm_with(b8, sn0)
    sb = u8(m * f + (1 - m) * bl); out["skyblur"] = normalized(sb); out["skyblur_oraclenorm"] = norm_with(sb, sn0)
    gb = u8(m * bl + (1 - m) * f); out["galblur_oraclenorm"] = norm_with(gb, sn0)
    snb = sky_noise(b8)
    add = np.array([np.sqrt(max(sn0[c][1] ** 2 - snb[c][1] ** 2, 0)) for c in range(3)], np.float32)
    rng = np.random.default_rng(seed_of(rid, "renoise"))
    z = rng.normal(0, 1, f.shape).astype(np.float32) * add
    out["blur_renoise"] = normalized(u8(bl + z)); out["renoise"] = normalized(u8(f + z))
    return out


if __name__ == "__main__":
    raw, clean, ix = prepare(); dev = torch.device("cpu"); rows = []
    for fold in (1, 2, 3, 4):
        d, meta = verify_baseline(fold); _, va = members(fold)
        net = model("baseline"); ck = torch.load(d / "last.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"]); net.eval()
        idx = ix.get_indexer(va.id); t = time.time()
        with ThreadPoolExecutor(8) as pool:
            rendered = list(pool.map(lambda p: conditions(raw[p[0]], p[1]), zip(idx, va.id)))
        names = list(rendered[0])
        ref = pd.read_csv(d / "ordinary.csv").set_index("id").loc[va.id][PC].to_numpy()
        for nm in names:
            x = np.stack([r[nm] for r in rendered])
            p, _ = train.predict(net, x, dev, 32, False)
            if nm == "identity":
                print("fold", fold, "identity max|dp| vs archived", float(np.abs(p - ref).max()), flush=True)
            q = va[C].copy(); q[PC] = p; q["cond"] = nm; rows.append(q)
        print("fold", fold, "done", round(time.time() - t, 1), "s", flush=True)
    allp = pd.concat(rows, ignore_index=True); allp.to_csv(OUT / "x58_seed43_strict_oof_conditions.csv", index=False)
    for nm, g in allp.groupby("cond", sort=False):
        pr = g[PC].to_numpy().argmax(1)
        print(f"{nm:22s} wF1 {f1_score(g.label, pr, average='weighted'):.4f}")
