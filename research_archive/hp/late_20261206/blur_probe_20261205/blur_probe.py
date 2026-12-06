"""Blur probe (2026-12-05, inference only, strict folds 1-4, fold 0 untouched).
Question: test images flagged as blurred (X58 khat>1.6, ~24% of test) get a different predicted class mix
(more class 3, fewer 5/6/1, same drift for every ensemble member). Is that drift a model error caused by blur,
or a genuine class difference of that test subgroup?
Method: apply Gaussian blur (sigma grid) to labelled development images, re-predict them with the HP6 fold models
(seed 43; each model only sees its own held-out fold), compare with the stored unblurred view logits.
Also computes a sky-noise ACF statistic on test and blurred dev images to match the blur strength to the test."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from scipy.ndimage import gaussian_filter
SRC = Path.home()/"AN2DL-HP-foundation/src"; sys.path.insert(0, str(SRC))
from hp_wave5_train import new, SPECS
from hp_wave5_audit import load_strict
from hp_foundation import MEAN, STD, ROOT
from hp_wave2 import DEVICE, prefix
OUT = Path(__file__).resolve().parent; W5 = Path.home()/"AN2DL-HP-foundation/outputs/runs/hp/wave5"
SIGMAS = (0.5, 0.8, 1.2); torch.set_num_threads(4)

def raw(split, id):
    with Image.open(ROOT/f"data/{split}"/f"{id}.png") as im: return np.asarray(im.convert("RGB"), dtype=np.float32)
def blur(a, s): return a if s == 0 else np.clip(np.rint(gaussian_filter(a, (s, s, 0), mode="reflect")), 0, 255)
def tensor(a):
    im = Image.fromarray(a.astype(np.uint8)).resize((224, 224), Image.Resampling.BICUBIC)
    x = np.asarray(im, dtype=np.float32) / 255; return torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1).copy())
def acf(a):
    """sky-noise lag-1 / lag-2 autocorrelation on a 24-px border ring, stars masked; mean over channels and axes"""
    r1, r2 = [], []
    m = np.zeros(a.shape[:2], bool); m[:24] = m[-24:] = True; m[:, :24] = m[:, -24:] = True
    for c in range(3):
        x = a[..., c]; res = x - gaussian_filter(x, 6)
        sm = gaussian_filter(x, 1.5); med = np.median(x[m]); mad = np.median(np.abs(x[m] - med)) + 1e-6
        mk = m & (sm < med + 3 * 1.4826 * mad)
        for ax in (0, 1):
            for lag, store in ((1, r1), (2, r2)):
                a0 = np.take(res, range(0, 256 - lag), axis=ax); a1 = np.take(res, range(lag, 256), axis=ax)
                k = np.take(mk, range(0, 256 - lag), axis=ax) & np.take(mk, range(lag, 256), axis=ax)
                u, v = a0[k] - a0[k].mean(), a1[k] - a1[k].mean(); store.append((u * v).mean() / (u.std() * v.std() + 1e-9))
    return np.mean(r1), np.mean(r2)

def calibrate(d):
    S = Path("/tmp/claude-1000/s/595351790101/scratchpad")
    kh = pd.read_csv(S/"x58/test_khat.csv").dropna(); rng = np.random.default_rng(0)
    rows = []
    for g, ids in (("test kh<1.35", kh[kh.khat < 1.35].id), ("test kh 1.6-2.2", kh[(kh.khat > 1.6) & (kh.khat <= 2.2)].id), ("test kh>2.2", kh[kh.khat > 2.2].id)):
        v = np.array([acf(raw("test", i)) for i in rng.choice(ids.to_numpy(), 150, replace=False)]); rows.append((g, *np.median(v, 0)))
    dev = rng.choice(d.id.to_numpy(), 150, replace=False)
    for s in (0, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2):
        v = np.array([acf(blur(raw("train", i), s)) for i in dev]); rows.append((f"dev blur {s}", *np.median(v, 0)))
    for g, a, b in rows: print(f"  {g:18s} median rho1 {a:.3f} rho2 {b:+.3f}", flush=True)
    return rows

def run():
    d = load_strict()
    cal = calibrate(d)
    net, _ = new(SPECS["six_block"]); net.eval()
    res = {}
    for fold in (1, 2, 3, 4):
        ck = torch.load(W5/f"train_s43/six_block/fold{fold}/final.pt", map_location="cpu", weights_only=True)
        assert ck["config"]["fold"] == fold and ck["config"]["seed"] == 43
        net.restore(ck["state"])
        va = np.flatnonzero(d.fold.eq(fold).to_numpy()); ids = d.id.iloc[va].to_numpy(dtype=str)
        stored = np.load(W5/f"train_s43/six_block/fold{fold}/view_logits.npz"); assert (stored["ids"] == ids).all()
        out = {"ids": ids, "label": d.label.iloc[va].to_numpy(), "s0": stored["logits"]}
        t0 = time.time()
        for s in (0,) + SIGMAS:
            L = []
            with torch.inference_mode():
                for j in range(0, len(va), 16):
                    xb = torch.stack([tensor(blur(raw("train", i), s)) for i in ids[j:j + 16]])
                    views = []
                    for v in range(4):
                        z = prefix(net.model, torch.rot90(xb, v, (-2, -1)).to(DEVICE), 6)
                        views.append(net(z).float().cpu())
                    L.append(torch.stack(views, 1).numpy())
            out[f"s{s}" if s else "s0_recomputed"] = np.concatenate(L)
            if s == 0:
                dl = np.abs(out["s0_recomputed"] - out["s0"]).max(); print(f"fold {fold} repro max|dlogit| {dl:.4f}", flush=True); assert dl < 0.05
            print(f"fold {fold} sigma {s} done {time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(OUT/f"fold{fold}.npz", **out)

if __name__ == "__main__":
    run()
