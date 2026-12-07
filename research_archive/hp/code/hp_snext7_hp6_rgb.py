"""S-next-7 HP6 member: RGB-permutation-corrected HP6 test probabilities (user authorised 2026-11-30 "Ok go").

The frozen S-next-6 RGB posterior (Dell, final_selective_rgb_20261129/posterior_scan.npz) flags 4,522 test images
(p>=0.80, non-identity order). For those, HP6 is soft-marginalised over the posterior:
    p = sum_c post[c] * HP6(permute(observed, inverse(ORDERS[c])))   (4 rotation views, mean softmax)
restricted to orders with post>=0.01 (renormalised) to save compute. All other images keep the archived HP6
final probabilities. OOF validation of this policy (Dell, validate_hp6_rgb.py): clean +0.0008, mean over the
5 permutations +0.0185 wF1 in the HP6/D2 blend. Reproduction check: the identity order on 32 unselected images
must match the archived HP6 probabilities. Thermal governor active (90 C limit unchanged). No upload.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hp_independent_v3_hp6 as V
from hp_foundation import ROOT, MEAN, STD, sha
from hp_wave2 import DEVICE
from hp_runtime_safety import ThermalGovernor

OUT = ROOT / "outputs/runs/hp/snext7_hp6_rgb_20261130"; SRC = OUT / "from_dell"
ORDERS = ("RGB", "RBG", "GRB", "GBR", "BRG", "BGR")
GOV = ThermalGovernor(heartbeat=OUT / "heartbeat.json")


def permute(a, order): return a[..., ["RGB".index(c) for c in order]]
def inverse(order): return "".join("RGB"[order.index(c)] for c in "RGB")


def tensor(a):
    x = np.asarray(Image.fromarray(a).resize((224, 224), Image.Resampling.BICUBIC), np.float32) / 255
    return torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1).copy())


def main():
    torch.set_num_threads(4)
    with np.load(SRC / "final_selective_rgb_20261129_posterior_scan.npz", allow_pickle=False) as z:
        ids, post = z["id"].astype(str), z["posterior"]
    assert sha(SRC / "final_selective_rgb_20261129_posterior_scan.npz").startswith("ea4358ef16be6423")
    sel = (post.max(1) >= .8) & (post.argmax(1) != 0); assert sel.sum() == 4522
    base = pd.read_csv(V.R / "inference/probabilities.csv"); assert base.id.tolist() == ids.tolist()
    P = base[V.PC].to_numpy(np.float64)
    ck = torch.load(V.R / "training/final.pt", map_location="cpu", weights_only=True); assert ck["epoch"] == 20
    net, _ = V.new(); net.restore(ck["state"]); net.eval(); net.to(DEVICE)

    def hp6(arrs):
        x = torch.stack([tensor(a) for a in arrs]).to(DEVICE)
        with torch.inference_mode():
            lg = np.stack([net.images(torch.rot90(x, v, (-2, -1))).float().cpu().numpy() for v in range(4)], 1)
        GOV.step()
        return V.aggregate(lg, "prob")

    def load(i):
        with Image.open(ROOT / "data/test" / f"{i}.png") as im: return np.asarray(im.convert("RGB"))

    # reproduction check on 32 unselected images
    chk = np.flatnonzero(~sel)[:32]; GOV.cool()
    err = float(np.abs(hp6([load(i) for i in ids[chk]]) - P[chk]).max()); print("REPRO max abs", err, flush=True)
    assert err < 1e-4, f"HP6 reproduction failed {err}"
    cache = OUT / "batches"; cache.mkdir(parents=True, exist_ok=True)
    idx = np.flatnonzero(sel); Q = P.copy(); t = time.time()
    for j in range(0, len(idx), 16):
        ii = idx[j:j + 16]; f = cache / f"{j:05}.npy"
        if f.exists():
            v = np.load(f)
        else:
            if j % 320 == 0: GOV.cool()
            raw = [load(i) for i in ids[ii]]; v = np.zeros((len(ii), 10))
            for c, o in enumerate(ORDERS):
                w = post[ii, c] * (post[ii, c] >= .01)
                k = np.flatnonzero(w > 0)
                if len(k): v[k] += w[k, None] * hp6([permute(raw[q], inverse(o)) for q in k])
            v /= v.sum(1, keepdims=True); np.save(f, v)
        Q[ii] = v
        if j % 320 == 0: print("HP6RGB", j + len(ii), len(idx), f"{time.time()-t:.0f}s", flush=True)
    assert np.isfinite(Q).all() and np.allclose(Q.sum(1), 1, atol=1e-5) and np.array_equal(Q[~sel], P[~sel])
    pd.DataFrame(Q, columns=V.PC).assign(id=ids)[["id", *V.PC]].to_csv(OUT / "hp6_rgb_probabilities.csv", index=False)
    json.dump(dict(selected=int(sel.sum()), repro_max_abs=err, posterior_sha256=sha(SRC / "final_selective_rgb_20261129_posterior_scan.npz"),
                   checkpoint_sha256=sha(V.R / "training/final.pt"), seconds=time.time() - t, thermal=GOV.summary()),
              open(OUT / "provenance.json", "w"), indent=1, default=str)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
