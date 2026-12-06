"""Test inference for k11 log-polar ConvNeXt-T fold models (DMS dms/dmc, LP-aux lpa/lpc), 2026-12-06.
Exactly the OOF predictor of dms_train.py / dell_lpaux.py: k11_view -> ImageNet norm -> 8 views (v 0..7) -> mean softmax, autocast.
Test channel order corrected with the frozen test_rgb_order.csv (same load() as k21dell/dell_k21final.py). Training-only heads
(dense / aux) are dropped. No test labels, no fitting. Output: <run_dir>/test_fold{f}.npy (float32, rows in test_rgb_order.csv order).
Usage: test_infer_lp.py RUN_DIR [RUN_DIR ...]   env: LPT_BUNDLE LPT_TEST LPT_RO [LPT_CACHE]
"""
import os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dms_train import k11_view

BUNDLE = Path(os.environ["LPT_BUNDLE"]); TEST = Path(os.environ["LPT_TEST"]); RO = pd.read_csv(os.environ["LPT_RO"])
assert len(RO) == 14736 and (RO.order != "RGB").sum() == 4522, "rgb order"
CACHE = Path(os.environ.get("LPT_CACHE", Path.home() / "an2dl_dms/test_k11.npy"))


def load(i, order):
    with Image.open(TEST / f"{i}.png") as im: a = np.asarray(im.convert("RGB"))
    assert a.shape == (256, 256, 3)
    return a if order == "RGB" else a[..., ["RGB".index(c) for c in "".join("RGB"[order.index(c)] for c in "RGB")]]


def view(args): return k11_view(load(*args))


def main():
    if torch.xpu.is_available(): DEV = torch.device("xpu"); AC = dict(device_type="xpu", dtype=torch.bfloat16)
    elif torch.cuda.is_available(): DEV = torch.device("cuda"); AC = dict(device_type="cuda", dtype=torch.float16)
    else: DEV = torch.device("cpu"); AC = dict(device_type="cpu", dtype=torch.bfloat16)
    if not CACHE.exists():
        with Pool(int(os.environ.get("LPT_PROCS", "8"))) as p: X = np.stack(p.map(view, list(zip(RO.id, RO.order)), chunksize=32))
        np.save(str(CACHE) + ".tmp.npy", X); os.replace(str(CACHE) + ".tmp.npy", CACHE)
    X = np.load(CACHE, mmap_mode="r"); assert X.shape == (14736, 224, 224, 3)
    sys.path.insert(0, str(BUNDLE)); from hp_convnext import ConvNeXtTiny
    MEAN = torch.tensor((0.485, 0.456, 0.406), device=DEV)[None, :, None, None]; STD = torch.tensor((0.229, 0.224, 0.225), device=DEV)[None, :, None, None]

    class Net(nn.Module):
        def __init__(self):
            super().__init__(); b = ConvNeXtTiny((3, 3, 9, 3), (96, 192, 384, 768))
            self.stem, self.stages, self.head_norm = b.stem, b.stages, b.head.norm
            self.head = nn.Sequential(nn.Linear(b.num_features, 256), nn.GELU(), nn.Dropout(.3), nn.Linear(256, 10))

        def forward(self, x):
            x = self.stages[3](self.stages[2](self.stages[1](self.stages[0](self.stem(x)))))
            return self.head(self.head_norm(x.mean((2, 3), keepdim=True)).flatten(1))

    def d4(x, v): sh, fl = (v % 4) * 56, v >= 4; x = torch.roll(x, sh, 3); return torch.flip(x, (3,)) if fl else x
    for rd in map(Path, sys.argv[1:]):
        for f in (1, 2, 3, 4):
            o = rd / f"test_fold{f}.npy"
            if o.exists(): continue
            sd = torch.load(rd / f"fold{f}_model.pt", map_location="cpu"); net = Net()
            miss, unexp = net.load_state_dict(sd, strict=False)
            assert not miss and all(k.split(".")[0] in ("dense", "aux") for k in unexp), (miss, unexp)
            net.to(DEV).eval(); P = np.zeros((14736, 10), np.float64); t0 = time.time()
            with torch.inference_mode(), torch.autocast(**AC):
                for j in range(0, 14736, 64):
                    x = torch.from_numpy(np.ascontiguousarray(X[j:j + 64])).to(DEV).permute(0, 3, 1, 2).float().div_(255); x = (x - MEAN) / STD
                    for v in range(8): P[j:j + len(x)] += F.softmax(net(d4(x, v)).float(), 1).cpu().numpy() / 8
            assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-3)
            np.save(str(o) + ".tmp.npy", P.astype(np.float32)); os.replace(str(o) + ".tmp.npy", o)
            print("TEST", rd.name, f, round(time.time() - t0), "s", flush=True)
            del net
    pd.DataFrame({"id": RO.id}).to_csv(Path(sys.argv[1]).parent / "test_ids.csv", index=False)


if __name__ == "__main__":
    main()
