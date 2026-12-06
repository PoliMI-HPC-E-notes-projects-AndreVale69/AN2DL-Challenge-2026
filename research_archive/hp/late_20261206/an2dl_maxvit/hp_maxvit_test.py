"""MaxViT-T fold models -> test probabilities (2026-12-06). Same prep (bicubic 224, ImageNet norm) and C4 TTA fp16 as hp_maxvit.predict.
Test channel order corrected with the frozen test_rgb_order.csv (sha 6bf43dae..., load() as k21). Parity check on 64 OOF fold-1 rows.
Output: out/mxv_s42/test_fold{f}.npy (rows in test_rgb_order.csv order) + out/test_ids.csv"""
import os, time
import numpy as np, pandas as pd, torch, torchvision
from PIL import Image
from torch import nn
from torch.nn import functional as F
W = os.path.expanduser("~/an2dl_maxvit"); OUT = W + "/out"; dev = torch.device("cuda")
TEST = os.path.expanduser("~/AN2DL-Challenge-2026/data/test"); TRN = os.path.expanduser("~/AN2DL-Challenge-2026/data/train")
RO = pd.read_csv(os.path.expanduser("~/AN2DL-HP-foundation/outputs/runs/hp/kaggle_d2arms_20261130/bundle7/test_rgb_order.csv"))
assert len(RO) == 14736 and (RO.order != "RGB").sum() == 4522
MEAN = np.array([.485, .456, .406], np.float32); STD = np.array([.229, .224, .225], np.float32); PC = [f"p{i}" for i in range(10)]


def prep(path, order="RGB"):
    with Image.open(path) as im: im = im.convert("RGB")
    if order != "RGB":
        a = np.asarray(im); im = Image.fromarray(np.ascontiguousarray(a[..., ["RGB".index(c) for c in "".join("RGB"[order.index(c)] for c in "RGB")]]))
    return np.asarray(im.resize((224, 224), Image.Resampling.BICUBIC))  # uint8; normalised per batch (identical arithmetic)


def norm(a): return torch.from_numpy(((a.astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2).copy())


def predict(net, xs):
    P = np.zeros((len(xs), 10))
    with torch.no_grad():
        for j in range(0, len(xs), 32):
            xb = norm(np.stack(xs[j:j + 32])).to(dev); acc = 0
            for r in range(4):
                with torch.autocast("cuda", torch.float16): lg = net(torch.rot90(xb, r, (-2, -1)))
                acc = acc + F.softmax(lg.float(), 1) / 4
            P[j:j + len(xb)] = acc.cpu().numpy()
    assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-4); return P


TX = [prep(f"{TEST}/{i}.png", o) for i, o in zip(RO.id, RO.order)]
for f in (1, 2, 3, 4):
    o = f"{OUT}/mxv_s42/test_fold{f}.npy"
    if os.path.exists(o): continue
    m = torchvision.models.maxvit_t(weights=None); m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 10)
    m.load_state_dict(torch.load(f"{OUT}/mxv_s42/fold{f}.pt", map_location="cpu"), strict=True); m.to(dev).eval(); t0 = time.time()
    if f == 1:
        va = pd.read_csv(f"{OUT}/mxv_s42/fold1.csv").head(64)
        print("PARITY max abs", float(np.abs(predict(m, [prep(f"{TRN}/{i}.png") for i in va.id]) - va[PC].to_numpy()).max()), flush=True)
    P = predict(m, TX); np.save(o + ".tmp.npy", P.astype(np.float32)); os.replace(o + ".tmp.npy", o)
    print("TEST mxv", f, round(time.time() - t0), flush=True); del m; torch.cuda.empty_cache()
pd.DataFrame({"id": RO.id}).to_csv(f"{OUT}/test_ids.csv", index=False)
