"""Dell Intel XPU job (2026-12-03, HP6 seed bag): HP6 recipe at the production 224 px, seed from argv, strict folds 1-4.
Same recipe as production HP6 (src/hp_independent_v3_hp6.py / wave5 six_block): official DINOv2 ViT-B/14, last 6 of 12 blocks
trainable, frozen final norm, CLS -> LayerNorm(no affine) -> Dropout .1 -> Linear; FP32, micro-batch 16 x accumulation 2,
AdamW wd .01 (blocks 3e-5, head 1e-3), 2 warmup epochs + cosine, 20 epochs, clip 1.0, random C4 training views, C4 probability mean.
Same 224 px preprocessing as production, computed on the fly (no prefix cache); Intel XPU FP32 instead of CUDA.
Thermal governor reads every hwmon/drm sensor: >= 90 C suspends work until <= 80 C (unchanged 90 C hard limit); proportional sleeps from 80 C, full pause at >= 86 C until <= 80 C; epochs start < 82 C. Development rows only (fold 0 absent), no test images, no upload."""
import json, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
import glob, hashlib
ROOT = Path(__file__).resolve().parent; MEAN = np.array([.485, .456, .406], np.float32); STD = np.array([.229, .224, .225], np.float32)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


class ThermalGovernor:
    def __init__(self, heartbeat): self.hb = heartbeat; self.maxseen = 0; self.hard = 0; self.n = 0

    def temp(self):
        v = []
        for f in glob.glob("/sys/class/hwmon/hwmon*/temp*_input") + glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/temp*_input"):
            try:
                t = int(open(f).read()) / 1000
                if 0 < t < 150: v.append(t)
            except (OSError, ValueError): pass
        assert v, "THERMAL_STOP: no temperature sensor readable"
        t = max(v); self.maxseen = max(self.maxseen, t); return t

    def _wait(self, below):
        t0 = time.time()
        while self.temp() > below:
            assert time.time() - t0 < 1800, "THERMAL_STOP: cannot cool in 30 min"; time.sleep(5)

    def step(self):
        self.n += 1; t = self.temp()
        if t >= 90:
            self.hard += 1; print("THERMAL hard limit", t, flush=True); assert self.hard <= 3, "THERMAL_STOP: repeated hard-limit events"; self._wait(80)
        elif t >= 86: self.soft = getattr(self, "soft", 0) + 1; self._wait(80)  # full pause well below the 90 C limit
        elif t >= 80: time.sleep((t - 79) * .15)  # proportional duty-cycle keeps the package around 80-85 C
        json.dump(dict(at=time.time(), temp=t, max=self.maxseen, hard=self.hard), open(self.hb, "w"))

    def cool(self): self._wait(82)

    def summary(self): return dict(governor_max_seen_c=self.maxseen, governor_hard_events=self.hard, governor_soft_pauses=getattr(self, "soft", 0))
SIZE, SEED = 224, (int(sys.argv[1]) if len(sys.argv) > 1 else 42)
OUT = ROOT / "out"; OUT.mkdir(parents=True, exist_ok=True)
WP = ROOT / "vendor/dinov2_vitb14_pretrain.pth"
WSHA = "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"
GOV = ThermalGovernor(heartbeat=OUT / "heartbeat.json"); DEV = torch.device("xpu")
sys.path.insert(0, str(ROOT / "vendor/dinov2")); from dinov2.hub import backbones
PC = [f"p{i}" for i in range(10)]


class Net(nn.Module):
    def __init__(self, sd):
        super().__init__(); m = backbones.dinov2_vitb14(pretrained=False); m.load_state_dict(sd, strict=True)
        assert len(m.blocks) == 12 and m.embed_dim == 768
        m.requires_grad_(False)
        for b in m.blocks[-6:]: b.requires_grad_(True)
        self.m = m; self.head = nn.Sequential(nn.LayerNorm(768, elementwise_affine=False), nn.Dropout(.1), nn.Linear(768, 10))

    def train(self, mode=True):
        super().train(mode); self.m.eval()
        for b in self.m.blocks[-6:]: b.train(mode)
        return self

    def forward(self, x):
        with torch.no_grad():
            z = self.m.prepare_tokens_with_masks(x)
            for b in self.m.blocks[:-6]: z = b(z)
        for b in self.m.blocks[-6:]: z = b(z)
        return self.head(self.m.norm(z)[:, 0])


def main():
    torch.set_num_threads(6)  # less CPU package heat (iGPU shares the package)
    d = pd.read_csv(ROOT / "inputs/strict_development.csv"); assert len(d) == 2104 and set(d.fold) == {1, 2, 3, 4}
    assert sha(WP) == WSHA; sd = torch.load(WP, map_location="cpu", weights_only=True)
    X = np.empty((len(d), 3, SIZE, SIZE), np.float32)
    for i, id_ in enumerate(d.id):
        with Image.open(ROOT / "data/train" / f"{id_}.png") as im: a = np.asarray(im.convert("RGB"))
        assert a.shape == (256, 256, 3)
        x = np.asarray(Image.fromarray(a).resize((SIZE, SIZE), Image.Resampling.BICUBIC), np.float32) / 255; X[i] = ((x - MEAN) / STD).transpose(2, 0, 1)
    for f in (1, 2, 3, 4):
        o = OUT / f"hp6x_s{SEED}"; o.mkdir(exist_ok=True)
        if (o / f"test_fold{f}.npy").exists(): continue
        tr, va = np.flatnonzero(d.fold.ne(f)), np.flatnonzero(d.fold.eq(f)); assert set(d.group.iloc[tr]).isdisjoint(d.group.iloc[va])
        y = d.label.to_numpy()[tr].astype(np.int64)
        torch.manual_seed(SEED); torch.xpu.manual_seed_all(SEED); np.random.seed(SEED); rng = np.random.default_rng(SEED)
        net = Net(sd).to(DEV); blocks = [p for b in net.m.blocks[-6:] for p in b.parameters()]; params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([dict(params=blocks, lr=3e-5), dict(params=list(net.head.parameters()), lr=1e-3)], weight_decay=.01)
        upd = math.ceil(len(y) / 32); warm, total = 2 * upd, 20 * upd
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else .5 * (1 + math.cos(math.pi * min(1, (s - warm) / max(1, total - warm)))))
        hist = []
        for ep in range(20):
            GOV.cool(); net.train(); t0 = time.time(); ls = 0.; order = rng.permutation(len(y))
            for j in range(0, len(y), 32):
                idx = order[j:j + 32]; rots = rng.integers(0, 4, len(idx)); opt.zero_grad(set_to_none=True)
                for k in range(0, len(idx), 16):
                    ii, rr = idx[k:k + 16], rots[k:k + 16]
                    xb = torch.from_numpy(np.ascontiguousarray(np.stack([np.rot90(X[tr[i]], int(r), (-2, -1)) for i, r in zip(ii, rr)]))).to(DEV)
                    loss = F.cross_entropy(net(xb), torch.from_numpy(y[ii]).to(DEV), reduction="sum") / len(idx)
                    assert torch.isfinite(loss); loss.backward(); ls += loss.item() * len(idx); GOV.step()
                nn.utils.clip_grad_norm_(params, 1.); opt.step(); sched.step()
            hist.append(dict(epoch=ep + 1, loss=ls / len(y), seconds=time.time() - t0)); print("TRAIN", f, hist[-1], flush=True)
        net.eval(); P = np.zeros((len(va), 10)); GOV.cool()
        with torch.inference_mode():
            for j in range(0, len(va), 32):
                xb = torch.from_numpy(X[va[j:j + 32]]).to(DEV)
                for r in range(4): P[j:j + len(xb)] += F.softmax(net(torch.rot90(xb, r, (-2, -1))), 1).cpu().numpy() / 4
                GOV.step()
        assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-4)
        pr = d.iloc[va][["id", "label", "fold", "group"]].copy(); pr[PC] = P; pr.to_csv(o / f"fold{f}.csv.tmp", index=False)
        json.dump(dict(arm="hp6x", seed=SEED, fold=f, size=SIZE, history=hist, weight_sha256=WSHA, source_sha256=sha(Path(__file__)), gpu=torch.xpu.get_device_name(),
                       torch=torch.__version__, thermal=GOV.summary()), open(o / f"fold{f}.json", "w"), indent=1, default=str)
        (o / f"fold{f}.csv.tmp").replace(o / f"fold{f}.csv"); print("DONE fold", f, flush=True)
        # Deployable fold-ensemble: this fold model predicts all 14,736 test images (channel order corrected with the frozen
        # posterior argmax, as X58 hp_x58_hp6_fold_test.py / Kaggle k16), C4 probability mean. Prediction only; no test labels exist.
        ro = pd.read_csv(ROOT / "inputs/test_rgb_order.csv"); assert len(ro) == 14736 and (ro.order != "RGB").sum() == 4522
        T = np.zeros((len(ro), 10), np.float32); GOV.cool()
        with torch.inference_mode():
            for j in range(0, len(ro), 32):
                xs = []
                for id_, od in zip(ro.id[j:j + 32], ro.order[j:j + 32]):
                    with Image.open(ROOT / "data/test" / f"{id_}.png") as im: a = np.asarray(im.convert("RGB"))
                    if od != "RGB": a = a[..., ["RGB".index(c) for c in "".join("RGB"[od.index(c)] for c in "RGB")]]
                    x = np.asarray(Image.fromarray(a).resize((SIZE, SIZE), Image.Resampling.BICUBIC), np.float32) / 255; xs.append(((x - MEAN) / STD).transpose(2, 0, 1))
                xb = torch.from_numpy(np.stack(xs)).to(DEV)
                for r in range(4): T[j:j + len(xs)] += F.softmax(net(torch.rot90(xb, r, (-2, -1))), 1).cpu().numpy() / 4
                GOV.step()
        assert np.isfinite(T).all() and np.allclose(T.sum(1), 1, atol=1e-4)
        np.save(o / f"test_fold{f}.tmp.npy", T); (o / f"test_fold{f}.tmp.npy").replace(o / f"test_fold{f}.npy"); ro[["id"]].to_csv(OUT / "test_ids.csv", index=False); print("TEST fold", f, flush=True); del net, opt; torch.xpu.empty_cache()


if __name__ == "__main__":
    from torch.nn.attention import sdpa_kernel, SDPBackend
    with sdpa_kernel(SDPBackend.MATH): main()  # XPU fused SDPA fails ("could not create a primitive"); math path is numerically equivalent
