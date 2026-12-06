"""HP GTX 1050 job (Astra 6.2 high #7, experiment 1 pilot, 2026-12-02): HP6 recipe at 252 px, seed 42, strict folds 1-4.
Same recipe as production HP6 (src/hp_independent_v3_hp6.py / wave5 six_block): official DINOv2 ViT-B/14, last 6 of 12 blocks
trainable, frozen final norm, CLS -> LayerNorm(no affine) -> Dropout .1 -> Linear; FP32, micro-batch 16 x accumulation 2,
AdamW wd .01 (blocks 3e-5, head 1e-3), 2 warmup epochs + cosine, 20 epochs, clip 1.0, random C4 training views, C4 probability mean.
Only change: whole 256 px image bicubic-resized to 252 (18x18 patch grid) instead of 224, computed on the fly (no prefix cache).
The matched control is production HP6 seed 42 (same seed, FP32, 224 px). Fallback for Kaggle k20 (TPU queue). Thermal governor:
unchanged 90 C hard limit. Development rows only (fold 0 absent), no test images, no upload."""
import json, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hp_foundation import ROOT, MEAN, STD, sha
from hp_runtime_safety import ThermalGovernor
SIZE, SEED = 252, (int(sys.argv[1]) if len(sys.argv) > 1 else 42)
OUT = ROOT / "outputs/runs/hp/hp252_pilot_20261202"; OUT.mkdir(parents=True, exist_ok=True)
K = ROOT / "outputs/runs/hp/kaggle_d2arms_20261130"; WP = ROOT / "outputs/runs/hp/vendor/dinov2_vitb14_pretrain.pth"
WSHA = "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"
GOV = ThermalGovernor(heartbeat=OUT / "heartbeat.json"); DEV = torch.device("cuda")
sys.path.insert(0, str(ROOT / "outputs/runs/hp/vendor/dinov2")); from dinov2.hub import backbones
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
    d = pd.read_csv(K / "bundle/strict_development.csv" if (K / "bundle").exists() else ROOT / "inputs/strict_development.csv"); assert len(d) == 2104 and set(d.fold) == {1, 2, 3, 4}
    assert sha(WP) == WSHA; sd = torch.load(WP, map_location="cpu", weights_only=True)
    X = np.empty((len(d), 3, SIZE, SIZE), np.float32)
    for i, id_ in enumerate(d.id):
        with Image.open(ROOT / "data/train" / f"{id_}.png") as im: a = np.asarray(im.convert("RGB"))
        assert a.shape == (256, 256, 3)
        x = np.asarray(Image.fromarray(a).resize((SIZE, SIZE), Image.Resampling.BICUBIC), np.float32) / 255; X[i] = ((x - MEAN) / STD).transpose(2, 0, 1)
    for f in (1, 2, 3, 4):
        o = OUT / f"hp252x_s{SEED}"; o.mkdir(exist_ok=True)
        if (o / f"fold{f}.csv").exists(): continue
        tr, va = np.flatnonzero(d.fold.ne(f)), np.flatnonzero(d.fold.eq(f)); assert set(d.group.iloc[tr]).isdisjoint(d.group.iloc[va])
        y = d.label.to_numpy()[tr].astype(np.int64)
        torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); np.random.seed(SEED); rng = np.random.default_rng(SEED)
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
        json.dump(dict(arm="hp252x", seed=SEED, fold=f, size=SIZE, history=hist, weight_sha256=WSHA, source_sha256=sha(Path(__file__)), gpu=torch.cuda.get_device_name(),
                       torch=torch.__version__, thermal=GOV.summary()), open(o / f"fold{f}.json", "w"), indent=1, default=str)
        (o / f"fold{f}.csv.tmp").replace(o / f"fold{f}.csv"); print("DONE fold", f, flush=True); del net, opt; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
