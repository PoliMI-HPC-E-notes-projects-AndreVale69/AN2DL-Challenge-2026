"""[sig: SigLIP 2 Base/16 in the `ctl` slot of 13b, Dell XPU, 2026-12-05]  Predeclared before any result.
Hypothesis: an older vision-language encoder (CLIP B/32) was right on 59 strict-OOF galaxies that 13b misses (17 missed by every
member) but was too weak overall (wF1 .776). SigLIP 2 B/16 (Apache-2.0, general-purpose, 14x14 patch grid at 224 px) may keep
part of that complementary signal while resolving finer structure. Test: replace the 17.5% `ctl` (DINOv2 HP6-recipe) component.

Matched to Dell `ctl` (~/an2dl_overnight_20261203/k21dell/dell_k21.py, arm ctl) in everything except the backbone:
  same strict_development.csv (2,104 images, folds 1-4, fold 0 never read), same seed -> same permutation/rotation rng draws,
  AdamW wd .01, batch 32, 20 epochs, 2 warmup epochs + cosine, clip 1.0, XPU bf16 autocast (FP32 loss/softmax), random C4 views,
  C4 TTA, CE, trainable last 6 of 12 blocks at lr 3e-5, new head LayerNorm(no affine)->Dropout .1->Linear(768,10) at lr 1e-3,
  same thermal governor.
Backbone-specific (predeclared): checkpoint-native preprocessing (bilinear 224, mean=std=0.5); pooled feature = pretrained MAP
attention-pooling head after post_layernorm (SigLIP has no CLS token), trained together with post_layernorm at the block lr 3e-5
(they sit above the trained blocks; freezing them would leave the pooled feature fixed to the image-text objective).
Weights: official google/siglip2-base-patch16-224 model.safetensors, sha256 below; dependency-free port in siglip_vit.py,
parity vs transformers 4.57.1 SiglipVisionModel max abs 2.9e-6 (check_parity.py).
Outputs: out/sig_s{seed}/fold{f}.csv (strict OOF probs, columns as ctl) + fold{f}.json + trainable-weight fold{f}.pt for later
test inference only if the gate passes. No test-set training; no Kaggle submission from this script.
"""
import glob, hashlib, json, math, os, sys, time
T0 = time.time()
import torch as _t; _t.set_num_threads(int(os.environ.get("SIG_THREADS", "4")))
W = os.path.expanduser("~/an2dl_siglip"); OUT = os.environ.get("SIG_OUT", W + "/out"); sys.path.insert(0, W)
SMOKE = bool(os.environ.get("SIG_SMOKE"))
JOBS = [("sig", 42, f) for f in (1, 2, 3, 4)]
if os.environ.get("SIG_JOBS"): JOBS = [(j.split(":")[0], int(j.split(":")[1]), int(j.split(":")[2])) for j in os.environ["SIG_JOBS"].split(",")]
WSHA = "612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b"
STOPC = float(os.environ.get("K21_STOP_C", "115"))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


class ThermalGovernor:  # identical logic to dell_k21.py (90 C pause, 80 C throttle)
    def __init__(self, heartbeat): self.hb = heartbeat; self.maxseen = 0; self.hard = 0; self.n = 0; self.soft = 0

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
        assert t < STOPC, f"THERMAL_STOP: {t} C >= {STOPC} C"
        if t >= 90: self.hard += 1; print("THERMAL hard limit (pause)", t, flush=True); self._wait(80)
        elif t >= 86: self.soft += 1; self._wait(80)
        elif t >= 80: time.sleep((t - 79) * .15)
        if self.n % 10 == 0: json.dump(dict(at=time.time(), temp=t, max=self.maxseen, hard=self.hard, soft=self.soft), open(self.hb, "w"))

    def cool(self): self._wait(82)

    def summary(self): return dict(governor_max_seen_c=self.maxseen, governor_hard_events=self.hard, governor_soft_pauses=self.soft)


def main():
    import numpy as np, pandas as pd, torch
    from PIL import Image
    from torch import nn
    from torch.nn import functional as F
    from siglip_vit import SiglipVision, load_vision_state
    GOV = ThermalGovernor(OUT + "/heartbeat.json")
    dev = torch.device("xpu") if torch.xpu.is_available() else torch.device("cpu")
    AC = dict(device_type=dev.type, dtype=torch.bfloat16)
    if dev.type == "xpu":  # same workaround as dell_k21.py: grad-free fused bf16 SDPA fails on this XPU stack -> math backend
        from torch.nn.attention import sdpa_kernel, SDPBackend
        _sdpa = F.scaled_dot_product_attention
        def _sdpa_xpu(*a, **k):
            if torch.is_grad_enabled(): return _sdpa(*a, **k)
            with sdpa_kernel(SDPBackend.MATH): return _sdpa(*a, **k)
        F.scaled_dot_product_attention = _sdpa_xpu
    WP = f"{W}/vendor/model.safetensors"
    if not SMOKE: assert sha(WP) == WSHA, "weight digest"
    SD = load_vision_state(WP)
    d = pd.read_csv(os.path.expanduser("~/hp6dell/inputs/strict_development.csv"))
    assert len(d) == 2104 and d.group.nunique() == 2097 and set(d.fold) == {1, 2, 3, 4}, "strict population"
    IMG = os.path.expanduser("~/hp6dell/data/train")
    if SMOKE: d = d.groupby("fold").head(12).reset_index(drop=True)
    PC = [f"p{i}" for i in range(10)]
    RAW = {i: np.asarray(Image.open(f"{IMG}/{i}.png").convert("RGB")) for i in d.id}; assert all(a.shape == (256, 256, 3) for a in RAW.values())

    def prep(a):  # checkpoint-native: bilinear 224, (x/255 - .5)/.5 ; verified identical to SiglipImageProcessor
        x = np.asarray(Image.fromarray(a).resize((224, 224), Image.Resampling.BILINEAR), np.float32) / 255
        return ((x - .5) / .5).transpose(2, 0, 1)

    class Net(nn.Module):
        def __init__(self):
            super().__init__(); m = SiglipVision(); m.load_state_dict(SD, strict=True)
            m.requires_grad_(False)
            for b in m.encoder.layers[-6:]: b.requires_grad_(True)
            m.post_layernorm.requires_grad_(True); m.head.requires_grad_(True)
            self.m = m; self.cls = nn.Sequential(nn.LayerNorm(768, elementwise_affine=False), nn.Dropout(.1), nn.Linear(768, 10))

        def forward(self, x):
            with torch.no_grad(): z = self.m.tokens(x, 6)
            return self.cls(self.m.finish(z, 6))

    def train(ids, y, seed, epochs):
        torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
        if dev.type == "xpu": torch.xpu.manual_seed_all(seed)
        net = Net().to(dev)
        bb = [p for b in net.m.encoder.layers[-6:] for p in b.parameters()] + list(net.m.post_layernorm.parameters()) + list(net.m.head.parameters())
        gs = [dict(params=bb, lr=3e-5), dict(params=list(net.cls.parameters()), lr=1e-3)]; params = bb + gs[1]["params"]
        assert {id(p) for p in params} == {id(p) for p in net.parameters() if p.requires_grad} and len(set(map(id, params))) == len(params)
        opt = torch.optim.AdamW(gs, weight_decay=.01)
        bs = 8 if SMOKE else 32; upd = math.ceil(len(y) / bs); warm = 2 * upd; total = epochs * upd
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else .5 * (1 + math.cos(math.pi * min(1, (s - warm) / max(1, total - warm)))))
        hist = []; XT = torch.from_numpy(np.stack([prep(RAW[i]) for i in ids])).to(dev)
        for ep in range(epochs):
            net.train(); net.m.eval()  # frozen part has no dropout/BN; keep train() only on the new head (dropout)
            t0 = time.time(); lsum = torch.zeros((), device=dev); order = rng.permutation(len(y))
            for j in range(0, len(y), bs):
                idx = order[j:j + bs]; n = len(idx); rots = rng.integers(0, 4, n)
                xb = torch.stack([torch.rot90(XT[int(i)], int(r), (-2, -1)) for i, r in zip(idx, rots)]); yb = y[idx]; wb = np.ones(n, np.float32)
                if n < bs: xb = torch.cat([xb, torch.zeros((bs - n,) + tuple(xb.shape[1:]), device=dev)]); yb = np.concatenate([yb, np.zeros(bs - n, np.int64)]); wb = np.concatenate([wb, np.zeros(bs - n, np.float32)])
                yb, wb = torch.from_numpy(yb).to(dev), torch.from_numpy(wb).to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(**AC): logits = net(xb)
                loss = (F.cross_entropy(logits.float(), yb, reduction="none") * wb).sum() / n
                loss.backward(); nn.utils.clip_grad_norm_(params, 1.); opt.step(); sched.step(); lsum = lsum + loss.detach() * n
                GOV.step(); time.sleep(min(3.0, max(0.0, GOV.temp() - 77) * 0.3))
            lv = float(lsum.cpu()) / len(y); assert math.isfinite(lv), "nonfinite loss"
            GOV.cool(); hist.append(dict(epoch=ep + 1, loss=lv, seconds=time.time() - t0)); print("EPOCH", seed, ep + 1, round(lv, 4), round(hist[-1]["seconds"]), flush=True)
        del XT; net.eval(); return net, hist

    def predict(net, arrays):
        bs = 64; P = np.zeros((len(arrays), 10))
        with torch.no_grad():
            for j in range(0, len(arrays), bs):
                xb = torch.from_numpy(np.stack([prep(a) for a in arrays[j:j + bs]])).to(dev); acc = 0
                for r in range(4):
                    with torch.autocast(**AC): lg = net(torch.rot90(xb, r, (-2, -1)))
                    acc = acc + F.softmax(lg.float(), 1) / 4
                P[j:j + len(xb)] = acc.cpu().numpy()
        assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-4); return P

    # TEST MODE (2026-12-06): fold-model ensemble on the 14,736 test images, frozen RGB order (load() as k21dell/dell_k21final.py), C4 TTA as OOF
    TEST = os.path.expanduser("~/hp6dell/data/test"); RO = pd.read_csv(os.path.expanduser("~/hp6dell/inputs/test_rgb_order.csv"))
    assert len(RO) == 14736 and (RO.order != "RGB").sum() == 4522, "rgb order"
    def load(path, order="RGB"):
        with Image.open(path) as im: a = np.asarray(im.convert("RGB"))
        return a if order == "RGB" else a[..., ["RGB".index(c) for c in "".join("RGB"[order.index(c)] for c in "RGB")]]
    TA = [load(f"{TEST}/{i}.png", o) for i, o in zip(RO.id, RO.order)]
    for seed in (42,):
        out = f"{OUT}/sig_s{seed}"
        for f in (1, 2, 3, 4):
            o = f"{out}/test_fold{f}.npy"
            if os.path.exists(o): continue
            if f == 1:  # parity on 64 OOF rows
                pass
            net = Net(); miss, unexp = net.load_state_dict(torch.load(f"{out}/fold{f}.pt", map_location="cpu"), strict=False); assert not unexp, unexp
            assert all(k.startswith("m.") for k in miss), miss
            net.to(dev).eval(); t0 = time.time()
            if f == 1:
                va = pd.read_csv(f"{out}/fold1.csv").head(64); Pv = predict(net, [RAW[i] for i in va.id])
                print("PARITY max abs", float(np.abs(Pv - va[PC].to_numpy()).max()), flush=True)
            P = predict(net, TA); np.save(o + ".tmp.npy", P.astype(np.float32)); os.replace(o + ".tmp.npy", o)
            print("TEST sig", seed, f, round(time.time() - t0), flush=True); del net
    pd.DataFrame({"id": RO.id}).to_csv(f"{OUT}/test_ids.csv", index=False)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); main(); print("QUEUE DONE", flush=True)
