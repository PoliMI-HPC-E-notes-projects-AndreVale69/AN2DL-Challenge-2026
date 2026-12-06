"""[k21: logbook-hint arms for the HP6 member on TPU v5e-8, 2026-12-03]  Predeclared before any result.
Hypotheses (instructor logbook 30/11 Fine-Tuning, 01/12 Automated Augmentation, 02/12 Noisy Labels):
  ctl    = HP6 recipe as k20 hp224 (last 6/12 DINOv2 ViT-B/14 blocks, blocks lr 3e-5, head 1e-3, random C4 views, CE). Matched TPU control.
  llrd   = full fine-tune of every backbone parameter with layer-wise lr decay: block i (0..11) lr 3e-5 * 0.8**(11-i),
           patch/pos/cls embeddings 3e-5 * 0.8**12, final norm 3e-5, head 1e-3. Random C4 views, CE.
  llrdta = llrd + TrivialAugment (one uniformly drawn op per image, uniform magnitude, moderate ranges below) before the C4 view.
  llrdtals = llrdta + label smoothing 0.1.
Common: official DINOv2 ViT-B/14 (Apache-2.0, general purpose; same digest as k20), CLS -> LayerNorm(no affine) -> Dropout .1 -> Linear(768,10),
AdamW wd .01, batch 32, 20 epochs, 2 warmup epochs + cosine, clip 1.0, TPU bf16 autocast (FP32 loss/softmax), 224 px bicubic, ImageNet norm,
C4 TTA. Strict development folds 1-4 (fold 0 absent). Seeds 42-44. 48 (seed, arm, fold) jobs over 8 cores, no cross-core reduction.
Every fold model also predicts all 14,736 test images (channel order corrected with the frozen bundle7 test_rgb_order.csv, as k16)
so that a gate-passing arm can be deployed as a fold-ensemble without another run. No training on test data.
TrivialAugment ops (magnitude m ~ U[0,1], random sign): identity, autocontrast, rotate 30m deg, shearX/Y .3m, translateX/Y .1m*256,
brightness/color/contrast/sharpness factor 1 +- .9m, posterize 8-round(4m) bits. Black fill (sky background).
Equalize and solarize were dropped after a pre-launch visual check: on dark-sky images equalize amplifies background noise
(mean 39 -> 126) and solarize inverts the core (logbook: 'if the storm is too strong the galaxies drown')."""
import hashlib, json, math, os, sys, time
T0 = time.time(); DEADLINE = 1e9
W = os.environ.get("K21HP_W", "/home/andre/an2dl_k21hp"); OUT = W + "/out"
SMOKE = bool(os.environ.get("D2_SMOKE"))
LAUNCHES = ("independent", "clear", "spawn")  # v2: tried in order; a launcher is accepted when all 8 workers pass the TPU preflight
ARMS = {"ctl": (False, False, 0.), "llrd": (True, False, 0.), "llrdta": (True, True, 0.), "llrdtals": (True, True, .1)}
JOBS = [("ctl", 42, f) for f in (1, 2, 3, 4)]
WSHA = "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def find(name):
    for root, _, files in os.walk(os.environ.get("KIN", "/kaggle/input"), followlinks=True):
        if name in files: return root
    raise SystemExit("missing " + name)


def trivial(img, rng):
    from PIL import Image, ImageEnhance, ImageOps
    op = int(rng.integers(0, 12)); m = float(rng.uniform()); sg = 1 if rng.uniform() < .5 else -1; c = img.size[0] / 2
    aff = lambda mat: img.transform(img.size, Image.Transform.AFFINE, mat, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
    if op == 0: return img
    if op == 1: return ImageOps.autocontrast(img)
    if op == 2: return img.rotate(30 * m * sg, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
    if op == 3: s = .3 * m * sg; return aff((1, s, -s * c, 0, 1, 0))
    if op == 4: s = .3 * m * sg; return aff((1, 0, 0, s, 1, -s * c))
    if op == 5: return aff((1, 0, .1 * m * sg * img.size[0], 0, 1, 0))
    if op == 6: return aff((1, 0, 0, 0, 1, .1 * m * sg * img.size[1]))
    if op in (7, 8, 9, 10):
        E = (ImageEnhance.Brightness, ImageEnhance.Color, ImageEnhance.Contrast, ImageEnhance.Sharpness)[op - 7]; return E(img).enhance(1 + .9 * m * sg)
    return ImageOps.posterize(img, 8 - round(4 * m))


import glob, subprocess
class ThermalGovernor:  # HP policy unchanged (hp_runtime_safety.py: GPU temperature, 90 C hard limit) + extra CPU pause rule
    def __init__(self, hb): self.hb = hb; self.maxseen = 0; self.hard = 0; self.soft = 0; self.n = 0; self.cpumax = 0; self.cpupause = 0
    def cpu(self):
        v = []
        for f in glob.glob("/sys/class/hwmon/hwmon*/temp*_input"):
            try:
                if open(f.rsplit("/", 1)[0] + "/name").read().strip() == "coretemp": v.append(int(open(f).read()) / 1000)
            except (OSError, ValueError): pass
        return max(v) if v else 0
    def temp(self):
        c = self.cpu(); self.cpumax = max(self.cpumax, c)
        if c >= 95:  # stricter than the HP policy: CPU package/core >= 95 C (crit 100) pauses until <= 85 C, not counted as a stop
            self.cpupause += 1; t0 = time.time()
            while self.cpu() > 85:
                assert time.time() - t0 < 1800, "THERMAL_STOP: CPU cannot cool in 30 min"; time.sleep(3)
        t = float(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.split()[0])
        self.maxseen = max(self.maxseen, t); return t
    def _wait(self, below):
        t0 = time.time()
        while self.temp() > below:
            assert time.time() - t0 < 1800, "THERMAL_STOP: cannot cool in 30 min"; time.sleep(5)
    def step(self):
        self.n += 1; t = self.temp()
        if t >= 90:
            self.hard += 1; print("THERMAL hard limit", t, flush=True); assert self.hard <= 3, "THERMAL_STOP: repeated hard-limit events"; self._wait(80)
        elif t >= 86: self.soft += 1; self._wait(80)
        elif t >= 80: time.sleep((t - 79) * .15)
        if self.n % 10 == 0: json.dump(dict(at=time.time(), temp=t, max=self.maxseen, hard=self.hard, soft=self.soft), open(self.hb, "w")) if False else json.dump(dict(at=time.time(), gpu=t, gpu_max=self.maxseen, cpu_max=self.cpumax, cpu_pauses=self.cpupause, hard=self.hard, soft=self.soft), open(self.hb, "w"))
    def cool(self): self._wait(82)
    def summary(self): return dict(governor_gpu_max_c=self.maxseen, governor_hard_events=self.hard, governor_soft_pauses=self.soft, cpu_max_c=self.cpumax, cpu_pauses=self.cpupause)


def job(index, nproc=8):
    os.environ["XFORMERS_DISABLED"] = "1"; global GOV; GOV = ThermalGovernor(OUT + "/heartbeat.json"); import torch as _t; _t.set_num_threads(4)
    import numpy as np, pandas as pd, torch, zipfile
    from PIL import Image
    from torch import nn
    from torch.nn import functional as F
    dev, xm = torch.device("cuda"), None
    if False:
        # v2 preflight: one real forward/backward/update on this core before any data work; marker lets the launcher accept the topology
        _w = torch.nn.Linear(64, 10).to(dev); _o = torch.optim.SGD(_w.parameters(), lr=.1); _x = torch.randn(32, 64, device=dev)
        _l = torch.nn.functional.cross_entropy(_w(_x), torch.zeros(32, dtype=torch.long, device=dev)); _l.backward(); _o.step(); xm.mark_step()
        assert math.isfinite(float(_l.cpu())); open(f"{OUT}/preflight_{index}.ok", "w").write(str(dev)); print("PREFLIGHT OK", index, dev, flush=True)
    pkg = "/home/andre/AN2DL-HP-foundation/outputs/runs/hp/vendor/dinov2"
    if False:
        if not os.path.isdir(pkg): zipfile.ZipFile(f"{find('dinov2_pkg.zip')}/dinov2_pkg.zip").extractall(pkg)
    else:
        assert os.path.isfile(f"{pkg}/dinov2/hub/backbones.py"), pkg
    sys.path.insert(0, pkg); from dinov2.hub import backbones
    B10 = "/home/andre/AN2DL-HP-foundation/outputs/runs/hp/vendor"
    if not SMOKE: assert sha(f"{B10}/dinov2_vitb14_pretrain.pth") == WSHA, "weight digest"
    SD = torch.load(f"{B10}/dinov2_vitb14_pretrain.pth", map_location="cpu", weights_only=True)
    d = pd.read_csv("/home/andre/AN2DL-HP-foundation/outputs/runs/hp/wave5/strict_development.csv")
    assert len(d) == 2104 and d.group.nunique() == 2097 and set(d.fold) == {1, 2, 3, 4}, "strict population"
    IMG = "/home/andre/AN2DL-HP-foundation/data/train"; TEST = "/home/andre/AN2DL-HP-foundation/data/test"; RO = pd.read_csv("/home/andre/AN2DL-HP-foundation/outputs/runs/hp/kaggle_d2arms_20261130/bundle7/test_rgb_order.csv")
    assert len(RO) == 14736 and (RO.order != "RGB").sum() == 4522, "rgb order"
    if SMOKE: d = d.groupby("fold").head(12).reset_index(drop=True); RO = RO.head(10)
    MEAN = np.array([.485, .456, .406], np.float32); STD = np.array([.229, .224, .225], np.float32); PC = [f"p{i}" for i in range(10)]

    def load(path, order="RGB"):
        with Image.open(path) as im: a = np.asarray(im.convert("RGB"))
        return a if order == "RGB" else a[..., ["RGB".index(c) for c in "".join("RGB"[order.index(c)] for c in "RGB")]]

    RAW = {i: load(f"{IMG}/{i}.png") for i in d.id}; assert all(a.shape == (256, 256, 3) for a in RAW.values())

    def prep(a, rng=None):
        im = Image.fromarray(a)
        if rng is not None: im = trivial(im, rng)
        x = np.asarray(im.resize((224, 224), Image.Resampling.BICUBIC), np.float32) / 255
        return ((x - MEAN) / STD).transpose(2, 0, 1)

    # Throughput/thermal fix (2026-12-04 14:30): memoise the deterministic (no-augmentation) preprocessing of the training-population
    # arrays held in RAW (bit-identical tensors; arms with TrivialAugment still call the original per draw).
    _prep0 = prep; _memo = {}; _raw_ids = {id(v) for v in RAW.values()}
    def prep(a, rng=None):
        if rng is not None or id(a) not in _raw_ids: return _prep0(a, rng)
        if id(a) not in _memo: _memo[id(a)] = _prep0(a)
        return _memo[id(a)]

    class Net(nn.Module):
        def __init__(self, full):
            super().__init__(); m = backbones.dinov2_vitb14(pretrained=False); m.load_state_dict(SD, strict=True)
            assert len(m.blocks) == 12 and m.embed_dim == 768 and m.num_register_tokens == 0
            self.full = full; m.requires_grad_(full)
            for b in m.blocks[-6:]: b.requires_grad_(True)
            if not full: m.norm.requires_grad_(False)
            self.m = m; self.head = nn.Sequential(nn.LayerNorm(768, elementwise_affine=False), nn.Dropout(.1), nn.Linear(768, 10))

        def train(self, mode=True):
            super().train(mode)
            if not self.full:
                self.m.eval()
                for b in self.m.blocks[-6:]: b.train(mode)
            return self

        def forward(self, x):
            k = 0 if self.full else 6
            with torch.set_grad_enabled(self.full and torch.is_grad_enabled()):
                z = self.m.prepare_tokens_with_masks(x)
                for b in self.m.blocks[:k]: z = b(z)
            for b in self.m.blocks[k:]: z = b(z)
            return self.head(self.m.norm(z)[:, 0])

    AC = dict(device_type="cuda", enabled=False)
    step = lambda: None

    def groups(net, full):
        if not full: return [dict(params=[p for b in net.m.blocks[-6:] for p in b.parameters()], lr=3e-5), dict(params=list(net.head.parameters()), lr=1e-3)]
        m = net.m; emb = [p for n, p in m.named_parameters() if not n.startswith(("blocks.", "norm."))]
        g = [dict(params=emb, lr=3e-5 * .8 ** 12)] + [dict(params=list(m.blocks[i].parameters()), lr=3e-5 * .8 ** (11 - i)) for i in range(12)]
        return g + [dict(params=list(m.norm.parameters()), lr=3e-5), dict(params=list(net.head.parameters()), lr=1e-3)]

    def train(ids, y, seed, epochs, full, ta, ls):
        torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
        torch.cuda.manual_seed_all(seed)
        net = Net(full).to(dev); gs = groups(net, full); params = [p for g in gs for p in g["params"]]
        assert len({id(p) for p in params}) == len(params) and {id(p) for p in params} == {id(p) for p in net.parameters() if p.requires_grad}
        opt = torch.optim.AdamW(gs, weight_decay=.01)
        bs = 8 if SMOKE else 32; upd = math.ceil(len(y) / bs); warm = 2 * upd; total = epochs * upd
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else .5 * (1 + math.cos(math.pi * min(1, (s - warm) / max(1, total - warm)))))
        hist = []
        for ep in range(epochs):
            net.train(); t0 = time.time(); lsum = torch.zeros((), device=dev); order = rng.permutation(len(y))
            for j in range(0, len(y), bs):
                idx = order[j:j + bs]; n = len(idx); rots = rng.integers(0, 4, n)
                xb = np.stack([np.rot90(prep(RAW[ids[i]], rng if ta else None), int(r), (-2, -1)) for i, r in zip(idx, rots)]); yb = y[idx]; wb = np.ones(n, np.float32)
                if n < bs: xb = np.concatenate([xb, np.zeros((bs - n,) + xb.shape[1:], np.float32)]); yb = np.concatenate([yb, np.zeros(bs - n, np.int64)]); wb = np.concatenate([wb, np.zeros(bs - n, np.float32)])
                xb, yb, wb = torch.from_numpy(np.ascontiguousarray(xb)).to(dev), torch.from_numpy(yb).to(dev), torch.from_numpy(wb).to(dev)
                opt.zero_grad(set_to_none=True)
                loss = torch.zeros((), device=dev)
                for q in range(0, bs, 16):
                    with torch.autocast(**AC): logits = net(xb[q:q + 16])
                    lq = (F.cross_entropy(logits.float(), yb[q:q + 16], reduction="none", label_smoothing=ls) * wb[q:q + 16]).sum() / n
                    lq.backward(); loss = loss + lq.detach()
                nn.utils.clip_grad_norm_(params, 1.); opt.step(); sched.step(); lsum = lsum + loss.detach() * n; step(); GOV.step()
            lv = float(lsum.cpu()) / len(y); assert math.isfinite(lv), "nonfinite loss"
            GOV.cool(); hist.append(dict(epoch=ep + 1, loss=lv, seconds=time.time() - t0)); print("CORE", index, seed, ep + 1, round(lv, 4), round(hist[-1]["seconds"]), flush=True)
        net.eval(); return net, hist

    def predict(net, arrays):
        bs = 64; P = np.zeros((len(arrays), 10))
        with torch.no_grad():
            for j in range(0, len(arrays), bs):
                xb = np.stack([prep(a) for a in arrays[j:j + bs]]); n = len(xb)
                if n < bs: xb = np.concatenate([xb, np.zeros((bs - n,) + xb.shape[1:], np.float32)])
                xb = torch.from_numpy(xb).to(dev); acc = 0
                for r in range(4):
                    with torch.autocast(**AC): lg = net(torch.rot90(xb, r, (-2, -1)))
                    acc = acc + F.softmax(lg.float(), 1) / 4
                step(); P[j:j + n] = acc.cpu().numpy()[:n]
        assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-4); return P

    class Lazy:
        def __len__(self): return len(RO)
        def __getitem__(self, s): return [load(f"{TEST}/{i}.png", o) for i, o in zip(RO.id[s], RO.order[s])]

    for k in range(index, len(JOBS), nproc):
        arm, seed, f = JOBS[k]; full, ta, ls = ARMS[arm]; out = f"{OUT}/{arm}_s{seed}"
        if os.path.exists(f"{out}/fold{f}.csv"): continue
        if time.time() - T0 > DEADLINE - 0.5 * 3600: print("DEADLINE skip", arm, seed, f, flush=True); continue
        os.makedirs(out, exist_ok=True)
        tr, va = d[d.fold.ne(f)].reset_index(drop=True), d[d.fold.eq(f)].reset_index(drop=True); assert set(tr.group).isdisjoint(va.group)
        net, h = train(list(tr.id), tr.label.to_numpy().astype(np.int64), seed, 2 if SMOKE else 20, full, ta, ls)
        pr = va[["id", "label", "fold", "group"]].copy(); pr[PC] = predict(net, [RAW[i] for i in va.id]); pr.to_csv(f"{out}/fold{f}.csv", index=False)
        json.dump(dict(arm=arm, seed=seed, fold=f, full=full, trivialaugment=ta, label_smoothing=ls, history=h, weight_sha256=WSHA, core=index,
                       backend="hp-gtx1050-cuda-fp32-accum2x16", governor=GOV.summary(), torch=torch.__version__), open(f"{out}/fold{f}.json", "w"), indent=1)
        print("DONE-OOF", arm, seed, f, round(time.time() - T0), flush=True); del net; torch.cuda.empty_cache(); continue
        np.save(f"{out}/test_fold{f}.npy.tmp.npy", predict(net, Lazy()).astype(np.float32)); os.replace(f"{out}/test_fold{f}.npy.tmp.npy", f"{out}/test_fold{f}.npy")
        print("DONE", arm, seed, f, round(time.time() - T0), flush=True)
        del net


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); job(0, 1); print("QUEUE DONE", flush=True)
