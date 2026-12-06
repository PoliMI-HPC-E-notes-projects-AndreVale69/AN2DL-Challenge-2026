"""[lp-tone 2026-12-05: Astra 6.2 step 2, tone/blur robustness arms vs the matched regen-lp control. lpaug = photometric augmentation (gamma log-U[.5,2] p .5, blur sigma U[.5,1.5] p .3, saturation log-U[.5,2] p .3, applied to raw pixels before the log-polar transform, fresh draw per sample per step); lpcons = same + JS consistency between clean and corrupted views (.5 CE clean + .5 CE corrupted + 1.0 JS). Everything else identical to regen-lp (k11).]
[regen-lp 2026-12-04: exact re-run of Kaggle k11 for the deployed seeds [("lp", s) for s in (42, 43, 44)], unchanged except that each fold model is saved (fold{f}.pt, fp32 state_dict) for the delivery and the corruption replay.]
[k11: log-polar ConvNeXt-T member, Astra 6.2 high #1 (2026-12-01)]
D2_full recipe on DINOv3 ConvNeXt-Tiny, identical to k1 'base' except the input view: each 256 px image is resampled
to a 224x224 log-polar grid centred on the image centre (rows: radius log-spaced 1.5..128 px; columns: angle 0..2pi,
bilinear per channel). Image rotation becomes a circular shift along the angle axis and a mirror becomes angle reversal,
so the D4 augmentation is replaced by random circular shift + random angle flip, and the 8-view TTA by 4 shifts
(0/90/180/270 deg) x 2 flips. Hypothesis: spiral winding (classes 6 tight / 7 loose) and disturbance (0) become
straight slanted traces in this view. Seeds 42-47, strict development folds 1-4 only (fold 0 absent, never read);
test images never opened (audit hook). Scored offline vs the existing paired Tiny 'base' seeds.
"""
import hashlib, json, math, os, subprocess, sys, time
T0 = time.time(); DEADLINE = 11.2 * 3600
W = os.environ.get("KWORK", "/kaggle/working"); OUT = W + "/out"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def find(name):
    for root, _, files in os.walk(os.environ.get("KIN", "/kaggle/input"), followlinks=True):
        if name in files: return root
    raise SystemExit("missing " + name)


RUNS = [(a, s) for s in (42, 43, 44) for a in ("lpaug", "lpcons")]
if os.environ.get("D2_RUNS"): RUNS = [(x.split(":")[0], int(x.split(":")[1])) for x in os.environ["D2_RUNS"].split(",")]


def worker(gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import numpy as np, pandas as pd, torch
    from PIL import Image
    from torch import nn
    from torch.nn import functional as F
    B = find("convnext_tiny.dinov3_lvd1689m.model.safetensors"); man = json.load(open(B + "/D2ARMS_MANIFEST.json"))
    for n, h in man.items(): assert sha(f"{B}/{n}") == h, "bundle digest " + n
    sys.path.insert(0, B); from hp_convnext import ConvNeXtTiny, read_safetensors
    IMG = find("train_00000.png"); TEST = os.path.join(os.path.dirname(IMG), "test")
    sys.addaudithook(lambda e, a: (_ for _ in ()).throw(RuntimeError("COMPLIANCE test path " + a[0]))
                     if e == "open" and isinstance(a[0], str) and (os.path.realpath(a[0]).startswith(TEST + os.sep) or __import__("re").fullmatch(r"test_\d+\.png", os.path.basename(a[0]))) else None)
    d = pd.read_csv(B + "/strict_development.csv")
    assert len(d) == 2104 and d.group.nunique() == 2097 and set(d.fold) == {1, 2, 3, 4}, "strict population"
    SMOKE = bool(os.environ.get("D2_SMOKE")); DEV = torch.device("cpu" if SMOKE else "cuda"); torch.backends.cudnn.benchmark = True
    AC = dict(device_type=DEV.type, dtype=torch.float16, enabled=not SMOKE)
    if SMOKE: d = d.groupby("fold").head(24).reset_index(drop=True)
    MEAN = torch.tensor((0.485, 0.456, 0.406), device=DEV)[None, :, None, None]; STD = torch.tensor((0.229, 0.224, 0.225), device=DEV)[None, :, None, None]
    PC = [f"p{i}" for i in range(10)]
    cache = {}

    def asinh_u8(a):
        a = a.astype(np.float64); s = np.arcsinh((a - np.median(a)) / (a.std() + 1e-6) * 3)
        return (255 * (s - s.min()) / (np.ptp(s) + 1e-9)).astype(np.uint8)

    from scipy.ndimage import map_coordinates
    _r = 1.5 * (128 / 1.5) ** (np.arange(224) / 223); _t = 2 * np.pi * np.arange(224) / 224
    LPY = 127.5 + _r[:, None] * np.sin(_t)[None]; LPX = 127.5 + _r[:, None] * np.cos(_t)[None]

    def logpolar(a):
        a = a.astype(np.float32)
        return np.stack([map_coordinates(a[..., c], [LPY, LPX], order=1, mode="nearest") for c in range(3)], -1).clip(0, 255).round().astype(np.uint8)

    def pixels(ids, asinh):
        key = (tuple(ids), asinh)
        if key not in cache:
            out = np.empty((len(ids), 224, 224, 3), np.uint8)
            for i, id_ in enumerate(ids):
                assert id_ in allowed, "non-strict id " + id_
                with Image.open(f"{IMG}/{id_}.png") as im: a = np.asarray(im.convert("RGB"))
                assert a.shape == (256, 256, 3)
                out[i] = logpolar(a)
            cache.clear(); cache[key] = out
        return cache[key]
    allowed = set(d.id)


    from scipy.ndimage import gaussian_filter
    RAW = {}

    def raw(ids):
        key = tuple(ids)
        if key not in RAW:
            out = np.empty((len(ids), 256, 256, 3), np.uint8)
            for i, id_ in enumerate(ids):
                assert id_ in allowed, "non-strict id " + id_
                with Image.open(f"{IMG}/{id_}.png") as im: out[i] = np.asarray(im.convert("RGB"))
            RAW.clear(); RAW[key] = out
        return RAW[key]

    def photometric(a, r):  # photometric_shift/ps_transforms.py conventions, uint8 -> uint8
        x = a.astype(np.float32) / 255.
        if r.random() < .5: x = x ** float(np.exp(r.uniform(np.log(.5), np.log(2.))))
        if r.random() < .3: x = gaussian_filter(x, (float(r.uniform(.5, 1.5)),) * 2 + (0,))
        if r.random() < .3:
            s = float(np.exp(r.uniform(np.log(.5), np.log(2.)))); g = .299 * x[..., 0] + .587 * x[..., 1] + .114 * x[..., 2]; x = s * x + (1 - s) * g[..., None]
        return np.clip(np.rint(x * 255.), 0, 255).astype(np.uint8)

    def js(p_logits, q_logits):
        p, q = F.softmax(p_logits, 1), F.softmax(q_logits, 1); m = (.5 * (p + q)).clamp_min(1e-7).log()
        return .5 * (F.kl_div(m, p, reduction="batchmean") + F.kl_div(m, q, reduction="batchmean"))

    def d4(x, v):  # log-polar view: v < 8 -> TTA (shift (v%4)*56, flip v>=4); v >= 8 -> training (shift (v-8)%224, flip (v-8)>=224)
        if v < 8: sh, fl = (v % 4) * 56, v >= 4
        else: sh, fl = (v - 8) % 224, (v - 8) >= 224
        x = torch.roll(x, sh, 3); return torch.flip(x, (3,)) if fl else x

    def to_input(px, views):
        x = torch.from_numpy(px).to(DEV).permute(0, 3, 1, 2).float().div_(255); x = (x - MEAN) / STD
        return torch.stack([d4(x[i:i + 1], int(v))[0] for i, v in enumerate(views)]).contiguous()

    SPEC = dict(lp=("convnext_tiny", (3, 3, 9, 3), (96, 192, 384, 768)), lpaug=("convnext_tiny", (3, 3, 9, 3), (96, 192, 384, 768)), lpcons=("convnext_tiny", (3, 3, 9, 3), (96, 192, 384, 768)), cns=("convnext_small", (3, 3, 27, 3), (96, 192, 384, 768)), cnb=("convnext_base", (3, 3, 27, 3), (128, 256, 512, 1024)),
                cnl=("convnext_large", (3, 3, 27, 3), (192, 384, 768, 1536)))  # 2026-11-30 night: DINOv3 ConvNeXt-L, rev 0f8b496d

    class Net(nn.Module):
        def __init__(self, arm):
            super().__init__(); name, dep, dim = SPEC[arm]; b = ConvNeXtTiny(dep, dim)
            b.load_state_dict(read_safetensors(f"{B}/{name}.dinov3_lvd1689m.model.safetensors"), strict=True)
            self.stem, self.stages, self.head_norm = b.stem, b.stages, b.head.norm
            self.head = nn.Sequential(nn.Linear(b.num_features, 256), nn.GELU(), nn.Dropout(.3), nn.Linear(256, 10))

        def forward(self, x):
            return self.head(self.head_norm(self.stages(self.stem(x)).mean((2, 3), keepdim=True)).flatten(1))

        def groups(self):
            g = [dict(params=list(p.parameters()), lr=r) for p, r in zip([self.stem, *self.stages], [2e-5] * 4 + [5e-5])]
            return g + [dict(params=list(self.head_norm.parameters()), lr=5e-5), dict(params=list(self.head.parameters()), lr=1e-3)]

    def fit(arm, seed, f):
        out = f"{OUT}/{arm}_s{seed}"; os.makedirs(out, exist_ok=True)
        if os.path.exists(f"{out}/fold{f}.csv"): return
        epochs, wd, asinh = (2 if SMOKE else 12), .05, False
        tr, va = d[d.fold.ne(f)].reset_index(drop=True), d[d.fold.eq(f)].reset_index(drop=True)
        assert set(tr.group).isdisjoint(va.group)
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed) if not SMOKE else None; rng = np.random.default_rng(seed)
        net = Net(arm).to(DEV); opt = torch.optim.AdamW(net.groups(), weight_decay=wd); scaler = torch.amp.GradScaler("cuda", enabled=not SMOKE)
        steps = math.ceil(len(tr) / 32); total = steps * epochs
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / steps if s < steps else .5 * (1 + math.cos(math.pi * (s - steps) / (total - steps))))
        px, y = pixels(list(tr.id), asinh), tr.label.to_numpy(); hist = []
        for ep in range(epochs):
            net.train(); t0 = time.time(); ls = 0.; order = rng.permutation(len(tr))
            for j in range(0, len(tr), 32):
                idx = order[j:j + 32]; views = 8 + rng.integers(0, 448, len(idx)); opt.zero_grad(set_to_none=True)
                rp = raw(list(tr.id)); cor = np.stack([logpolar(photometric(rp[k], rng)) for k in idx]); yy = torch.from_numpy(y[idx]).to(DEV)
                with torch.autocast(**AC):
                    if arm == "lpaug":
                        loss = F.cross_entropy(net(to_input(cor, views)).float(), yy)
                    else:
                        lo = net(torch.cat([to_input(px[idx], views), to_input(cor, views)])).float(); lc, la = lo[:len(idx)], lo[len(idx):]
                        loss = .5 * F.cross_entropy(lc, yy) + .5 * F.cross_entropy(la, yy) + 1.0 * js(lc, la)
                assert torch.isfinite(loss), "nonfinite loss"
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); ls += loss.item() * len(idx)
            hist.append(dict(epoch=ep + 1, loss=ls / len(tr), seconds=time.time() - t0))
            print(gpu, arm, seed, f, ep + 1, round(hist[-1]["loss"], 4), round(hist[-1]["seconds"]), flush=True)
        net.eval(); vx = pixels(list(va.id), asinh); P = np.zeros((len(va), 10))
        with torch.inference_mode(), torch.autocast(**AC):
            for j in range(0, len(va), 64):
                b = vx[j:j + 64]
                for v in range(8): P[j:j + len(b)] += F.softmax(net(to_input(b, [v] * len(b))).float(), 1).cpu().numpy() / 8
        assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-4)
        pr = va[["id", "label", "fold", "group"]].copy(); pr[PC] = P; pr.to_csv(f"{out}/fold{f}.csv.tmp", index=False)
        json.dump(dict(backbone=SPEC[arm][0], arm=arm, seed=seed, fold=f, epochs=epochs, wd=wd, asinh=asinh, history=hist, gpu="cpu-smoke" if SMOKE else torch.cuda.get_device_name(),
                       torch=torch.__version__, precision="fp16 autocast + GradScaler"), open(f"{out}/fold{f}.json", "w"), indent=1)
        torch.save({k: v.detach().float().cpu() for k, v in net.state_dict().items()}, f"{out}/fold{f}.pt.tmp"); os.replace(f"{out}/fold{f}.pt.tmp", f"{out}/fold{f}.pt")  # regen 2026-12-04: keep the fold model (fp32)
        os.replace(f"{out}/fold{f}.csv.tmp", f"{out}/fold{f}.csv")

    for arm, seed in RUNS:
        claim = f"{OUT}/claim_{arm}_s{seed}"
        try: os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError: continue
        for f in (1, 2, 3, 4):
            budget = 0.6 * 3600
            if time.time() - T0 > DEADLINE - budget:
                print("DEADLINE skip", arm, seed, f, flush=True); break
            fit(arm, seed, f)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(int(sys.argv[1])); sys.exit(0)
    os.makedirs(OUT, exist_ok=True)
    import torch
    n = max(1, torch.cuda.device_count()); print("GPUs", [torch.cuda.get_device_name(i) for i in range(n)], flush=True)
    SELF = globals().get("__file__")
    if SELF and os.path.exists(SELF):
        ps = [subprocess.Popen([sys.executable, "-u", SELF, str(g)]) for g in range(n)]; rc = [p.wait() for p in ps]
    else:
        print("no __file__: single-GPU in-process", flush=True); worker(0); rc = [0]
    done = {f"{a}_s{s}": sorted(x for x in os.listdir(f"{OUT}/{a}_s{s}") if x.endswith(".csv")) if os.path.isdir(f"{OUT}/{a}_s{s}") else [] for a, s in RUNS}
    json.dump(dict(rc=rc, done=done, seconds=time.time() - T0), open(W + "/RESULT.json", "w"), indent=1); print("RESULT", rc, done, flush=True)
