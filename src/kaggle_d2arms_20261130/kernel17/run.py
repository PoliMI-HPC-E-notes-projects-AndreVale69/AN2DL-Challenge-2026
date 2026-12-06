"""[k17: within-class group DRO on log-polar ConvNeXt-T (Astra 6.2 xhigh #4, 2026-12-01)]
Arm 'lpd' = k11 'lp' recipe (frame-centred log-polar, 12 ep, AdamW groups, roll/flip aug, 8-view TTA), seeds 42-44, paired with lp s42-44.
Only the loss changes. Three adverse groups measured from pixels (sky = border median/MAD, luminance mask = central connected component
> sky + 3 noise after gaussian(1.5)): class 0 high mean sky-subtracted in-mask brightness (top quartile), class 6 small half-light radius
(bottom quartile), class 7 low outer blue fraction (B-R)/(B+R) outside r50 (bottom quartile). Quartiles from the outer-training rows only.
Epoch 1 plain CE; afterwards for each focus class c: class loss = 2/3 mean_c + 1/3 mean over the subgroup (adverse or complement) with the
higher mean CE in the previous epoch, implemented as per-sample weights (adverse ~2x when hardest), class total weight preserved.
Other classes plain CE. Inference unchanged. Strict folds 1-4 only; test images never opened.
[k15: Astra 6.2 xhigh #1 + #3 (2026-12-01 afternoon): log-polar Tiny variants, seeds 42-44, paired with lp s42-44]
lpc: log-polar origin re-centred per image: smoothed (gaussian sigma 2) sky-subtracted luminance inside a central 48 px radius,
     intensity-weighted centroid, displacement capped at 8 px, fallback to frame centre on negligible signal. Grid otherwise = lp.
lph: frame-centred, hybrid radial rows: 112 log-spaced 1.5..24 px then 112 linear 24..128 px (join counted once).
Everything else identical to k11/k13 'lp' (ConvNeXt-T DINOv3, D2_full recipe, roll/flip aug, 8-view TTA).
[k13: log-polar gate extension: lp (ConvNeXt-T) seeds 48/49 + lpb (ConvNeXt-B log-polar) seeds 42-45; code = k11 except arm list and weight lookup]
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


RUNS = [("lpd", s) for s in (42, 43, 44)]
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

    _rh = np.concatenate([np.geomspace(1.5, 24, 112), np.linspace(24, 128, 113)[1:]]); assert len(_rh) == 224
    HPY = 127.5 + _rh[:, None] * np.sin(_t)[None]; HPX = 127.5 + _rh[:, None] * np.cos(_t)[None]
    from scipy.ndimage import gaussian_filter
    _yy, _xx = np.mgrid[0:256, 0:256]; _cm = (_yy - 127.5) ** 2 + (_xx - 127.5) ** 2 <= 48 ** 2

    def centre(a):
        L = gaussian_filter(a.astype(np.float32).mean(2), 2); w = np.clip(L - np.median(L), 0, None) * _cm
        if w.sum() < 1e-3 * _cm.sum() * 255: return 0., 0.
        dy, dx = (w * _yy).sum() / w.sum() - 127.5, (w * _xx).sum() / w.sum() - 127.5; n = math.hypot(dy, dx)
        return (dy, dx) if n <= 8 else (dy * 8 / n, dx * 8 / n)

    def logpolar(a, mode="lp"):
        a = a.astype(np.float32)
        if mode == "lph": gy, gx = HPY, HPX
        elif mode == "lpc": dy, dx = centre(a); gy, gx = LPY + dy, LPX + dx
        else: gy, gx = LPY, LPX
        return np.stack([map_coordinates(a[..., c], [gy, gx], order=1, mode="nearest") for c in range(3)], -1).clip(0, 255).round().astype(np.uint8)

    def pixels(ids, asinh):
        key = (tuple(ids), asinh)
        if key not in cache:
            out = np.empty((len(ids), 224, 224, 3), np.uint8)
            for i, id_ in enumerate(ids):
                assert id_ in allowed, "non-strict id " + id_
                with Image.open(f"{IMG}/{id_}.png") as im: a = np.asarray(im.convert("RGB"))
                assert a.shape == (256, 256, 3)
                out[i] = logpolar(a, asinh)
            cache.clear(); cache[key] = out
        return cache[key]
    allowed = set(d.id)


    from scipy import ndimage as ndi
    _rr = np.hypot(*np.mgrid[0:256, 0:256] - 127.5)

    def morph(a):
        a = a.astype(np.float32); L = a.mean(2); bd = L[_rr > 110]; sky = np.median(bd); nz = 1.4826 * np.median(np.abs(bd - sky)) + 1e-3
        S = ndi.gaussian_filter(L - sky, 1.5); lab, n = ndi.label(S > 3 * nz)
        if n == 0: return dict(bright=0., r50=0., blue=0.)
        k = lab[128, 128] if lab[128, 128] else 1 + int(np.argmin(ndi.minimum(_rr, lab, range(1, n + 1))))
        mk = lab == k; w = np.clip(L - sky, 0, None) * mk; tot = w.sum() + 1e-6
        cy, cx = (w * np.mgrid[0:256, 0:256]).reshape(2, -1).sum(1) / tot; r = np.hypot(*(np.mgrid[0:256, 0:256] - np.array([cy, cx])[:, None, None]))
        o = np.argsort(r[mk]); cum = np.cumsum(w[mk][o]); r50 = float(r[mk][o][np.searchsorted(cum, cum[-1] / 2)])
        out = mk & (r > r50); R = np.clip(a[..., 0] - np.median(a[..., 0][_rr > 110]), 0, None)[out].sum(); Bb = np.clip(a[..., 2] - np.median(a[..., 2][_rr > 110]), 0, None)[out].sum()
        return dict(bright=float((L - sky)[mk].mean()), r50=r50, blue=float((Bb - R) / (Bb + R + 1e-6)))
    MF = {}
    for id_ in d.id:
        with Image.open(f"{IMG}/{id_}.png") as im: MF[id_] = morph(np.asarray(im.convert("RGB")))
    FOCUS = {0: ("bright", "top"), 6: ("r50", "bottom"), 7: ("blue", "bottom")}

    def groups_for(tr):
        adv = np.zeros(len(tr), bool); q = {}
        for c, (k, side) in FOCUS.items():
            v = np.array([MF[i][k] for i in tr.id]); sel = tr.label.to_numpy() == c
            if sel.sum() < 4: continue
            t = np.quantile(v[sel], .75 if side == "top" else .25); q[c] = float(t)
            adv |= sel & ((v >= t) if side == "top" else (v <= t))
        return adv, q

    def d4(x, v):  # log-polar view: v < 8 -> TTA (shift (v%4)*56, flip v>=4); v >= 8 -> training (shift (v-8)%224, flip (v-8)>=224)
        if v < 8: sh, fl = (v % 4) * 56, v >= 4
        else: sh, fl = (v - 8) % 224, (v - 8) >= 224
        x = torch.roll(x, sh, 3); return torch.flip(x, (3,)) if fl else x

    def to_input(px, views):
        x = torch.from_numpy(px).to(DEV).permute(0, 3, 1, 2).float().div_(255); x = (x - MEAN) / STD
        return torch.stack([d4(x[i:i + 1], int(v))[0] for i, v in enumerate(views)]).contiguous()

    SPEC = dict(lpd=("convnext_tiny", (3, 3, 9, 3), (96, 192, 384, 768)), lpc=("convnext_tiny", (3, 3, 9, 3), (96, 192, 384, 768)), lph=("convnext_tiny", (3, 3, 9, 3), (96, 192, 384, 768)), lp=("convnext_tiny", (3, 3, 9, 3), (96, 192, 384, 768)), lpb=("convnext_base", (3, 3, 27, 3), (128, 256, 512, 1024)), cns=("convnext_small", (3, 3, 27, 3), (96, 192, 384, 768)), cnb=("convnext_base", (3, 3, 27, 3), (128, 256, 512, 1024)),
                cnl=("convnext_large", (3, 3, 27, 3), (192, 384, 768, 1536)))  # 2026-11-30 night: DINOv3 ConvNeXt-L, rev 0f8b496d

    class Net(nn.Module):
        def __init__(self, arm):
            super().__init__(); name, dep, dim = SPEC[arm]; b = ConvNeXtTiny(dep, dim)
            fn = f"{name}.dinov3_lvd1689m.model.safetensors"; wd_ = find(fn); assert sha(f"{wd_}/{fn}") == json.load(open(f"{wd_}/D2ARMS_MANIFEST.json"))[fn], "weight digest " + fn
            b.load_state_dict(read_safetensors(f"{wd_}/{fn}"), strict=True)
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
        px, y = pixels(list(tr.id), 'lp'), tr.label.to_numpy(); hist = []
        adv, qth = groups_for(tr); W = np.ones(len(tr)); hard = {}
        for ep in range(epochs):
            net.train(); t0 = time.time(); ls = 0.; order = rng.permutation(len(tr)); ce_all = np.zeros(len(tr))
            for j in range(0, len(tr), 32):
                idx = order[j:j + 32]; views = 8 + rng.integers(0, 448, len(idx)); opt.zero_grad(set_to_none=True)
                with torch.autocast(**AC):
                    ce = F.cross_entropy(net(to_input(px[idx], views)).float(), torch.from_numpy(y[idx]).to(DEV), reduction="none")
                    loss = (ce * torch.from_numpy(W[idx]).float().to(DEV)).mean()
                assert torch.isfinite(loss), "nonfinite loss"
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); ls += loss.item() * len(idx); ce_all[idx] = ce.detach().float().cpu().numpy()
            W = np.ones(len(tr)); hard = {}
            for c in (FOCUS if arm == "lpd" else ()):
                sel = y == c; A, Cm = sel & adv, sel & ~adv
                if A.sum() == 0 or Cm.sum() == 0: continue
                G = A if ce_all[A].mean() >= ce_all[Cm].mean() else Cm; hard[c] = dict(adv_ce=float(ce_all[A].mean()), comp_ce=float(ce_all[Cm].mean()), hardest="adverse" if G is A else "complement")
                W[sel] = 2 / 3; W[G] = 2 / 3 + (1 / 3) * sel.sum() / G.sum()
            hist.append(dict(epoch=ep + 1, loss=ls / len(tr), seconds=time.time() - t0, groups=hard))
            print(gpu, arm, seed, f, ep + 1, round(hist[-1]["loss"], 4), round(hist[-1]["seconds"]), flush=True)
        net.eval(); vx = pixels(list(va.id), 'lp'); P = np.zeros((len(va), 10))
        with torch.inference_mode(), torch.autocast(**AC):
            for j in range(0, len(va), 64):
                b = vx[j:j + 64]
                for v in range(8): P[j:j + len(b)] += F.softmax(net(to_input(b, [v] * len(b))).float(), 1).cpu().numpy() / 8
        assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-4)
        pr = va[["id", "label", "fold", "group"]].copy(); pr[PC] = P; pr.to_csv(f"{out}/fold{f}.csv.tmp", index=False)
        json.dump(dict(backbone=SPEC[arm][0], arm=arm, seed=seed, fold=f, quartile_thresholds=qth, n_adverse=int(adv.sum()), epochs=epochs, wd=wd, asinh=asinh, history=hist, gpu="cpu-smoke" if SMOKE else torch.cuda.get_device_name(),
                       torch=torch.__version__, precision="fp16 autocast + GradScaler"), open(f"{out}/fold{f}.json", "w"), indent=1)
        os.replace(f"{out}/fold{f}.csv.tmp", f"{out}/fold{f}.csv")

    for arm, seed in RUNS:
        claim = f"{OUT}/claim_{arm}_s{seed}"
        try: os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError: continue
        for f in (1, 2, 3, 4):
            budget = 1.5 * 3600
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
