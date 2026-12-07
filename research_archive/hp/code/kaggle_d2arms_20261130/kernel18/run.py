"""[k18: soft-label ensemble-teacher student (Astra 6.2 high #5/#6, 2026-12-01 night); arm 'lpss', seeds 42-43, paired with k16 lpst/lpsc]
Per seed s and strict outer fold f: soft targets precomputed offline (bundle8, build_bundle8.py): equal mean of HP6 fold-f and k16 lpt seed-s
fold-f test probabilities (neither saw fold-f labels), max >= .80, 7 dev->test copies masked, q = normalize(p^(1/1.5)).
Student LP-T (fresh DINOv3 init): each update 16 real (folds != f) + 16 pseudo; loss CE(real) + lam * softCE(pseudo), lam ramps 0 -> .5 over
epoch 1; pseudo rows sampled uniformly except class-0-argmax rows up-weighted toward the outer-training class-0 share (cap 2x).
Update count/schedule matched to the k16 student of the same (seed, fold): ceil((n_real + k16_kept)/32) per epoch x 6 epochs.
Previous header follows.
[k16: honest test-set pseudo-label self-training probe, log-polar ConvNeXt-T (instructor confirmed pseudo-labelling is allowed, 2026-12-01)]
Per seed and strict outer fold f (1-4): teacher LP-T trained on folds != f (k11 'lp' recipe) -> OOF fold f saved as arm 'lpt' (paired control);
teacher labels all 14,736 test images (channel order corrected with the frozen S-next-6 RGB posterior, bundle7; 4 TTA views);
student LP-T (fresh DINOv3 init) trained on folds != f + test images with teacher confidence >= .90 (hard labels), 6 epochs over the
combined set -> OOF fold f saved as arm 'lpst'. Fold-f labels never reach teacher or student. Test labels do not exist.
Previous header follows.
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


RUNS = [("ss", s) for s in (42, 43)]
K16_KEPT = {(42, 1): 10669, (42, 2): 10375, (42, 3): 10176, (42, 4): 10500, (43, 1): 10614, (43, 2): 9703, (43, 3): 10434, (43, 4): 10623}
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
    IMG = find("train_00000.png"); TEST = find("test_00000.png"); RGBO = pd.read_csv(find("test_rgb_order.csv") + "/test_rgb_order.csv")
    assert len(RGBO) == 14736 and (RGBO.order != "RGB").sum() == 4522
    pass  # k16: test images are read on purpose (pseudo-labelling allowed)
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

    def d4(x, v):  # log-polar view: v < 8 -> TTA (shift (v%4)*56, flip v>=4); v >= 8 -> training (shift (v-8)%224, flip (v-8)>=224)
        if v < 8: sh, fl = (v % 4) * 56, v >= 4
        else: sh, fl = (v - 8) % 224, (v - 8) >= 224
        x = torch.roll(x, sh, 3); return torch.flip(x, (3,)) if fl else x

    def to_input(px, views):
        x = torch.from_numpy(px).to(DEV).permute(0, 3, 1, 2).float().div_(255); x = (x - MEAN) / STD
        return torch.stack([d4(x[i:i + 1], int(v))[0] for i, v in enumerate(views)]).contiguous()

    SPEC = dict(ss=("convnext_tiny", (3, 3, 9, 3), (96, 192, 384, 768)), st=("convnext_tiny", (3, 3, 9, 3), (96, 192, 384, 768)), lpc=("convnext_tiny", (3, 3, 9, 3), (96, 192, 384, 768)), lph=("convnext_tiny", (3, 3, 9, 3), (96, 192, 384, 768)), lp=("convnext_tiny", (3, 3, 9, 3), (96, 192, 384, 768)), lpb=("convnext_base", (3, 3, 27, 3), (128, 256, 512, 1024)), cns=("convnext_small", (3, 3, 27, 3), (96, 192, 384, 768)), cnb=("convnext_base", (3, 3, 27, 3), (128, 256, 512, 1024)),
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

    TPX = {}

    def test_pixels():
        if "x" not in TPX:
            ro = RGBO if not SMOKE else RGBO.head(96); out = np.empty((len(ro), 224, 224, 3), np.uint8)
            for i, (id_, o) in enumerate(zip(ro.id, ro.order)):
                with Image.open(f"{TEST}/{id_}.png") as im: a = np.asarray(im.convert("RGB"))
                if o != "RGB": a = a[..., ["RGB".index(c) for c in "".join("RGB"[o.index(c)] for c in "RGB")]]
                out[i] = logpolar(a, "lp")
            TPX["x"], TPX["id"] = out, list(ro.id)
        return TPX["x"]

    def train(px, y, seed, epochs):
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed) if not SMOKE else None; rng = np.random.default_rng(seed)
        net = Net("st").to(DEV); opt = torch.optim.AdamW(net.groups(), weight_decay=.05); scaler = torch.amp.GradScaler("cuda", enabled=not SMOKE)
        steps = math.ceil(len(y) / 32); total = steps * epochs; hist = []
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / steps if s < steps else .5 * (1 + math.cos(math.pi * (s - steps) / (total - steps))))
        for ep in range(epochs):
            net.train(); t0 = time.time(); ls = 0.; order = rng.permutation(len(y))
            for j in range(0, len(y), 32):
                idx = np.sort(order[j:j + 32]); views = 8 + rng.integers(0, 448, len(idx)); opt.zero_grad(set_to_none=True)
                with torch.autocast(**AC):
                    loss = F.cross_entropy(net(to_input(px[idx], views)).float(), torch.from_numpy(y[idx]).to(DEV))
                assert torch.isfinite(loss), "nonfinite loss"
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); ls += loss.item() * len(idx)
            hist.append(dict(epoch=ep + 1, loss=ls / len(y), seconds=time.time() - t0)); print(gpu, seed, len(y), ep + 1, round(hist[-1]["loss"], 4), round(hist[-1]["seconds"]), flush=True)
        net.eval(); return net, hist

    def predict(net, px, views):
        P = np.zeros((len(px), 10))
        with torch.inference_mode(), torch.autocast(**AC):
            for j in range(0, len(px), 64):
                b = px[j:j + 64]
                for v in views: P[j:j + len(b)] += F.softmax(net(to_input(b, [v] * len(b))).float(), 1).cpu().numpy() / len(views)
        assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-4); return P

    def save(arm, seed, f, va, P, meta):
        out = f"{OUT}/{arm}_s{seed}"; os.makedirs(out, exist_ok=True)
        pr = va[["id", "label", "fold", "group"]].copy(); pr[PC] = P; pr.to_csv(f"{out}/fold{f}.csv.tmp", index=False)
        json.dump(dict(meta, arm=arm, seed=seed, fold=f, gpu="cpu-smoke" if SMOKE else torch.cuda.get_device_name(), torch=torch.__version__), open(f"{out}/fold{f}.json", "w"), indent=1, default=str)
        os.replace(f"{out}/fold{f}.csv.tmp", f"{out}/fold{f}.csv")

    S8 = find("BUNDLE8_INFO.json")

    def train_soft(px, y, tx, q, seed, steps, epochs):
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed) if not SMOKE else None; rng = np.random.default_rng(seed)
        net = Net("st").to(DEV); opt = torch.optim.AdamW(net.groups(), weight_decay=.05); scaler = torch.amp.GradScaler("cuda", enabled=not SMOKE)
        total = steps * epochs; hist = []
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / steps if s < steps else .5 * (1 + math.cos(math.pi * (s - steps) / (total - steps))))
        a0 = q.argmax(1); r0, p0 = (y == 0).mean(), max((a0 == 0).mean(), 1e-9); w0 = float(min(2., max(1., r0 / p0)))
        w = np.where(a0 == 0, w0, 1.); w /= w.sum(); qt = torch.from_numpy(q).to(DEV); order, pos, it = rng.permutation(len(y)), 0, 0
        for ep in range(epochs):
            net.train(); t0 = time.time(); ls = 0.
            for _ in range(steps):
                if pos + 16 > len(order): order, pos = rng.permutation(len(y)), 0
                ri = np.sort(order[pos:pos + 16]); pos += 16; pi = rng.choice(len(q), 16, p=w)
                lam = .5 * min(1., it / steps); it += 1; opt.zero_grad(set_to_none=True)
                xin = torch.cat([to_input(px[ri], 8 + rng.integers(0, 448, 16)), to_input(tx[pi], 8 + rng.integers(0, 448, 16))])
                with torch.autocast(**AC):
                    o = net(xin).float()
                lr_ = F.cross_entropy(o[:16], torch.from_numpy(y[ri]).to(DEV)); lp_ = -(qt[pi] * F.log_softmax(o[16:], 1)).sum(1).mean()
                loss = lr_ + lam * lp_
                assert torch.isfinite(loss), "nonfinite loss"
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); ls += loss.item()
            hist.append(dict(epoch=ep + 1, loss=ls / steps, seconds=time.time() - t0)); print(gpu, seed, "soft", ep + 1, round(hist[-1]["loss"], 4), round(hist[-1]["seconds"]), flush=True)
        net.eval(); return net, hist, w0

    def fit(arm, seed, f):
        if os.path.exists(f"{OUT}/lpss_s{seed}/fold{f}.csv"): return
        tr, va = d[d.fold.ne(f)].reset_index(drop=True), d[d.fold.eq(f)].reset_index(drop=True); assert set(tr.group).isdisjoint(va.group)
        px, y = pixels(list(tr.id), "lp"), tr.label.to_numpy(); vx = pixels(list(va.id), "lp").copy(); px = px.copy()
        z = np.load(f"{S8}/soft_s{seed}_f{f}.npz"); idx, q = z["idx"], z["q"].astype(np.float32)
        tx = test_pixels()
        if SMOKE: m = idx < len(tx); idx, q = idx[m], q[m]
        tsel = tx[idx]; steps = math.ceil((len(y) + (64 if SMOKE else K16_KEPT[(seed, f)])) / 32)
        stats = dict(kept=int(len(idx)), per_class=np.bincount(q.argmax(1), minlength=10).tolist(), steps_per_epoch=steps)
        print(gpu, "SOFT", seed, f, stats, flush=True)
        student, h, w0 = train_soft(px, y, tsel, q, seed, steps, 2 if SMOKE else 6)
        save("lpss", seed, f, va, predict(student, vx, range(8)), dict(role="soft_student", pseudo=stats, class0_weight=w0, T=1.5, threshold=.80, history=h))
        del student, tsel

    for arm, seed in RUNS:
        claim = f"{OUT}/claim_{arm}_s{seed}"
        try: os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError: continue
        for f in (1, 2, 3, 4):
            budget = 1.0 * 3600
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
    done = {f"{a}_s{s}": sorted(x for x in os.listdir(f"{OUT}/{a}_s{s}") if x.endswith(".csv")) if os.path.isdir(f"{OUT}/{a}_s{s}") else [] for a in ("lpss",) for _, s in RUNS}
    json.dump(dict(rc=rc, done=done, seconds=time.time() - T0), open(W + "/RESULT.json", "w"), indent=1); print("RESULT", rc, done, flush=True)
