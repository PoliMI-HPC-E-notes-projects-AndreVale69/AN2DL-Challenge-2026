"""[k10: Astra 6.2 high-effort ideas #3/#4 on ConvNeXt-L, 2026-12-01]
One standard D2_full ConvNeXt-L run per (seed, fold) (12 epochs, 224, batch 32, LR groups 2e-5/5e-5/1e-3, warmup+cosine,
random D4, 8-view D4 TTA), and from the SAME run five paired OOF variants:
  l12   : epoch-12 weights (the production recipe)
  lep8  : epoch-8 weights            lswa : uniform average of epoch 8/10/12 weights (ConvNeXt has LayerNorm only, no BN recalibration)
  lc224 : +3 epochs at 224 from epoch 12, LRs x0.25, cosine to 0, no warmup (control)
  lc288 : identical continuation at 288 px (bicubic 256->288), predicted at 288 (2x16 grad accumulation for memory)
Seeds 42-45, strict development folds 1-4 only (fold 0 absent, never read); test images never opened (audit hook).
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


RUNS = [("cnl", s) for s in (42, 43, 44, 45)]
VARIANTS = ("l12", "lep8", "lswa", "lc224", "lc288")
if os.environ.get("D2_RUNS"): RUNS = [(x.split(":")[0], int(x.split(":")[1])) for x in os.environ["D2_RUNS"].split(",")]


def worker(gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import numpy as np, pandas as pd, torch
    from PIL import Image
    from torch import nn
    from torch.nn import functional as F
    B = find("D2ARMS_MANIFEST.json"); man = json.load(open(B + "/D2ARMS_MANIFEST.json"))
    for n, h in man.items(): assert sha(f"{B}/{n}") == h, "bundle digest " + n
    sys.path.insert(0, B); from hp_convnext import ConvNeXtTiny, read_safetensors
    IMG = find("train_00000.png"); TEST = os.path.join(os.path.dirname(IMG), "test")
    sys.addaudithook(lambda e, a: (_ for _ in ()).throw(RuntimeError("COMPLIANCE test path " + a[0]))
                     if e == "open" and isinstance(a[0], str) and (os.path.realpath(a[0]).startswith(TEST + os.sep) or __import__("re").fullmatch(r"test_\d+\.png", os.path.basename(a[0]))) else None)
    d = pd.read_csv(B + "/strict_development.csv")
    assert len(d) == 2104 and d.group.nunique() == 2097 and set(d.fold) == {1, 2, 3, 4}, "strict population"
    SMOKE = bool(os.environ.get("D2_SMOKE")); DEV = torch.device("cpu" if SMOKE else "cuda"); torch.backends.cudnn.benchmark = True
    AC = dict(device_type=DEV.type, dtype=torch.float16, enabled=not SMOKE)
    if SMOKE: d = d.groupby("fold").head(8).reset_index(drop=True)
    MEAN = torch.tensor((0.485, 0.456, 0.406), device=DEV)[None, :, None, None]; STD = torch.tensor((0.229, 0.224, 0.225), device=DEV)[None, :, None, None]
    PC = [f"p{i}" for i in range(10)]
    cache = {}

    def asinh_u8(a):
        a = a.astype(np.float64); s = np.arcsinh((a - np.median(a)) / (a.std() + 1e-6) * 3)
        return (255 * (s - s.min()) / (np.ptp(s) + 1e-9)).astype(np.uint8)

    def pixels(ids, asinh, size=224):
        key = (tuple(ids), asinh, size)
        if key not in cache:
            out = np.empty((len(ids), size, size, 3), np.uint8)
            for i, id_ in enumerate(ids):
                assert id_ in allowed, "non-strict id " + id_
                with Image.open(f"{IMG}/{id_}.png") as im: a = np.asarray(im.convert("RGB"))
                assert a.shape == (256, 256, 3)
                out[i] = np.asarray(Image.fromarray(a).resize((size, size), Image.Resampling.BICUBIC))
            if len(cache) >= 4: cache.pop(next(iter(cache)))
            cache[key] = out
        return cache[key]
    allowed = set(d.id)

    def d4(x, v):
        x = torch.rot90(x, v % 4, (2, 3)); return torch.flip(x, (3,)) if v >= 4 else x

    def to_input(px, views):
        x = torch.from_numpy(px).to(DEV).permute(0, 3, 1, 2).float().div_(255); x = (x - MEAN) / STD
        return torch.stack([d4(x[i:i + 1], int(v))[0] for i, v in enumerate(views)]).contiguous()

    SPEC = dict(cns=("convnext_small", (3, 3, 27, 3), (96, 192, 384, 768)), cnb=("convnext_base", (3, 3, 27, 3), (128, 256, 512, 1024)),
                cnl=("convnext_large", (3, 3, 27, 3), (192, 384, 768, 1536)))  # 2026-11-30 night: DINOv3 ConvNeXt-L, rev 0f8b496d

    if SMOKE and os.environ.get("D2_SMOKE_TINY"): SPEC["cnl"] = ("convnext_tiny", (3, 3, 9, 3), (96, 192, 384, 768))  # smoke-only (HP RAM)

    class Net(nn.Module):
        def __init__(self, arm):
            super().__init__(); name, dep, dim = SPEC[arm]; b = ConvNeXtTiny(dep, dim)
            fn = f"{name}.dinov3_lvd1689m.model.safetensors"; b.load_state_dict(read_safetensors(f"{find(fn)}/{fn}"), strict=True)
            self.stem, self.stages, self.head_norm = b.stem, b.stages, b.head.norm
            self.head = nn.Sequential(nn.Linear(b.num_features, 256), nn.GELU(), nn.Dropout(.3), nn.Linear(256, 10))

        def forward(self, x):
            return self.head(self.head_norm(self.stages(self.stem(x)).mean((2, 3), keepdim=True)).flatten(1))

        def groups(self):
            g = [dict(params=list(p.parameters()), lr=r) for p, r in zip([self.stem, *self.stages], [2e-5] * 4 + [5e-5])]
            return g + [dict(params=list(self.head_norm.parameters()), lr=5e-5), dict(params=list(self.head.parameters()), lr=1e-3)]

    import copy

    def predict(net, va, size):
        net.eval(); vx = pixels(list(va.id), False, size); P = np.zeros((len(va), 10))
        with torch.inference_mode(), torch.autocast(**AC):
            for j in range(0, len(va), 32):
                b = vx[j:j + 32]
                for v in range(8): P[j:j + len(b)] += F.softmax(net(to_input(b, [v] * len(b))).float(), 1).cpu().numpy() / 8
        assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-4)
        return P

    def train(net, opt, sched, scaler, px, y, epochs, rng, acc, tag, snap=None):
        hist = []; n = len(y)
        for ep in range(epochs):
            net.train(); t0 = time.time(); ls = 0.; order = rng.permutation(n)
            for j in range(0, n, 32):
                idx = order[j:j + 32]; views = rng.integers(0, 8, len(idx)); opt.zero_grad(set_to_none=True)
                for k in range(acc):
                    sub = idx[k::acc]; vs = views[k::acc]
                    if len(sub) == 0: continue
                    with torch.autocast(**AC):
                        loss = F.cross_entropy(net(to_input(px[sub], vs)).float(), torch.from_numpy(y[sub]).to(DEV))
                    assert torch.isfinite(loss), "nonfinite loss"
                    scaler.scale(loss * len(sub) / len(idx)).backward(); ls += loss.item() * len(sub)
                scaler.step(opt); scaler.update(); sched.step()
            hist.append(dict(epoch=ep + 1, loss=ls / n, seconds=time.time() - t0))
            print(gpu, tag, ep + 1, round(hist[-1]["loss"], 4), round(hist[-1]["seconds"]), flush=True)
            if snap is not None and ep + 1 in snap: snap[ep + 1] = {k: v.detach().float().cpu().clone() for k, v in net.state_dict().items()}
        return hist

    def save(name, seed, f, va, P, meta):
        out = f"{OUT}/{name}_s{seed}"; os.makedirs(out, exist_ok=True)
        pr = va[["id", "label", "fold", "group"]].copy(); pr[PC] = P; pr.to_csv(f"{out}/fold{f}.csv.tmp", index=False)
        json.dump(meta, open(f"{out}/fold{f}.json", "w"), indent=1); os.replace(f"{out}/fold{f}.csv.tmp", f"{out}/fold{f}.csv")

    def fit(arm, seed, f):
        if all(os.path.exists(f"{OUT}/{v}_s{seed}/fold{f}.csv") for v in VARIANTS): return
        epochs = 2 if SMOKE else 12; ce = 1 if SMOKE else 3; snaps = (1, 2) if SMOKE else (8, 10, 12)
        tr, va = d[d.fold.ne(f)].reset_index(drop=True), d[d.fold.eq(f)].reset_index(drop=True)
        assert set(tr.group).isdisjoint(va.group)
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed) if not SMOKE else None; rng = np.random.default_rng(seed)
        net = Net(arm).to(DEV); opt = torch.optim.AdamW(net.groups(), weight_decay=.05); scaler = torch.amp.GradScaler("cuda", enabled=not SMOKE)
        steps = math.ceil(len(tr) / 32); total = steps * epochs
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / steps if s < steps else .5 * (1 + math.cos(math.pi * (s - steps) / (total - steps))))
        y = tr.label.to_numpy(); snap = {e: None for e in snaps}
        hist = train(net, opt, sched, scaler, pixels(list(tr.id), False, 224), y, epochs, rng, 1, f"cnl s{seed} f{f}", snap)
        meta = dict(backbone=SPEC[arm][0], seed=seed, fold=f, epochs=epochs, history=hist, gpu="cpu-smoke" if SMOKE else torch.cuda.get_device_name(), torch=torch.__version__)
        e12 = snap[snaps[-1]]
        net.load_state_dict(e12); save("l12", seed, f, va, predict(net, va, 224), dict(meta, variant="l12"))
        net.load_state_dict(snap[snaps[0]]); save("lep8", seed, f, va, predict(net, va, 224), dict(meta, variant="lep8", epoch=snaps[0]))
        avg = {k: sum(snap[e][k] for e in snaps) / len(snaps) for k in e12}
        net.load_state_dict(avg); save("lswa", seed, f, va, predict(net, va, 224), dict(meta, variant="lswa", epochs_avg=list(snaps)))
        del avg
        for name, size, acc in (("lc224", 224, 1), ("lc288", 288, 2)):
            net.load_state_dict(e12); torch.manual_seed(seed + 1000); r2 = np.random.default_rng(seed + 1000)
            g = net.groups()
            for q in g: q["lr"] *= .25
            o2 = torch.optim.AdamW(g, weight_decay=.05); s2t = steps * ce; sc2 = torch.amp.GradScaler("cuda", enabled=not SMOKE)
            sch2 = torch.optim.lr_scheduler.LambdaLR(o2, lambda s: .5 * (1 + math.cos(math.pi * min(s, s2t) / s2t)))
            h2 = train(net, o2, sch2, sc2, pixels(list(tr.id), False, size), y, ce, r2, acc, f"{name} s{seed} f{f}")
            save(name, seed, f, va, predict(net, va, size), dict(meta, variant=name, cont_epochs=ce, size=size, lr_mult=.25, cont_history=h2))
            del o2
        del net, opt, snap; torch.cuda.empty_cache() if not SMOKE else None

    for arm, seed in RUNS:
        claim = f"{OUT}/claim_{arm}_s{seed}"
        try: os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError: continue
        for f in (1, 2, 3, 4):
            budget = 2.0 * 3600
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
    done = {f"{v}_s{s}": sorted(x for x in os.listdir(f"{OUT}/{v}_s{s}") if x.endswith(".csv")) if os.path.isdir(f"{OUT}/{v}_s{s}") else [] for v in VARIANTS for _, s in RUNS}
    json.dump(dict(rc=rc, done=done, seconds=time.time() - T0), open(W + "/RESULT.json", "w"), indent=1); print("RESULT", rc, done, flush=True)
