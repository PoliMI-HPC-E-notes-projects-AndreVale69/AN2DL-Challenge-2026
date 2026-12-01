"""[k2: backbone scale arms cns=ConvNeXt-S, cnb=ConvNeXt-B, everything else identical to k1 base]
Kaggle T4x2 multi-seed arms for the D2_full recipe (HP/Dell research block 2026-11-30).

Same recipe as src/hp_wave12_asinh.py (DINOv3 ConvNeXt-Tiny, all stages trainable, 12 epochs, batch 32,
AdamW wd .05, LR groups 2e-5/5e-5/1e-3, 1-epoch warmup + cosine, random D4, 224 bicubic, 8-view D4 TTA),
run on Kaggle T4 so all arms share hardware and precision (fp16 autocast + GradScaler):
  base  : the recipe;  asinh : asinh-stretched input (HP single-seed +0.0035, Dell single-seed fail);
  wd01  : AdamW weight decay .01;  ep24 : 24 epochs.
Seeds 42/43/44, strict development folds 1-4 only (2,104 rows; fold 0 absent from the manifest and never
read); test images never opened (audit hook). No external data beyond the public DINOv3 weights already
used by the project. Outputs: OOF probabilities per (arm, seed, fold); scoring happens offline on HP/Dell.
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


RUNS = [(a, s) for s in (42, 43, 44) for a in ("swint", "clipb32")]
if os.environ.get("D2_RUNS"): RUNS = [(x.split(":")[0], int(x.split(":")[1])) for x in os.environ["D2_RUNS"].split(",")]


def worker(gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import numpy as np, pandas as pd, torch
    from PIL import Image
    from torch import nn
    from torch.nn import functional as F
    B = find("swin_tiny_patch4_window7_224.ms_in22k_ft_in1k.safetensors"); man = json.load(open(B + "/D2ARMS_MANIFEST.json"))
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

    def pixels(ids, asinh):
        key = (tuple(ids), asinh)
        if key not in cache:
            out = np.empty((len(ids), 224, 224, 3), np.uint8)
            for i, id_ in enumerate(ids):
                assert id_ in allowed, "non-strict id " + id_
                with Image.open(f"{IMG}/{id_}.png") as im: a = np.asarray(im.convert("RGB"))
                assert a.shape == (256, 256, 3)
                if asinh: a = asinh_u8(a)
                out[i] = np.asarray(Image.fromarray(a).resize((224, 224), Image.Resampling.BICUBIC))
            cache.clear(); cache[key] = out
        return cache[key]
    allowed = set(d.id)

    def d4(x, v):
        x = torch.rot90(x, v % 4, (2, 3)); return torch.flip(x, (3,)) if v >= 4 else x

    def to_input(px, views):
        x = torch.from_numpy(px).to(DEV).permute(0, 3, 1, 2).float().div_(255); x = (x - MEAN) / STD
        return torch.stack([d4(x[i:i + 1], int(v))[0] for i, v in enumerate(views)]).contiguous()

    SPEC = dict(base=("convnext_tiny", (3, 3, 9, 3), (96, 192, 384, 768)), cns=("convnext_small", (3, 3, 27, 3), (96, 192, 384, 768)), cnb=("convnext_base", (3, 3, 27, 3), (128, 256, 512, 1024)))

    import timm
    SPEC = dict(swint=("swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",), clipb32=("vit_base_patch32_clip_224.openai",))

    class Net(nn.Module):
        # Astra 6.2 diversity proposals (2026-11-30 night): different pretraining objectives from DINOv3.
        #  swint  : Swin-T, supervised IN-22k -> IN-1k (timm rev d80a6aa3); early = patch_embed + layers 0-2, late = layers.3 + norm
        #  clipb32: OpenAI CLIP ViT-B/32 image tower (timm rev a6f597a3, visual.* tensors of pytorch_model.bin
        #           sha256 bd41409c...), CLIP mean/std; early = embeddings + blocks 0-8, late = blocks 9-11 + norm
        # Pooled features (timm default pooling) -> D2-style head. LR 2e-5 early / 5e-5 late / 1e-3 head, as D2_full.
        def __init__(self, arm):
            super().__init__(); self.arm = arm
            if arm == "swint":
                self.b = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=0)
                from timm.models.swin_transformer import checkpoint_filter_fn
                from safetensors.torch import load_file  # int64 buffers (relative_position_index) need the real reader
                sd = checkpoint_filter_fn(load_file(f"{B}/{SPEC[arm][0]}.safetensors"), self.b)
                sd = {k: v for k, v in sd.items() if not k.startswith("head.fc")}
                self.late = lambda n: n.startswith("layers.3") or n.startswith("norm")
                self.renorm = None
            else:
                self.b = timm.create_model("vit_base_patch32_clip_224", pretrained=False, num_classes=0)
                from timm.models.vision_transformer import checkpoint_filter_fn
                sd = checkpoint_filter_fn(torch.load(f"{B}/{SPEC[arm][0]}.visual.pt", map_location="cpu", weights_only=True), self.b)
                sd = {k: v for k, v in sd.items() if not k.startswith("head")}
                self.late = lambda n: n.startswith("norm") or n.startswith("fc_norm") or any(n.startswith(f"blocks.{k}.") for k in (9, 10, 11))
                cm, cs = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
                self.renorm = (torch.tensor(cm).view(1, 3, 1, 1), torch.tensor(cs).view(1, 3, 1, 1))
            missing, unexpected = self.b.load_state_dict(sd, strict=False)
            assert not unexpected and all(k.startswith("head") for k in missing), (missing, unexpected)
            self.head = nn.Sequential(nn.Linear(self.b.num_features, 256), nn.GELU(), nn.Dropout(.3), nn.Linear(256, 10))

        def forward(self, x):
            if self.renorm is not None:  # input arrives ImageNet-normalised; convert to CLIP statistics
                m, s = (t.to(x.device, x.dtype) for t in self.renorm)
                x = ((x * STD + MEAN) - m) / s
            return self.head(self.b(x))

        def groups(self):
            lo = [p for n, p in self.b.named_parameters() if not self.late(n)]; hi = [p for n, p in self.b.named_parameters() if self.late(n)]
            return [dict(params=lo, lr=2e-5), dict(params=hi, lr=5e-5), dict(params=list(self.head.parameters()), lr=1e-3)]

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
                idx = order[j:j + 32]; views = rng.integers(0, 8, len(idx)); opt.zero_grad(set_to_none=True)
                with torch.autocast(**AC):
                    loss = F.cross_entropy(net(to_input(px[idx], views)).float(), torch.from_numpy(y[idx]).to(DEV))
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
        os.replace(f"{out}/fold{f}.csv.tmp", f"{out}/fold{f}.csv")

    for arm, seed in RUNS:
        claim = f"{OUT}/claim_{arm}_s{seed}"
        try: os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError: continue
        for f in (1, 2, 3, 4):
            budget = 2.0 * 700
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
