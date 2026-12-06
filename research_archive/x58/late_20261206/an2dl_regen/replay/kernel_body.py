# ---------------- replay kernel body (members cnb / cnl / lp) ----------------
import hashlib, json, os, subprocess, sys, time
T0 = time.time(); W = "/kaggle/working"; OUT = W + "/out"


def find(name, sub=None):
    for root, _, files in os.walk("/kaggle/input", followlinks=True):
        if name in files and (sub is None or root.endswith(sub)): return root
    raise SystemExit("missing " + name + " " + str(sub))


def worker(gpu, jobs):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import numpy as np, pandas as pd, torch
    from PIL import Image
    from torch import nn
    from torch.nn import functional as F
    from scipy.ndimage import map_coordinates
    B = find("hp_convnext.py"); sys.path.insert(0, B); from hp_convnext import ConvNeXtTiny
    IMG = find("train_00000.png"); TEST = os.path.join(os.path.dirname(IMG), "test")
    sys.addaudithook(lambda e, a: (_ for _ in ()).throw(RuntimeError("COMPLIANCE test path " + a[0]))
                     if e == "open" and isinstance(a[0], str) and (os.path.realpath(a[0]).startswith(TEST + os.sep) or __import__("re").fullmatch(r"test_\d+\.png", os.path.basename(a[0]))) else None)
    DEV = torch.device("cuda"); AC = dict(device_type="cuda", dtype=torch.float16)
    MEAN = torch.tensor((0.485, 0.456, 0.406), device=DEV)[None, :, None, None]; STD = torch.tensor((0.229, 0.224, 0.225), device=DEV)[None, :, None, None]
    PC = [f"p{i}" for i in range(10)]
    SPEC = dict(lp=((3, 3, 9, 3), (96, 192, 384, 768)), cnb=((3, 3, 27, 3), (128, 256, 512, 1024)), cnl=((3, 3, 27, 3), (192, 384, 768, 1536)))
    _r = 1.5 * (128 / 1.5) ** (np.arange(224) / 223); _t = 2 * np.pi * np.arange(224) / 224
    LPY = 127.5 + _r[:, None] * np.sin(_t)[None]; LPX = 127.5 + _r[:, None] * np.cos(_t)[None]

    def prep(a, arm):  # uint8 256 -> uint8 224, exactly as the regen kernels
        if arm == "lp":
            a = a.astype(np.float32)
            return np.stack([map_coordinates(a[..., c], [LPY, LPX], order=1, mode="nearest") for c in range(3)], -1).clip(0, 255).round().astype(np.uint8)
        return np.asarray(Image.fromarray(a).resize((224, 224), Image.Resampling.BICUBIC))

    def view(x, v, arm):
        if arm == "lp":
            x = torch.roll(x, (v % 4) * 56, 3); return torch.flip(x, (3,)) if v >= 4 else x
        x = torch.rot90(x, v % 4, (2, 3)); return torch.flip(x, (3,)) if v >= 4 else x

    class Net(nn.Module):
        def __init__(self, arm):
            super().__init__(); dep, dim = SPEC[arm]; b = ConvNeXtTiny(dep, dim)
            self.stem, self.stages, self.head_norm = b.stem, b.stages, b.head.norm
            self.head = nn.Sequential(nn.Linear(b.num_features, 256), nn.GELU(), nn.Dropout(.3), nn.Linear(256, 10))

        def forward(self, x):
            return self.head(self.head_norm(self.stages(self.stem(x)).mean((2, 3), keepdim=True)).flatten(1))

    POST = Posterior()
    for arm, seed, fold in jobs:
        dst = f"{OUT}/{arm}_s{seed}_fold{fold}.npz"
        if os.path.exists(dst): continue
        src = find(f"fold{fold}.pt", f"{arm}_s{seed}")
        ref = pd.read_csv(f"{src}/fold{fold}.csv"); ids = ref.id.to_numpy(str); P0 = ref[PC].to_numpy()
        net = Net(arm); net.load_state_dict(torch.load(f"{src}/fold{fold}.pt", map_location="cpu", weights_only=True), strict=True); net.to(DEV).eval()

        def member(arrs):  # list of uint8 256x256x3 -> (n, 8 views, 10) probabilities
            px = np.stack([prep(a, arm) for a in arrs]); out = []
            with torch.inference_mode(), torch.autocast(**AC):
                for j in range(0, len(px), 64):
                    x = torch.from_numpy(px[j:j + 64]).to(DEV).permute(0, 3, 1, 2).float().div_(255); x = (x - MEAN) / STD
                    out.append(np.stack([F.softmax(net(view(x, v, arm)).float(), 1).cpu().numpy() for v in range(8)], 1))
            return np.concatenate(out)

        def load(i):
            with Image.open(f"{IMG}/{i}.png") as im: return np.asarray(im.convert("RGB"))

        err = float(np.abs(member([load(i) for i in ids[:64]]).mean(1) - P0[:64]).max()); print("REPRO", arm, seed, fold, err, flush=True)
        assert err < 5e-3, err
        n = len(ids); PR = np.zeros((6, 6, n)); PP = np.zeros((6, 3, n, 10)); BANK = np.zeros((6, 6, n, 8, 10), np.float16); t = time.time()
        for s in range(0, n, 16):
            jobs_, arrs = [], []
            for i in range(s, min(s + 16, n)):
                raw = load(ids[i])
                for vi, v in enumerate(VARIANTS):
                    img = variant(raw, ids[i], v); PR[vi, :, i] = POST(img)
                    for c in range(6): jobs_.append((i, vi, c)); arrs.append(img if c == 0 else permute(img, inverse(ORDERS[c])))
            probs = member(arrs); sc = {}
            for (i, vi, c), p in zip(jobs_, probs): sc.setdefault((i, vi), {})[c] = p; BANK[vi, c, i] = p
            for (i, vi), scored in sc.items(): PP[vi, :, i] = combine_conf(PR[vi, :, i], scored)
            if s % 160 == 0: print("S", arm, seed, fold, s, n, f"{time.time()-t:.0f}s", flush=True)
        assert np.abs(PP[0, 0] - P0).max() < 5e-3
        np.savez_compressed(dst + ".tmp.npz", ids=ids, label=ref.label.to_numpy(), group=ref.group.to_numpy(), fold=ref.fold.to_numpy(),
                            post=PR, prob=PP, bank=BANK, variants=np.array(VARIANTS), policies=np.array(POLICIES), orders=np.array(ORDERS))
        os.replace(dst + ".tmp.npz", dst); print("DONE", arm, seed, fold, f"{time.time()-t:.0f}s repro {err:.2e}", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    JOBS = [(a, s, f) for a, s in RUNS for f in (1, 2, 3, 4)]
    if len(sys.argv) > 1:
        g, n = int(sys.argv[1]), int(sys.argv[2]); worker(g, JOBS[g::n]); sys.exit(0)
    import torch
    n = max(1, torch.cuda.device_count()); SELF = globals().get("__file__")
    if SELF and os.path.exists(SELF):
        ps = [subprocess.Popen([sys.executable, "-u", SELF, str(g), str(n)]) for g in range(n)]; rc = [p.wait() for p in ps]
    else:
        worker(0, JOBS); rc = [0]
    json.dump(dict(rc=rc, done=sorted(os.listdir(OUT)), seconds=time.time() - T0), open(W + "/RESULT.json", "w"), indent=1); print("RESULT", rc, flush=True)
