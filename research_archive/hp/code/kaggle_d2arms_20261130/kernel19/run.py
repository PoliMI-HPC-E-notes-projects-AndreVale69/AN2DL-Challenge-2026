"""[k19: DINOv2 ViT-L/14 'HP6-style' member probe (2026-12-02, user-approved Kaggle/HP/X58 night-after work)]
Hypothesis: a larger general-purpose backbone (official DINOv2 ViT-L/14, LVD-142M, Apache-2.0; general-purpose, not
space-specific) adapted with the HP6 recipe adds information the current members lack (all recent blend changes were
seed-count effects). Recipe = HP6 (DINOv2 ViT-B/14 last 6 of 12 blocks) transplanted: last 6 of 24 ViT-L blocks trainable,
frozen patch embed / earlier blocks / final norm, CLS token -> LayerNorm(no affine) -> Dropout .1 -> Linear(1024, 10);
AdamW wd .01, blocks lr 3e-5, head lr 1e-3, effective batch 32, 2 warmup epochs + cosine, 20 epochs, clip 1.0,
random C4 rotation training views, inference = mean softmax over the 4 rotations; 256 -> 224 bicubic, ImageNet norm.
Differences vs HP6: fp16 autocast (T4) instead of fp32, batch 32 without accumulation.
Strict development folds 1-4 only (fold 0 absent). Arm 'vl6', seeds 42-44; each fold model also predicts all 14,736 test
images (channel order corrected with the frozen bundle7 RGB posterior, C4 mean) so a 4-fold test ensemble is deployable
without a final fit. Test labels do not exist; test images are used for prediction only.
"""
import hashlib, json, math, os, subprocess, sys, time, zipfile
T0 = time.time(); DEADLINE = 11.2 * 3600
W = os.environ.get("KWORK", "/kaggle/working"); OUT = W + "/out"
RUNS = [("vl6", s) for s in (42, 43, 44)]
if os.environ.get("D2_RUNS"): RUNS = [(x.split(":")[0], int(x.split(":")[1])) for x in os.environ["D2_RUNS"].split(",")]
WSHA = "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def find(name):
    for root, _, files in os.walk(os.environ.get("KIN", "/kaggle/input"), followlinks=True):
        if name in files: return root
    raise SystemExit("missing " + name)


def worker(gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu); os.environ["XFORMERS_DISABLED"] = "1"
    import numpy as np, pandas as pd, torch
    from PIL import Image
    from torch import nn
    from torch.nn import functional as F
    B9 = find("dinov2_vitl14_pretrain.pth"); pkg = f"{W}/dinov2_pkg_{gpu}"
    if os.path.exists(f"{B9}/dinov2_pkg.zip"):  # local smoke: zip as uploaded; Kaggle auto-extracts dataset zips
        if not os.path.isdir(pkg): zipfile.ZipFile(f"{B9}/dinov2_pkg.zip").extractall(pkg)
    else:
        pkg = os.path.dirname(os.path.dirname(find("backbones.py"))); assert os.path.isfile(f"{pkg}/dinov2/hub/backbones.py"), pkg
    sys.path.insert(0, pkg); from dinov2.hub import backbones
    B = find("strict_development.csv"); d = pd.read_csv(B + "/strict_development.csv")
    assert len(d) == 2104 and d.group.nunique() == 2097 and set(d.fold) == {1, 2, 3, 4}, "strict population"
    IMG = find("train_00000.png"); TEST = find("test_00000.png"); RGBO = pd.read_csv(find("test_rgb_order.csv") + "/test_rgb_order.csv")
    assert len(RGBO) == 14736 and (RGBO.order != "RGB").sum() == 4522
    SMOKE = bool(os.environ.get("D2_SMOKE")); DEV = torch.device("cpu" if SMOKE else "cuda")
    AC = dict(device_type=DEV.type, dtype=torch.float16, enabled=not SMOKE)
    if SMOKE: d = d.groupby("fold").head(8).reset_index(drop=True)
    MEAN = np.array([.485, .456, .406], np.float32); STD = np.array([.229, .224, .225], np.float32); PC = [f"p{i}" for i in range(10)]
    if not SMOKE: assert sha(f"{B9}/dinov2_vitl14_pretrain.pth") == WSHA, "weight digest"
    SD = torch.load(f"{B9}/dinov2_vitl14_pretrain.pth", map_location="cpu", weights_only=True)

    def prep(a):
        x = np.asarray(Image.fromarray(a).resize((224, 224), Image.Resampling.BICUBIC), np.float32) / 255
        return ((x - MEAN) / STD).transpose(2, 0, 1)

    def dev_tensor(ids):
        out = np.empty((len(ids), 3, 224, 224), np.float16)
        for i, id_ in enumerate(ids):
            with Image.open(f"{IMG}/{id_}.png") as im: a = np.asarray(im.convert("RGB"))
            assert a.shape == (256, 256, 3); out[i] = prep(a)
        return out
    allx = dev_tensor(list(d.id)); pos = {k: i for i, k in enumerate(d.id)}
    TX = {}

    def test_tensor():
        if "x" not in TX:
            ro = RGBO if not SMOKE else RGBO.head(16); out = np.empty((len(ro), 3, 224, 224), np.float16)
            for i, (id_, o) in enumerate(zip(ro.id, ro.order)):
                with Image.open(f"{TEST}/{id_}.png") as im: a = np.asarray(im.convert("RGB"))
                if o != "RGB": a = a[..., ["RGB".index(c) for c in "".join("RGB"[o.index(c)] for c in "RGB")]]
                out[i] = prep(a)
            TX["x"], TX["id"] = out, list(ro.id)
        return TX["x"]

    class Net(nn.Module):
        def __init__(self):
            super().__init__(); m = backbones.dinov2_vitl14(pretrained=False); m.load_state_dict(SD, strict=True)
            assert len(m.blocks) == 24 and m.embed_dim == 1024 and m.num_register_tokens == 0
            m.requires_grad_(False)
            for b in m.blocks[-6:]: b.requires_grad_(True)
            self.m = m; self.head = nn.Sequential(nn.LayerNorm(1024, elementwise_affine=False), nn.Dropout(.1), nn.Linear(1024, 10))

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

    def to_dev(a): return torch.from_numpy(a).to(DEV).float()

    def train(x, y, seed, epochs):
        torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
        net = Net().to(DEV); blocks = [p for b in net.m.blocks[-6:] for p in b.parameters()]
        assert {id(p) for p in blocks} | {id(p) for p in net.head.parameters()} == {id(p) for p in net.parameters() if p.requires_grad}
        opt = torch.optim.AdamW([dict(params=blocks, lr=3e-5), dict(params=list(net.head.parameters()), lr=1e-3)], weight_decay=.01)
        scaler = torch.amp.GradScaler("cuda", enabled=not SMOKE); bs = 8 if SMOKE else 32
        upd = math.ceil(len(y) / bs); warm = 2 * upd; total = epochs * upd
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else .5 * (1 + math.cos(math.pi * min(1, (s - warm) / max(1, total - warm)))))
        hist = []
        for ep in range(epochs):
            net.train(); t0 = time.time(); ls = 0.; order = rng.permutation(len(y))
            for j in range(0, len(y), bs):
                idx = order[j:j + bs]; xb = to_dev(x[idx])
                rots = rng.integers(0, 4, len(idx)); xb = torch.stack([torch.rot90(xb[i], int(r), (-2, -1)) for i, r in enumerate(rots)])
                opt.zero_grad(set_to_none=True)
                with torch.autocast(**AC):
                    loss = F.cross_entropy(net(xb).float(), torch.from_numpy(y[idx]).to(DEV))
                assert torch.isfinite(loss), "nonfinite loss"
                scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.)
                scaler.step(opt); scaler.update(); sched.step(); ls += loss.item() * len(idx)
            hist.append(dict(epoch=ep + 1, loss=ls / len(y), seconds=time.time() - t0)); print(gpu, seed, ep + 1, round(hist[-1]["loss"], 4), round(hist[-1]["seconds"]), flush=True)
        net.eval(); return net, hist

    def predict(net, x):
        P = np.zeros((len(x), 10))
        with torch.inference_mode(), torch.autocast(**AC):
            for j in range(0, len(x), 64):
                xb = to_dev(x[j:j + 64])
                for r in range(4): P[j:j + len(xb)] += F.softmax(net(torch.rot90(xb, r, (-2, -1))).float(), 1).cpu().numpy() / 4
        assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-4); return P

    def fit(arm, seed, f):
        out = f"{OUT}/{arm}_s{seed}"
        if os.path.exists(f"{out}/test_fold{f}.npy"): return
        os.makedirs(out, exist_ok=True)
        tr, va = d[d.fold.ne(f)].reset_index(drop=True), d[d.fold.eq(f)].reset_index(drop=True); assert set(tr.group).isdisjoint(va.group)
        x, y = allx[[pos[i] for i in tr.id]], tr.label.to_numpy().astype(np.int64)
        net, h = train(x, y, seed, 2 if SMOKE else 20)
        pr = va[["id", "label", "fold", "group"]].copy(); pr[PC] = predict(net, allx[[pos[i] for i in va.id]]); pr.to_csv(f"{out}/fold{f}.csv.tmp", index=False)
        json.dump(dict(arm=arm, seed=seed, fold=f, history=h, weight_sha256=WSHA, gpu="cpu-smoke" if SMOKE else torch.cuda.get_device_name(), torch=torch.__version__), open(f"{out}/fold{f}.json", "w"), indent=1)
        os.replace(f"{out}/fold{f}.csv.tmp", f"{out}/fold{f}.csv")
        Pt = predict(net, test_tensor()); np.save(f"{out}/test_fold{f}.npy.tmp.npy", Pt.astype(np.float32)); os.replace(f"{out}/test_fold{f}.npy.tmp.npy", f"{out}/test_fold{f}.npy")
        if not os.path.exists(f"{OUT}/test_ids.csv"): pd.DataFrame(dict(id=TX["id"])).to_csv(f"{OUT}/test_ids.csv", index=False)
        del net; torch.cuda.empty_cache() if not SMOKE else None

    for arm, seed in RUNS:
        claim = f"{OUT}/claim_{arm}_s{seed}"
        try: os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError: continue
        for f in (1, 2, 3, 4):
            if time.time() - T0 > DEADLINE - 0.6 * 3600: print("DEADLINE skip", arm, seed, f, flush=True); break
            fit(arm, seed, f)


if __name__ == "__main__":
    if len(sys.argv) > 1: worker(int(sys.argv[1])); sys.exit(0)
    os.makedirs(OUT, exist_ok=True)
    import torch
    n = max(1, torch.cuda.device_count()); print("GPUs", [torch.cuda.get_device_name(i) for i in range(n)], flush=True)
    SELF = globals().get("__file__")
    if SELF and os.path.exists(SELF):
        ps = [subprocess.Popen([sys.executable, "-u", SELF, str(g)]) for g in range(n)]; rc = [p.wait() for p in ps]
    else:
        print("no __file__: single-GPU in-process", flush=True); worker(0); rc = [0]
    done = {f"{a}_s{s}": sorted(os.listdir(f"{OUT}/{a}_s{s}")) if os.path.isdir(f"{OUT}/{a}_s{s}") else [] for a, s in RUNS}
    json.dump(dict(rc=rc, done=done, seconds=time.time() - T0), open(W + "/RESULT.json", "w"), indent=1); print("RESULT", rc, done, flush=True)
