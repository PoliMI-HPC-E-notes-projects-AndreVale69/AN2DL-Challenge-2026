"""[H3 arc = Wave 7 multi-subcentre angular head (PREREG_WAVE7.md), derived from dms_train.py arm dmc]
[original DMS pilot, 2026-12-05 ~21:45 CET; predeclared before any training result]  Dense Morphology Supervision on the k11 LP ConvNeXt-T.
Hypothesis (Deep Research H1 / Astra): supervising stage-2 (28x28, 192 ch) features with label-free, image-derived local
arm geometry (orientation = pitch in log-polar coordinates, ridge strength, continuation; dms_targets.py, qualified on
synthetic spirals T1-T4 PASS) improves the encoder features used by the ordinary 10-class head.
NOTE: the predeclared real-data conditional-NLL gate (qualify_real.py) FAILED (dNLL<0 for 6v7 and 0v7 as stacked scalars;
geometry alone AUROC .80/.81, not explained by brightness/size/shape). This pilot is an exploratory override (cheap, idle
machines); its own evaluation rule below is unchanged.
Arms (identical code path, initialisation, batches, views, dropout draws):
  dmc = control: dense head Conv1x1(192->64)-GELU-Conv1x1(64->4) built and evaluated, loss weight 0
  dms = CE10 + 0.15*L_orient + 0.05*L_ridge + 0.05*L_cont   (coefficients from the research report, fixed, no search)
    L_orient = sum w_o (1 - qhat.q) / sum w_o   (doubled-angle unit vectors; w_o = |pooled w*q|)
    L_ridge, L_cont = SmoothL1(sigmoid(pred), target) averaged over galaxy-support cells
  Targets in the exact k11 log-polar frame, transformed with the SAME circular theta-shift / theta-flip as the image view
  (flip negates the sin2a channel), then 8x8 average-pooled to 28x28.
Everything else = k11 LP recipe as dell_lpaux.py: DINOv3 ConvNeXt-T (bundle1), head 768-256-GELU-Drop.3-10, AdamW wd .05,
lrs stem/stages 2e-5 x4 + 5e-5, head_norm 5e-5, head 1e-3 (dense head 1e-3), batch 32 (micro-batches on 4 GB GPUs; ConvNeXt
has no BatchNorm so accumulation is exact), 12 epochs, 1 warmup epoch + cosine, views 8..455, 8-view TTA with the 10-class
head only. Backends: Dell XPU bf16 autocast; CUDA fp16 autocast + GradScaler. Pairs are matched within a machine.
Evaluation (score_dms.py): LP slot s swapped inside deployed 13b; seed-42 advance rule = matched d>0 and >=3/4 folds;
promotion = team 3-seed rule. Usage: dms_train.py {dmc|dms} SEED [FOLDS]
"""
import json, math, os, sys, time, hashlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from dms_targets import dense_targets
BUNDLE = Path(os.environ["DMS_BUNDLE"]); IMG = Path(os.environ["DMS_IMG"]); OUT = Path(os.environ.get("DMS_OUT", HERE / "out")); OUT.mkdir(exist_ok=True)
MB = int(os.environ.get("DMS_MB", "32")); SMOKE = bool(os.environ.get("DMS_SMOKE")); EPOCHS = int(os.environ.get("DMS_EPOCHS", 12))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def _tgt(i):
    with Image.open(IMG / f"{i}.png") as im: a = np.asarray(im.convert("RGB"))
    return dense_targets(a)[[0, 1, 2, 3, 4, 5]].astype(np.float16)


def k11_view(a):
    from scipy.ndimage import map_coordinates
    _r = 1.5 * (128 / 1.5) ** (np.arange(224) / 223); _t = 2 * np.pi * np.arange(224) / 224
    LPY = 127.5 + _r[:, None] * np.sin(_t)[None]; LPX = 127.5 + _r[:, None] * np.cos(_t)[None]; a = a.astype(np.float32)
    return np.stack([map_coordinates(a[..., c], [LPY, LPX], order=1, mode="nearest") for c in range(3)], -1).clip(0, 255).round().astype(np.uint8)


def main():
    arm, seed = sys.argv[1], int(sys.argv[2]); folds = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1, 2, 3, 4]
    assert arm == "arc"; LAM = 0.; S_ARC, M_ARC, K_ARC = 30., .15, 3
    if torch.xpu.is_available(): DEV = torch.device("xpu"); AC = dict(device_type="xpu", dtype=torch.bfloat16); scaler = None
    else: DEV = torch.device("cuda"); AC = dict(device_type="cuda", dtype=torch.float16); scaler = torch.amp.GradScaler()
    torch.set_num_threads(6)
    man = json.load(open(BUNDLE / "D2ARMS_MANIFEST.json"))
    for n, h in man.items(): assert sha(BUNDLE / n) == h, "bundle digest " + n
    sys.path.insert(0, str(BUNDLE)); from hp_convnext import ConvNeXtTiny, read_safetensors
    d = pd.read_csv(BUNDLE / "strict_development.csv")
    assert len(d) == 2104 and d.group.nunique() == 2097 and set(d.fold) == {1, 2, 3, 4}, "strict population"
    if SMOKE: d = d.groupby("fold").head(40).reset_index(drop=True)
    tc = OUT / f"targets{'_smoke' if SMOKE else ''}.npy"
    if not tc.exists():
        with Pool(int(os.environ.get("DMS_PROCS", "8"))) as p: TG = np.stack(p.map(_tgt, list(d.id), chunksize=8))
        np.save(str(tc) + ".tmp.npy", TG); os.replace(str(tc) + ".tmp.npy", tc)
    TG = np.load(tc, mmap_mode="r"); assert TG.shape == (len(d), 6, 224, 224); pos = {i: k for k, i in enumerate(d.id)}
    MEAN = torch.tensor((0.485, 0.456, 0.406), device=DEV)[None, :, None, None]; STD = torch.tensor((0.229, 0.224, 0.225), device=DEV)[None, :, None, None]
    PC = [f"p{i}" for i in range(10)]
    RAW = {}
    for i in d.id:
        with Image.open(IMG / f"{i}.png") as im: RAW[i] = np.asarray(im.convert("RGB"))

    def d4(x, v):  # k11 verbatim; also used for the target maps (dim 3 = theta)
        if v < 8: sh, fl = (v % 4) * 56, v >= 4
        else: sh, fl = (v - 8) % 224, (v - 8) >= 224
        x = torch.roll(x, sh, 3); return (torch.flip(x, (3,)), True) if fl else (x, False)

    def to_input(px, views):
        x = torch.from_numpy(px).to(DEV).permute(0, 3, 1, 2).float().div_(255); x = (x - MEAN) / STD
        return torch.stack([d4(x[i:i + 1], int(v))[0][0] for i, v in enumerate(views)]).contiguous()

    def to_target(ix, views):
        t = torch.from_numpy(np.ascontiguousarray(TG[ix])).to(DEV).float(); out = []
        for k, v in enumerate(views):
            z, fl = d4(t[k:k + 1], int(v))
            if fl: z = z * torch.tensor([1, -1, 1, 1, 1, 1], device=DEV, dtype=z.dtype)[None, :, None, None]
            out.append(z[0])
        return F.avg_pool2d(torch.stack(out), 8)  # (B,6,28,28)

    class Net(nn.Module):  # k11 verbatim + training-only dense head on stages[1] (28x28, 192 ch)
        def __init__(self):
            super().__init__(); b = ConvNeXtTiny((3, 3, 9, 3), (96, 192, 384, 768))
            b.load_state_dict(read_safetensors(str(BUNDLE / "convnext_tiny.dinov3_lvd1689m.model.safetensors")), strict=True)
            self.stem, self.stages, self.head_norm = b.stem, b.stages, b.head.norm
            self.head = nn.Sequential(nn.Linear(b.num_features, 256), nn.GELU(), nn.Dropout(.3))  # H3: embedding z
            self.sub = nn.Parameter(torch.randn(10, K_ARC, 256) * .05)  # H3: K subcentres per class
            self.dense = nn.Sequential(nn.Conv2d(192, 64, 1), nn.GELU(), nn.Conv2d(64, 4, 1))

        def trunk(self, x):
            x = self.stages[0](self.stem(x)); m = self.stages[1](x); x = self.stages[3](self.stages[2](m))
            return self.head_norm(x.mean((2, 3), keepdim=True)).flatten(1), m

        def cosmax(self, z):
            c = torch.einsum("bd,ckd->bck", F.normalize(z.float(), dim=1), F.normalize(self.sub.float(), dim=2)); return c.max(2)

        def forward(self, x): return S_ARC * self.cosmax(self.head(self.trunk(x)[0]))[0]

        def groups(self):
            g = [dict(params=list(p.parameters()), lr=r) for p, r in zip([self.stem, *self.stages], [2e-5] * 4 + [5e-5])]
            return g + [dict(params=list(self.head_norm.parameters()), lr=5e-5), dict(params=list(self.head.parameters()) + [self.sub], lr=1e-3),
                        dict(params=list(self.dense.parameters()), lr=1e-3)]

    out = OUT / f"{arm}_s{seed}"; out.mkdir(parents=True, exist_ok=True)
    for f in folds:
        if (out / f"fold{f}.csv").exists(): continue
        tr, va = d[d.fold.ne(f)].reset_index(drop=True), d[d.fold.eq(f)].reset_index(drop=True); assert set(tr.group).isdisjoint(va.group)
        tix = np.array([pos[i] for i in tr.id])
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        if DEV.type == "xpu": torch.xpu.manual_seed_all(seed)
        else: torch.cuda.manual_seed_all(seed)
        net = Net().to(DEV); opt = torch.optim.AdamW(net.groups(), weight_decay=.05)
        steps = math.ceil(len(tr) / 32); total = steps * EPOCHS
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / steps if s < steps else .5 * (1 + math.cos(math.pi * (s - steps) / (total - steps))))
        px = np.stack([k11_view(RAW[i]) for i in tr.id]); y = tr.label.to_numpy(); hist = []; T0 = time.time()
        ck = out / f"fold{f}_resume.pt"
        if ck.exists():
            st = torch.load(ck, map_location="cpu", weights_only=False)
            net.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); rng.bit_generator.state = st["rng"]
            torch.set_rng_state(st["torch"]); (torch.xpu if DEV.type == "xpu" else torch.cuda).set_rng_state(st["dev"]); hist = st["hist"]
            if scaler is not None and st.get("scaler"): scaler.load_state_dict(st["scaler"])
            print("RESUME", arm, seed, f, len(hist), flush=True)
        for ep in range(len(hist), EPOCHS):
            net.train(); t0 = time.time(); ls = lo_s = 0.; order = rng.permutation(len(tr))
            for j in range(0, len(tr), 32):
                idx = order[j:j + 32]; views = 8 + rng.integers(0, 448, len(idx)); n = len(idx); opt.zero_grad(set_to_none=True)
                T = to_target(tix[idx], views)  # full-batch targets -> exact full-batch denominators
                wq = T[:, :2]; w_o = wq.norm(dim=1); q = wq / w_o.clamp_min(1e-8)[:, None]; sup = (T[:, 5] > .5).float()
                d_o, d_s = w_o.sum().clamp_min(1e-6), sup.sum().clamp_min(1.)
                lsum = losum = 0.
                for k in range(0, n, MB):
                    sl = slice(k, k + MB); xb = to_input(px[idx[sl]], views[sl]); yb = torch.from_numpy(y[idx[sl]]).to(DEV)
                    with torch.autocast(**AC):
                        z, m = net.trunk(xb); emb = net.head(z); pr = net.dense(m)
                    cm = net.cosmax(emb)[0]; cy = cm.gather(1, yb[:, None]).clamp(-1 + 1e-6, 1 - 1e-6)
                    lg = S_ARC * cm.scatter(1, yb[:, None], torch.cos(torch.acos(cy) + M_ARC))
                    pr = pr.float(); qh = F.normalize(pr[:, :2], dim=1)
                    l_o = (w_o[sl] * (1 - (qh * q[sl]).sum(1))).sum() / d_o
                    l_r = (F.smooth_l1_loss(pr[:, 2].sigmoid(), T[sl, 3], reduction="none") * sup[sl]).sum() / d_s
                    l_c = (F.smooth_l1_loss(pr[:, 3].sigmoid(), T[sl, 4], reduction="none") * sup[sl]).sum() / d_s
                    ce = F.cross_entropy(lg.float(), yb, reduction="sum") / n
                    aux = .15 * l_o + .05 * l_r + .05 * l_c
                    loss = ce + LAM * aux
                    assert torch.isfinite(loss), "nonfinite loss"
                    (scaler.scale(loss) if scaler else loss).backward(); lsum += float(ce) * n; losum += float(aux)
                if scaler: scaler.step(opt); scaler.update()
                else: opt.step()
                sched.step(); ls += lsum; lo_s += losum
            hist.append(dict(epoch=ep + 1, ce=ls / len(tr), aux=lo_s / steps, seconds=time.time() - t0)); print("TRAIN", arm, seed, f, hist[-1], flush=True)
            torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), rng=rng.bit_generator.state, torch=torch.get_rng_state(),
                            dev=(torch.xpu if DEV.type == "xpu" else torch.cuda).get_rng_state(), hist=hist, scaler=scaler.state_dict() if scaler else None), str(ck) + ".tmp")
            os.replace(str(ck) + ".tmp", ck)
        net.eval(); occ = []; vx = np.stack([k11_view(RAW[i]) for i in va.id]); P = np.zeros((len(va), 10))
        with torch.inference_mode(), torch.autocast(**AC):
            for j in range(0, len(va), 32):
                b = vx[j:j + 32]
                for v in range(8): P[j:j + len(b)] += F.softmax(net(to_input(b, [v] * len(b))).float(), 1).cpu().numpy() / 8
                ks = net.cosmax(net.head(net.trunk(to_input(b, [0] * len(b)))[0]))[1].cpu().numpy()  # H3 diagnostic: winning subcentre, view 0
                occ.extend(ks[np.arange(len(b)), va.label.values[j:j + len(b)]].tolist())
        assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-4)
        torch.save(net.state_dict(), out / f"fold{f}_model.pt")
        pr_ = va[["id", "label", "fold", "group"]].copy(); pr_[PC] = P; pr_.to_csv(out / f"fold{f}.csv.tmp", index=False)
        json.dump(dict(arm=arm, seed=seed, fold=f, lam=LAM, epochs=EPOCHS, mb=MB, smoke=SMOKE, history=hist, train_seconds=time.time() - T0,
                       device=str(DEV), gpu=(torch.xpu.get_device_name() if DEV.type == "xpu" else torch.cuda.get_device_name()), torch=torch.__version__,
                       precision=AC["dtype"].__repr__(), source_sha256={p: sha(HERE / p) for p in ("arc_train.py", "dms_train.py", "dms_targets.py")},
                       subcentre_occupancy={int(c): np.bincount(np.array(occ)[va.label.values == c], minlength=K_ARC).tolist() for c in range(10)}), open(out / f"fold{f}.json", "w"), indent=1)
        os.replace(out / f"fold{f}.csv.tmp", out / f"fold{f}.csv"); ck.unlink(missing_ok=True); print("DONE", arm, seed, f, round(time.time() - T0), flush=True)
        del net, opt
        (torch.xpu if DEV.type == "xpu" else torch.cuda).empty_cache()


if __name__ == "__main__":
    main()
