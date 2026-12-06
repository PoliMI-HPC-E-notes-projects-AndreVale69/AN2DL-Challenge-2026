"""[lpaux, 2026-12-05 20:10 CET, Astra proposal; predeclared before any result] Copy of dell_lpr.py (k11 log-polar view only).
Hypothesis: an auxiliary 3-way loss over disturbed(0) / tight spiral(6) / loose spiral(7) that updates the encoder improves the
features used by the ordinary 10-class head (13b has 106 direct 0<->7 / 6<->7 errors). Arms (both k11 view, identical code path):
  lpc = matched control: aux head built and evaluated, loss weight 0  -> same init, batches, views, dropout draws as lpa
  lpa = CE10 + 0.5 * CE3, CE3 = mean CE of aux head Linear(768,3) (on the head_norm pooled feature, lr 1e-3) over the batch
        images labelled 0/6/7 (0 if none in batch). lambda 0.5 fixed in advance, no search.
Inference: ordinary 10-class head only, k11 8-view TTA, for every image. Nothing else changes vs the original docstring below.
Usage: dell_lpaux.py {lpc|lpa} SEED [FOLDS]. Outputs ~/an2dl_lpaux/out/{arm}_s{seed}/fold{f}.csv.
--- original dell_lpr.py docstring ---
Overnight 2026-12-03 Priority 1 on Dell Intel XPU: k11 log-polar ConvNeXt-Tiny, strict folds 1-4, two arms paired by seed:
  lpx  = k11 view (matched control, re-run on Dell XPU so backend/precision cannot be confused with the transform)
  lpr  = adaptive-radius log-polar view (lpr_grid.py, FROZEN S=2, R_ref = median r50 of the fold's TRAINING rows only)
Everything else is the k11 worker verbatim: DINOv3 ConvNeXt-T (bundle sha a7637753), head 768->256->GELU->Drop.3->10,
AdamW wd .05, lrs stem/stages 2e-5 x4 + 5e-5, head_norm 5e-5, head 1e-3, batch 32, 12 epochs, 1 warmup epoch + cosine,
training views v in 8..455 (circular angle shift + angle flip), 8-view TTA (4 shifts x 2 flips), same seed handling.
Backend change vs k11: Intel XPU bf16 autocast (k11: T4 fp16 autocast + GradScaler) -> identical for both arms here.
Thermal governor copied from ~/hp6dell/dell_hp6_seed.py (90 C hard limit unchanged, pause >= 86 C, proportional sleep from 80 C).
Fold 0 never read (strict manifest has none). No test images. Usage: dell_lpr.py ARM SEED [FOLDS]  (resumes at the first missing fold)."""
import glob, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from lpr_grid import FROZEN, effective_g, radii, logpolar, k11_logpolar, morph_r50
BUNDLE = Path(os.environ.get("LPR_BUNDLE", HERE.parent / "bundle1")); IMG = Path(os.environ["LPR_IMG"])
OUT = Path(os.environ.get("LPA_OUT", HERE / "out")); OUT.mkdir(exist_ok=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


class ThermalGovernor:  # verbatim logic of ~/hp6dell/dell_hp6_seed.py (90 C limit unchanged)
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
        if t >= 90:
            self.hard += 1; print("THERMAL hard limit", t, flush=True); assert self.hard <= 3, "THERMAL_STOP: repeated hard-limit events"; self._wait(80)
        elif t >= 86: self.soft += 1; self._wait(80)
        elif t >= 80: time.sleep((t - 79) * .15)
        if self.n % 10 == 0: json.dump(dict(at=time.time(), temp=t, max=self.maxseen, hard=self.hard, soft=self.soft), open(self.hb, "w"))

    def cool(self): self._wait(82)

    def summary(self): return dict(governor_max_seen_c=self.maxseen, governor_hard_events=self.hard, governor_soft_pauses=self.soft)


def main():
    arm, seed = sys.argv[1], int(sys.argv[2]); folds = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1, 2, 3, 4]
    assert arm in ("lpc", "lpa"); LAM = {"lpc": 0., "lpa": .5}[arm]; AUXMAP = torch.full((10,), -1, dtype=torch.long); AUXMAP[[0, 6, 7]] = torch.arange(3)
    SMOKE = bool(os.environ.get("LPR_SMOKE")); EPOCHS = int(os.environ.get("LPR_EPOCHS", 12))
    torch.set_num_threads(6); DEV = torch.device("xpu")
    man = json.load(open(BUNDLE / "D2ARMS_MANIFEST.json"))
    for n, h in man.items(): assert sha(BUNDLE / n) == h, "bundle digest " + n
    sys.path.insert(0, str(BUNDLE)); from hp_convnext import ConvNeXtTiny, read_safetensors
    d = pd.read_csv(BUNDLE / "strict_development.csv")
    assert len(d) == 2104 and d.group.nunique() == 2097 and set(d.fold) == {1, 2, 3, 4}, "strict population"
    if SMOKE: d = d.groupby("fold").head(40).reset_index(drop=True)
    r50 = pd.read_csv(HERE / "r50_strict.csv").set_index("id").r50
    # 2026-12-05 20:16 user: Dell in 'performance' profile, no software temperature governor/recording; kernel + firmware
    # throttling and critical trip points (TCPU 110 C) handle hot limits. The governor only inserted sleeps (no numeric effect).
    GOV = type("NoGov", (), dict(step=lambda s: None, cool=lambda s: None, summary=lambda s: dict(governor="none (kernel/firmware throttling)")))()
    MEAN = torch.tensor((0.485, 0.456, 0.406), device=DEV)[None, :, None, None]; STD = torch.tensor((0.229, 0.224, 0.225), device=DEV)[None, :, None, None]
    PC = [f"p{i}" for i in range(10)]; AC = dict(device_type="xpu", dtype=torch.bfloat16)
    RAW = {}
    for i in d.id:
        with Image.open(IMG / f"{i}.png") as im: a = np.asarray(im.convert("RGB"))
        assert a.shape == (256, 256, 3); RAW[i] = a

    def view(i, R_ref):
        return k11_logpolar(RAW[i])  # both arms: k11 view

    def d4(x, v):  # k11 verbatim
        if v < 8: sh, fl = (v % 4) * 56, v >= 4
        else: sh, fl = (v - 8) % 224, (v - 8) >= 224
        x = torch.roll(x, sh, 3); return torch.flip(x, (3,)) if fl else x

    def to_input(px, views):
        x = torch.from_numpy(px).to(DEV).permute(0, 3, 1, 2).float().div_(255); x = (x - MEAN) / STD
        return torch.stack([d4(x[i:i + 1], int(v))[0] for i, v in enumerate(views)]).contiguous()

    class Net(nn.Module):  # k11 verbatim (lp spec)
        def __init__(self):
            super().__init__(); b = ConvNeXtTiny((3, 3, 9, 3), (96, 192, 384, 768))
            b.load_state_dict(read_safetensors(str(BUNDLE / "convnext_tiny.dinov3_lvd1689m.model.safetensors")), strict=True)
            self.stem, self.stages, self.head_norm = b.stem, b.stages, b.head.norm
            self.head = nn.Sequential(nn.Linear(b.num_features, 256), nn.GELU(), nn.Dropout(.3), nn.Linear(256, 10))
            self.aux = nn.Linear(b.num_features, 3)  # built in BOTH arms (identical RNG consumption); used only in the training loss

        def feats(self, x): return self.head_norm(self.stages(self.stem(x)).mean((2, 3), keepdim=True)).flatten(1)

        def forward(self, x): return self.head(self.feats(x))

        def groups(self):
            g = [dict(params=list(p.parameters()), lr=r) for p, r in zip([self.stem, *self.stages], [2e-5] * 4 + [5e-5])]
            return g + [dict(params=list(self.head_norm.parameters()), lr=5e-5), dict(params=list(self.head.parameters()), lr=1e-3), dict(params=list(self.aux.parameters()), lr=1e-3)]

    out = OUT / f"{arm}_s{seed}"; out.mkdir(parents=True, exist_ok=True)
    for f in folds:
        if (out / f"fold{f}.csv").exists(): continue
        tr, va = d[d.fold.ne(f)].reset_index(drop=True), d[d.fold.eq(f)].reset_index(drop=True); assert set(tr.group).isdisjoint(va.group)
        R_ref = float(r50[tr.id][r50[tr.id] > 0].median())  # training rows of this fold only
        torch.manual_seed(seed); torch.xpu.manual_seed_all(seed); rng = np.random.default_rng(seed)
        net = Net().to(DEV); opt = torch.optim.AdamW(net.groups(), weight_decay=.05)
        steps = math.ceil(len(tr) / 32); total = steps * EPOCHS
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / steps if s < steps else .5 * (1 + math.cos(math.pi * (s - steps) / (total - steps))))
        px = np.stack([view(i, R_ref) for i in tr.id]); y = tr.label.to_numpy(); hist = []; T0 = time.time()
        ck = out / f"fold{f}_resume.pt"
        if ck.exists():
            st = torch.load(ck, map_location="cpu", weights_only=False)
            net.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); rng.bit_generator.state = st["rng"]
            torch.set_rng_state(st["torch"]); torch.xpu.set_rng_state(st["xpu"]); hist = st["hist"]; print("RESUME", arm, seed, f, len(hist), flush=True)
        for ep in range(len(hist), EPOCHS):
            GOV.cool(); net.train(); t0 = time.time(); ls = 0.; order = rng.permutation(len(tr))
            for j in range(0, len(tr), 32):
                idx = order[j:j + 32]; views = 8 + rng.integers(0, 448, len(idx)); opt.zero_grad(set_to_none=True)
                yb = torch.from_numpy(y[idx]); ya = AUXMAP[yb].to(DEV); yb = yb.to(DEV)
                with torch.autocast(**AC):
                    z = net.feats(to_input(px[idx], views)); lg, la = net.head(z), net.aux(z)
                    loss = F.cross_entropy(lg.float(), yb)
                    la_ = F.cross_entropy(la.float(), ya.clamp(min=0), reduction="none") * (ya >= 0)
                    loss = loss + LAM * la_.sum() / (ya >= 0).sum().clamp(min=1)
                assert torch.isfinite(loss), "nonfinite loss"
                loss.backward(); opt.step(); sched.step(); ls += loss.item() * len(idx); GOV.step()
            hist.append(dict(epoch=ep + 1, loss=ls / len(tr), seconds=time.time() - t0)); print("TRAIN", arm, seed, f, hist[-1], flush=True)
            torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), rng=rng.bit_generator.state, torch=torch.get_rng_state(),
                            xpu=torch.xpu.get_rng_state(), hist=hist), str(ck) + ".tmp"); os.replace(str(ck) + ".tmp", ck)
        net.eval(); vx = np.stack([view(i, R_ref) for i in va.id]); P = np.zeros((len(va), 10)); GOV.cool()
        with torch.inference_mode(), torch.autocast(**AC):
            for j in range(0, len(va), 64):
                b = vx[j:j + 64]
                for v in range(8): P[j:j + len(b)] += F.softmax(net(to_input(b, [v] * len(b))).float(), 1).cpu().numpy() / 8
                GOV.step()
        assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-4)
        torch.save(net.state_dict(), out / f"fold{f}_model.pt")
        pr = va[["id", "label", "fold", "group"]].copy(); pr[PC] = P; pr.to_csv(out / f"fold{f}.csv.tmp", index=False)
        json.dump(dict(arm=arm, seed=seed, fold=f, aux_lambda=LAM, epochs=EPOCHS, R_ref=R_ref, FROZEN=FROZEN, smoke=SMOKE, history=hist, train_seconds=time.time() - T0,
                       gpu=torch.xpu.get_device_name(), torch=torch.__version__, precision="xpu bf16 autocast", thermal=GOV.summary(),
                       source_sha256={p: sha(HERE / p) for p in ("dell_lpaux.py", "lpr_grid.py", "r50_strict.csv")}), open(out / f"fold{f}.json", "w"), indent=1)
        os.replace(out / f"fold{f}.csv.tmp", out / f"fold{f}.csv"); ck.unlink(missing_ok=True); print("DONE", arm, seed, f, round(time.time() - T0), flush=True)
        del net, opt; torch.xpu.empty_cache()


if __name__ == "__main__":
    main()
