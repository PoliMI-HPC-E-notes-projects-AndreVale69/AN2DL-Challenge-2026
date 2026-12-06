"""[mxv: MaxViT-T in the `ctl` slot of 13b, HP GTX 1050, 2026-12-05]  Predeclared before any result.
Hypothesis: MaxViT's convolution + local block attention + global grid attention can relate a short visible arm segment to the
global galaxy shape (motivated by the log-polar result), giving decisions the current DINOv2/ConvNeXt members miss.
No logged MaxViT run exists in the team's research branches. Weights: torchvision MaxVit_T_Weights.IMAGENET1K_V1 (general-purpose).

Matched to Dell `ctl` (dell_k21.py) in data and budget: same strict_development.csv (sha256 2bca20c6..., folds 1-4, fold 0 never
read), same seed -> same permutation/rotation rng draws, effective batch 32 (2 x 16 accumulation; bs 32 OOMs on 4 GB), same
number of optimizer updates (20 epochs x 50), 2 warmup epochs + cosine, clip 1.0, random C4 views, C4 TTA, CE.
Architecture-specific (predeclared): full fine-tune (hybrid CNN, as the team's ConvNeXt members), backbone lr 5e-5, new 10-way
linear head lr 1e-3, AdamW wd .05 (team CNN value), torchvision default stochastic depth .2, ImageNet norm, 224 bicubic,
fp16 autocast + GradScaler (Pascal: no bf16). BatchNorm statistics use the 16-image micro-batch.
Outputs out/mxv_s{seed}/fold{f}.csv (strict OOF probs, ctl columns) + json + fold{f}.pt. No test training, no submission.
"""
import json, math, os, subprocess, sys, time
import numpy as np, pandas as pd, torch, torchvision
from PIL import Image
from torch import nn
from torch.nn import functional as F
T0 = time.time(); W = os.path.expanduser("~/an2dl_maxvit"); OUT = os.environ.get("MXV_OUT", W + "/out")
SMOKE = bool(os.environ.get("MXV_SMOKE"))
JOBS = [("mxv", 42, f) for f in (1, 2, 3, 4)]
if os.environ.get("MXV_JOBS"): JOBS = [(j.split(":")[0], int(j.split(":")[1]), int(j.split(":")[2])) for j in os.environ["MXV_JOBS"].split(",")]
dev = torch.device("cuda"); torch.set_num_threads(6)


class Gov:  # GPU temperature governor: pause >= 85 C until 75 C; stop if cannot cool in 30 min
    def __init__(self): self.n = 0; self.max = 0; self.pauses = 0
    def temp(self):
        t = float(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()[0])
        self.max = max(self.max, t); return t
    def step(self):
        self.n += 1
        if self.n % 10: return
        if self.temp() >= 85:
            self.pauses += 1; t0 = time.time()
            while self.temp() > 75: assert time.time() - t0 < 1800, "THERMAL_STOP"; time.sleep(5)


GOV = Gov()
d = pd.read_csv(f"{W}/inputs/strict_development.csv")
assert len(d) == 2104 and d.group.nunique() == 2097 and set(d.fold) == {1, 2, 3, 4}, "strict population"
if SMOKE: d = d.groupby("fold").head(12).reset_index(drop=True)
IMG = os.path.expanduser("~/AN2DL-Challenge-2026/data/train"); PC = [f"p{i}" for i in range(10)]
MEAN = np.array([.485, .456, .406], np.float32); STD = np.array([.229, .224, .225], np.float32)


def prep(i):
    x = np.asarray(Image.open(f"{IMG}/{i}.png").convert("RGB").resize((224, 224), Image.Resampling.BICUBIC), np.float32) / 255
    return ((x - MEAN) / STD).transpose(2, 0, 1)


X = {i: torch.from_numpy(prep(i)) for i in d.id}


def net_():
    m = torchvision.models.maxvit_t(weights=torchvision.models.MaxVit_T_Weights.IMAGENET1K_V1)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 10); return m


def train(ids, y, seed, epochs):
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed); torch.cuda.manual_seed_all(seed)
    net = net_().to(dev); head = list(net.classifier[-1].parameters()); hid = {id(p) for p in head}
    gs = [dict(params=[p for p in net.parameters() if id(p) not in hid], lr=5e-5), dict(params=head, lr=1e-3)]
    params = [p for g in gs for p in g["params"]]; opt = torch.optim.AdamW(gs, weight_decay=.05); sc = torch.amp.GradScaler()
    bs, mb = (8, 4) if SMOKE else (32, 16); upd = math.ceil(len(y) / bs); warm = 2 * upd; total = epochs * upd
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else .5 * (1 + math.cos(math.pi * min(1, (s - warm) / max(1, total - warm)))))
    XT = torch.stack([X[i] for i in ids]).pin_memory(); hist = []
    for ep in range(epochs):
        net.train(); t0 = time.time(); lsum = 0.; order = rng.permutation(len(y))
        for j in range(0, len(y), bs):
            idx = order[j:j + bs]; n = len(idx); rots = rng.integers(0, 4, n); opt.zero_grad(set_to_none=True)
            for k in range(0, n, mb):  # no zero-padding: BN would see the pad images; loss normalised by the full batch n
                ii, rr = idx[k:k + mb], rots[k:k + mb]
                xb = torch.stack([torch.rot90(XT[int(i)], int(r), (-2, -1)) for i, r in zip(ii, rr)]).to(dev, non_blocking=True)
                yb = torch.from_numpy(y[ii]).to(dev)
                with torch.autocast("cuda", torch.float16): lg = net(xb)
                loss = F.cross_entropy(lg.float(), yb, reduction="sum") / n; sc.scale(loss).backward(); lsum += float(loss) * n
            sc.unscale_(opt); nn.utils.clip_grad_norm_(params, 1.); sc.step(opt); sc.update(); sched.step(); GOV.step()
        lv = lsum / len(y); assert math.isfinite(lv), "nonfinite loss"
        hist.append(dict(epoch=ep + 1, loss=lv, seconds=time.time() - t0)); print("EPOCH", seed, ep + 1, round(lv, 4), round(hist[-1]["seconds"]), "gpuC", GOV.temp(), flush=True)
    net.eval(); return net, hist


def predict(net, ids):
    P = np.zeros((len(ids), 10))
    with torch.no_grad():
        for j in range(0, len(ids), 32):
            xb = torch.stack([X[i] for i in ids[j:j + 32]]).to(dev); acc = 0
            for r in range(4):
                with torch.autocast("cuda", torch.float16): lg = net(torch.rot90(xb, r, (-2, -1)))
                acc = acc + F.softmax(lg.float(), 1) / 4
            P[j:j + len(xb)] = acc.cpu().numpy()
    assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-4); return P


for arm, seed, f in JOBS:
    out = f"{OUT}/{arm}_s{seed}"
    if os.path.exists(f"{out}/fold{f}.csv"): continue
    os.makedirs(out, exist_ok=True)
    tr, va = d[d.fold.ne(f)].reset_index(drop=True), d[d.fold.eq(f)].reset_index(drop=True); assert set(tr.group).isdisjoint(va.group)
    net, h = train(list(tr.id), tr.label.to_numpy().astype(np.int64), seed, 2 if SMOKE else 20)
    pr = va[["id", "label", "fold", "group"]].copy(); pr[PC] = predict(net, list(va.id)); pr.to_csv(f"{out}/fold{f}.csv", index=False)
    torch.save(net.state_dict(), f"{out}/fold{f}.pt"); acc = float((pr[PC].to_numpy().argmax(1) == pr.label.to_numpy()).mean())
    json.dump(dict(arm=arm, seed=seed, fold=f, history=h, backend="hp-gtx1050-fp16", gpu_max_c=GOV.max, gpu_pauses=GOV.pauses,
                   torch=torch.__version__, torchvision=torchvision.__version__, val_acc=acc), open(f"{out}/fold{f}.json", "w"), indent=1)
    print("DONE-OOF", arm, seed, f, "acc", round(acc, 4), round(time.time() - T0), flush=True); del net; torch.cuda.empty_cache()
print("QUEUE DONE", flush=True)
