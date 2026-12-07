"""[k20: HP6 at 252 px vs matched 224 px control on TPU v5e-8 (Astra 6.2 high #7, experiment 1), 2026-12-02]
Hypothesis: resizing the whole 256 px image to 252 px (DINOv2 ViT-B/14 18x18 patch grid instead of 16x16) lets HP6 see outer-arm
structure better. Recipe = HP6 (src/hp_independent_v3_hp6.py): official DINOv2 ViT-B/14 (Apache-2.0, general purpose), last 6 of 12
blocks trainable, frozen patch embed/earlier blocks/final norm, CLS -> LayerNorm(no affine) -> Dropout .1 -> Linear(768, 10);
AdamW wd .01, blocks lr 3e-5, head lr 1e-3, effective batch 32, 2 warmup epochs + cosine, 20 epochs, clip 1.0, random C4
training views, inference = mean softmax over 4 rotations; bicubic resize, ImageNet norm.
Backend differences vs HP6: TPU bf16 autocast (FP32 loss/softmax) instead of FP32, batch 32 without accumulation; identical for both
sizes, so the 224 arm is the matched control. Strict development folds 1-4 only (fold 0 absent). Arms hp224/hp252, seeds 42-44,
24 independent (arm, seed, fold) jobs, 3 per TPU core, no gradient reduction between cores. OOF only: no test inference.
Short batches are padded and masked; rotations are done on the host (fixed XLA graph)."""
import hashlib, json, math, os, sys, time
T0 = time.time(); DEADLINE = 8.5 * 3600
W = os.environ.get("KWORK", "/kaggle/working"); OUT = W + "/out"
SMOKE = bool(os.environ.get("D2_SMOKE"))
JOBS = [(a, s, f) for s in (42, 43, 44) for a in ("hp224", "hp252") for f in (1, 2, 3, 4)]
WSHA = "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def find(name):
    for root, _, files in os.walk(os.environ.get("KIN", "/kaggle/input"), followlinks=True):
        if name in files: return root
    raise SystemExit("missing " + name)


def job(index, nproc=8):
    os.environ["XFORMERS_DISABLED"] = "1"
    import numpy as np, pandas as pd, torch, zipfile
    from PIL import Image
    from torch import nn
    from torch.nn import functional as F
    if SMOKE: dev, xm = torch.device("cpu"), None
    else:
        import torch_xla.core.xla_model as xm
        dev = xm.xla_device()
    B9 = find("dinov2_pkg.zip") if SMOKE else None
    if SMOKE:
        pkg = f"{W}/dinov2_pkg"
        if not os.path.isdir(pkg): zipfile.ZipFile(f"{B9}/dinov2_pkg.zip").extractall(pkg)
    else:
        pkg = os.path.dirname(os.path.dirname(find("backbones.py"))); assert os.path.isfile(f"{pkg}/dinov2/hub/backbones.py"), pkg
    sys.path.insert(0, pkg); from dinov2.hub import backbones
    B10 = find("dinov2_vitb14_pretrain.pth")
    if not SMOKE: assert sha(f"{B10}/dinov2_vitb14_pretrain.pth") == WSHA, "weight digest"
    SD = torch.load(f"{B10}/dinov2_vitb14_pretrain.pth", map_location="cpu", weights_only=True)
    B = find("strict_development.csv"); d = pd.read_csv(B + "/strict_development.csv")
    assert len(d) == 2104 and d.group.nunique() == 2097 and set(d.fold) == {1, 2, 3, 4}, "strict population"
    IMG = find("train_00000.png")
    if SMOKE: d = d.groupby("fold").head(12).reset_index(drop=True)
    MEAN = np.array([.485, .456, .406], np.float32); STD = np.array([.229, .224, .225], np.float32); PC = [f"p{i}" for i in range(10)]
    RAW = {}
    for id_ in d.id:
        with Image.open(f"{IMG}/{id_}.png") as im: a = np.asarray(im.convert("RGB"))
        assert a.shape == (256, 256, 3); RAW[id_] = a

    def tensor(ids, size):
        out = np.empty((len(ids), 3, size, size), np.float32)
        for i, id_ in enumerate(ids):
            x = np.asarray(Image.fromarray(RAW[id_]).resize((size, size), Image.Resampling.BICUBIC), np.float32) / 255
            out[i] = ((x - MEAN) / STD).transpose(2, 0, 1)
        return out

    class Net(nn.Module):
        def __init__(self):
            super().__init__(); m = backbones.dinov2_vitb14(pretrained=False); m.load_state_dict(SD, strict=True)
            assert len(m.blocks) == 12 and m.embed_dim == 768 and m.num_register_tokens == 0
            m.requires_grad_(False)
            for b in m.blocks[-6:]: b.requires_grad_(True)
            self.m = m; self.head = nn.Sequential(nn.LayerNorm(768, elementwise_affine=False), nn.Dropout(.1), nn.Linear(768, 10))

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

    AC = dict(device_type="xla", dtype=torch.bfloat16) if not SMOKE else dict(device_type="cpu", enabled=False)
    step = (lambda: xm.mark_step()) if not SMOKE else (lambda: None)

    def train(x, y, seed, epochs):
        torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
        if not SMOKE: xm.set_rng_state(seed)
        net = Net().to(dev); blocks = [p for b in net.m.blocks[-6:] for p in b.parameters()]
        assert {id(p) for p in blocks} | {id(p) for p in net.head.parameters()} == {id(p) for p in net.parameters() if p.requires_grad}
        params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([dict(params=blocks, lr=3e-5), dict(params=list(net.head.parameters()), lr=1e-3)], weight_decay=.01)
        bs = 8 if SMOKE else 32; upd = math.ceil(len(y) / bs); warm = 2 * upd; total = epochs * upd
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else .5 * (1 + math.cos(math.pi * min(1, (s - warm) / max(1, total - warm)))))
        hist = []
        for ep in range(epochs):
            net.train(); t0 = time.time(); ls = torch.zeros((), device=dev); order = rng.permutation(len(y))
            for j in range(0, len(y), bs):
                idx = order[j:j + bs]; n = len(idx); rots = rng.integers(0, 4, n)
                xb = np.stack([np.rot90(x[i], int(r), (-2, -1)) for i, r in zip(idx, rots)]); yb = y[idx]; wb = np.ones(n, np.float32)
                if n < bs: xb = np.concatenate([xb, np.zeros((bs - n,) + xb.shape[1:], np.float32)]); yb = np.concatenate([yb, np.zeros(bs - n, np.int64)]); wb = np.concatenate([wb, np.zeros(bs - n, np.float32)])
                xb, yb, wb = torch.from_numpy(np.ascontiguousarray(xb)).to(dev), torch.from_numpy(yb).to(dev), torch.from_numpy(wb).to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(**AC): logits = net(xb)
                loss = (F.cross_entropy(logits.float(), yb, reduction="none") * wb).sum() / n
                loss.backward(); nn.utils.clip_grad_norm_(params, 1.); opt.step(); sched.step(); ls = ls + loss.detach() * n; step()
            lv = float(ls.cpu()) / len(y); assert math.isfinite(lv), "nonfinite loss"
            hist.append(dict(epoch=ep + 1, loss=lv, seconds=time.time() - t0)); print("CORE", index, seed, ep + 1, round(lv, 4), round(hist[-1]["seconds"]), flush=True)
        net.eval(); return net, hist

    def predict(net, x):
        bs = 64; P = np.zeros((len(x), 10))
        with torch.no_grad():
            for j in range(0, len(x), bs):
                xb = x[j:j + bs]; n = len(xb)
                if n < bs: xb = np.concatenate([xb, np.zeros((bs - n,) + xb.shape[1:], np.float32)])
                xb = torch.from_numpy(xb).to(dev); acc = 0
                for r in range(4):
                    with torch.autocast(**AC): lg = net(torch.rot90(xb, r, (-2, -1)))
                    acc = acc + F.softmax(lg.float(), 1) / 4
                step(); P[j:j + n] = acc.cpu().numpy()[:n]
        assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-4); return P

    for k in range(index, len(JOBS), nproc):
        arm, seed, f = JOBS[k]; size = int(arm[2:]); out = f"{OUT}/{arm}_s{seed}"
        if os.path.exists(f"{out}/fold{f}.csv"): continue
        if time.time() - T0 > DEADLINE - 0.5 * 3600: print("DEADLINE skip", arm, seed, f, flush=True); continue
        os.makedirs(out, exist_ok=True)
        tr, va = d[d.fold.ne(f)].reset_index(drop=True), d[d.fold.eq(f)].reset_index(drop=True); assert set(tr.group).isdisjoint(va.group)
        net, h = train(tensor(list(tr.id), size), tr.label.to_numpy().astype(np.int64), seed, 2 if SMOKE else 20)
        pr = va[["id", "label", "fold", "group"]].copy(); pr[PC] = predict(net, tensor(list(va.id), size)); pr.to_csv(f"{out}/fold{f}.csv.tmp", index=False)
        json.dump(dict(arm=arm, seed=seed, fold=f, size=size, history=h, weight_sha256=WSHA, core=index, backend="cpu-smoke" if SMOKE else "tpu-v5e-xla-bf16",
                       torch=torch.__version__), open(f"{out}/fold{f}.json", "w"), indent=1)
        os.replace(f"{out}/fold{f}.csv.tmp", f"{out}/fold{f}.csv"); print("DONE", arm, seed, f, round(time.time() - T0), flush=True)
        del net


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if SMOKE:
        JOBS[:] = [("hp224", 42, 1), ("hp252", 42, 1)]; job(0, 1)
    else:
        import torch, torch_xla
        print("torch", torch.__version__, "torch_xla", torch_xla.__version__, flush=True)
        import torch_xla.distributed.xla_multiprocessing as xmp
        xmp.spawn(job, args=())
    done = {f"{a}_s{s}": sorted(os.listdir(f"{OUT}/{a}_s{s}")) for a, s in sorted({(a, s) for a, s, _ in JOBS}) if os.path.isdir(f"{OUT}/{a}_s{s}")}
    json.dump(dict(done=done, seconds=time.time() - T0), open(W + "/RESULT.json", "w"), indent=1); print("RESULT", done, flush=True)
