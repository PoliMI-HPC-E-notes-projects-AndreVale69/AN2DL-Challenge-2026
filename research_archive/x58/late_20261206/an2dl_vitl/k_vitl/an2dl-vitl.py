"""[an2dl-vitl, 2026-12-05]  New member: DINOv2 ViT-L/14. Predeclared before any result.
Why: 61% of the 13b OOF errors are shared by all five member families, so another model of the same kind cannot fix them; the
team never trained a larger backbone (ViT-L weights were only looked up on 26/11). 252 px ViT-B (k20) lost, so we keep 224 px.
Recipe = K21 ctl scaled to ViT-L (logbook 30/11: deep pretrained claws learn little, the new head learns fast):
  official DINOv2 ViT-L/14 (LVD-142M, Apache-2.0, general purpose; sha256 d5383ea8...), last 12 of 24 blocks trainable, frozen patch
  embedding / earlier blocks / final norm; CLS -> LayerNorm(no affine) -> Dropout .1 -> Linear(1024, 10); AdamW wd .01, blocks lr 3e-5,
  head lr 1e-3, batch 32, 20 epochs, 2 warm-up epochs + cosine, clip 1.0; 224 px bicubic, ImageNet norm.
  Training views: random D4 (rotation x left-right mirror) -- logbook 05/12 'ask me in mirrors' (K21 used C4 only).
  CUDA fp16 autocast + GradScaler (FP32 loss/softmax). T4 x2: one process per GPU, jobs interleaved, no cross-GPU reduction.
Inference: for every held-out image and every test image (channel order corrected with the frozen test_rgb_order.csv, as K21) we save
  C4 = mean softmax over 4 rotations and M4 = same on the mirrored image; D4 = (C4 + M4)/2. Fold-ensemble deployable like 13b's ctl.
Strict development folds 1-4 (fold 0 absent), seeds 42-44, 12 (seed, fold) jobs. No training on test data. Gate (team): in the 13b
structure the new member must give a bag delta >= +0.003, all paired seed deltas > 0, bootstrap P >= .90 on strict OOF."""
import hashlib, json, math, os, sys, time
T0 = time.time(); DEADLINE = 11.0 * 3600
W = os.environ.get("KWORK", "/kaggle/working"); OUT = W + "/out"
SMOKE = bool(os.environ.get("D2_SMOKE"))
JOBS = [("vitl", s, f) for s in (42, 43, 44) for f in (1, 2, 3, 4)]
WNAME = "dinov2_vitl14_pretrain.pth"; WSHA = "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428"
NTRAIN = 12  # trainable last blocks of 24


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def find(name):
    for root, _, files in os.walk(os.environ.get("KIN", "/kaggle/input"), followlinks=True):
        if name in files: return root
    raise SystemExit("missing " + name)


def job(index, nproc):
    os.environ["XFORMERS_DISABLED"] = "1"
    import numpy as np, pandas as pd, torch, zipfile
    from PIL import Image
    from torch import nn
    from torch.nn import functional as F
    dev = torch.device("cpu") if SMOKE else torch.device(f"cuda:{index}")
    if not SMOKE: torch.cuda.set_device(dev)
    try: pkg = os.path.dirname(os.path.dirname(find("backbones.py")))
    except SystemExit:
        pkg = f"{W}/dinov2_pkg"
        if not os.path.isdir(pkg): zipfile.ZipFile(f"{find('dinov2_pkg.zip')}/dinov2_pkg.zip").extractall(pkg)
    assert os.path.isfile(f"{pkg}/dinov2/hub/backbones.py"), pkg
    sys.path.insert(0, pkg); from dinov2.hub import backbones
    WD = find(WNAME)
    if index == 0 and not SMOKE: assert sha(f"{WD}/{WNAME}") == WSHA, "weight digest"
    SD = torch.load(f"{WD}/{WNAME}", map_location="cpu", weights_only=True)
    d = pd.read_csv(find("strict_development.csv") + "/strict_development.csv")
    assert len(d) == 2104 and d.group.nunique() == 2097 and set(d.fold) == {1, 2, 3, 4}, "strict population"
    IMG = find("train_00000.png"); TEST = find("test_00000.png"); RO = pd.read_csv(find("test_rgb_order.csv") + "/test_rgb_order.csv")
    assert len(RO) == 14736 and (RO.order != "RGB").sum() == 4522, "rgb order"
    if SMOKE: d = d.groupby("fold").head(6).reset_index(drop=True); RO = RO.head(6)
    MEAN = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)
    PC = [f"p{i}" for i in range(10)]

    def load(path, order="RGB"):  # K21 load verbatim; then K21 prep up to normalisation (uint8 bicubic 224)
        with Image.open(path) as im: a = np.asarray(im.convert("RGB"))
        a = a if order == "RGB" else a[..., ["RGB".index(c) for c in "".join("RGB"[order.index(c)] for c in "RGB")]]
        return np.asarray(Image.fromarray(a).resize((224, 224), Image.Resampling.BICUBIC), np.uint8)

    RAW = {i: load(f"{IMG}/{i}.png") for i in d.id}
    def norm(u8): return (torch.from_numpy(np.ascontiguousarray(u8)).to(dev).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD

    class Net(nn.Module):
        def __init__(self):
            super().__init__(); m = backbones.dinov2_vitl14(pretrained=False); m.load_state_dict(SD, strict=True)
            assert len(m.blocks) == 24 and m.embed_dim == 1024 and m.num_register_tokens == 0
            m.requires_grad_(False)
            for b in m.blocks[-NTRAIN:]: b.requires_grad_(True)
            self.m = m; self.head = nn.Sequential(nn.LayerNorm(1024, elementwise_affine=False), nn.Dropout(.1), nn.Linear(1024, 10))

        def train(self, mode=True):
            super().train(mode); self.m.eval()
            for b in self.m.blocks[-NTRAIN:]: b.train(mode)
            return self

        def forward(self, x):
            k = 24 - NTRAIN
            with torch.no_grad():
                z = self.m.prepare_tokens_with_masks(x)
                for b in self.m.blocks[:k]: z = b(z)
            for b in self.m.blocks[k:]: z = b(z)
            return self.head(self.m.norm(z)[:, 0])

    AC = dict(device_type="cuda", dtype=torch.float16) if not SMOKE else dict(device_type="cpu", enabled=False)

    def train(ids, y, seed, epochs):
        torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
        if not SMOKE: torch.cuda.manual_seed_all(seed)
        net = Net().to(dev)
        gs = [dict(params=[p for b in net.m.blocks[-NTRAIN:] for p in b.parameters()], lr=3e-5), dict(params=list(net.head.parameters()), lr=1e-3)]
        params = [p for g in gs for p in g["params"]]; assert {id(p) for p in params} == {id(p) for p in net.parameters() if p.requires_grad}
        opt = torch.optim.AdamW(gs, weight_decay=.01); scaler = torch.amp.GradScaler("cuda", enabled=not SMOKE)
        bs = 4 if SMOKE else 32; upd = math.ceil(len(y) / bs); warm = 2 * upd; total = epochs * upd
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else .5 * (1 + math.cos(math.pi * min(1, (s - warm) / max(1, total - warm)))))
        X = np.stack([RAW[i] for i in ids]); hist = []
        for ep in range(epochs):
            net.train(); t0 = time.time(); lsum = 0.; order = rng.permutation(len(y))
            for j in range(0, len(y), bs):
                idx = order[j:j + bs]; n = len(idx); rots = rng.integers(0, 4, n); flips = rng.integers(0, 2, n)
                xb = norm(X[idx]); xb = torch.stack([torch.rot90(torch.flip(x, (-1,)) if fl else x, int(r), (-2, -1)) for x, r, fl in zip(xb, rots, flips)])
                yb = torch.from_numpy(y[idx]).to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(**AC): logits = net(xb)
                loss = F.cross_entropy(logits.float(), yb)
                scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(params, 1.); scaler.step(opt); scaler.update(); sched.step()
                lsum += float(loss.detach()) * n
            lv = lsum / len(y); assert math.isfinite(lv), "nonfinite loss"
            hist.append(dict(epoch=ep + 1, loss=lv, seconds=time.time() - t0)); print("GPU", index, seed, ep + 1, round(lv, 4), round(hist[-1]["seconds"]), flush=True)
        net.eval(); return net, hist

    def predict(net, get, n):  # returns C4 and mirrored-C4 mean softmax
        bs = 64; C = np.zeros((n, 10)); M = np.zeros((n, 10))
        with torch.no_grad():
            for j in range(0, n, bs):
                xb = norm(get(slice(j, min(j + bs, n))))
                for out, z in ((C, xb), (M, torch.flip(xb, (-1,)))):
                    acc = 0
                    for r in range(4):
                        with torch.autocast(**AC): lg = net(torch.rot90(z, r, (-2, -1)))
                        acc = acc + F.softmax(lg.float(), 1) / 4
                    out[j:j + len(xb)] = acc.cpu().numpy()
        assert np.isfinite(C).all() and np.isfinite(M).all(); return C, M

    if index == 0: RO[["id"]].to_csv(f"{OUT}/test_ids.csv", index=False)
    for k in range(index, len(JOBS), nproc):
        arm, seed, f = JOBS[k]; out = f"{OUT}/{arm}_s{seed}"
        if os.path.exists(f"{out}/test_fold{f}.npz"): continue
        if time.time() - T0 > DEADLINE - 0.75 * 3600: print("DEADLINE skip", arm, seed, f, flush=True); continue
        os.makedirs(out, exist_ok=True)
        tr, va = d[d.fold.ne(f)].reset_index(drop=True), d[d.fold.eq(f)].reset_index(drop=True); assert set(tr.group).isdisjoint(va.group)
        net, h = train(list(tr.id), tr.label.to_numpy().astype(np.int64), seed, 1 if SMOKE else 20)
        vx = np.stack([RAW[i] for i in va.id]); C, M = predict(net, lambda s: vx[s], len(vx))
        pr = va[["id", "label", "fold", "group"]].copy(); pr[PC] = C; pr.to_csv(f"{out}/fold{f}.csv", index=False)
        pm = va[["id", "label", "fold", "group"]].copy(); pm[PC] = M; pm.to_csv(f"{out}/fold{f}_mirror.csv", index=False)
        json.dump(dict(arm=arm, seed=seed, fold=f, history=h, weight_sha256=WSHA, gpu=index, ntrain=NTRAIN, train_views="D4",
                       backend="cpu-smoke" if SMOKE else "kaggle-t4-fp16", torch=torch.__version__), open(f"{out}/fold{f}.json", "w"), indent=1)
        print("DONE-OOF", arm, seed, f, round(time.time() - T0), flush=True)
        TC, TM = predict(net, lambda s: np.stack([load(f"{TEST}/{i}.png", o) for i, o in zip(RO.id[s], RO.order[s])]), len(RO))
        np.savez_compressed(f"{out}/test_fold{f}.tmp.npz", c4=TC.astype(np.float32), mirror=TM.astype(np.float32)); os.replace(f"{out}/test_fold{f}.tmp.npz", f"{out}/test_fold{f}.npz")
        print("DONE", arm, seed, f, round(time.time() - T0), flush=True)
        del net
        if not SMOKE: torch.cuda.empty_cache()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if SMOKE:
        JOBS[:] = [("vitl", 42, 1)]; job(0, 1)
    else:
        import torch, torch.multiprocessing as mp
        n = torch.cuda.device_count(); print("torch", torch.__version__, "gpus", n, [torch.cuda.get_device_name(i) for i in range(n)], flush=True)
        mp.spawn(job, args=(n,), nprocs=n, join=True)
    done = {f"{a}_s{s}": sorted(os.listdir(f"{OUT}/{a}_s{s}")) for a, s in sorted({(a, s) for a, s, _ in JOBS}) if os.path.isdir(f"{OUT}/{a}_s{s}")}
    json.dump(dict(done=done, seconds=time.time() - T0), open(W + "/RESULT.json", "w"), indent=1); print("RESULT", done, flush=True)
