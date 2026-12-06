# %% [markdown]
# # Member ViT-L: DINOv2 ViT-L/14 fold models (Kaggle, 2 × T4)
#
# **Al Dente Layers — AN2DL Challenge 2026/27.** The newest member, used in the final submission
# **W6-ViTL14** = 0.35 · mean(HP6, ViT-L) + 0.65 · mean(LP, B, L).
#
# **Why this member.** 61% of the errors of our previous best ensemble were made by *all* member families, so
# yet another model of the same kind could not fix them. The team had never trained a larger backbone; this is the
# HP6/K21 recipe scaled to DINOv2 **ViT-L/14** (304 M parameters), with D4 training views (rotations and mirrors).
#
# **How it is deployed.** Instead of one final fit, the four strict-fold models of each seed predict the whole
# test set and their probabilities are averaged (a fold ensemble). So the *same* runs give both the out-of-fold
# validation and the test predictions.
#
# This notebook runs on Kaggle (no internet; inputs are our private Kaggle datasets: development images, test
# images, strict split, frozen test channel orders, DINOv2 code and weights). It **executes seed 42** (4 fold
# models: training, OOF scoring and test inference). The submitted bag also contains seeds 43 and 44 (same code);
# the 3-seed analysis is in `07_final_ensembles.ipynb`.
#
# **Where the outputs below come from.** The Kaggle CLI can download a kernel's output files and log, but not its
# executed notebook. The saved version of this notebook was therefore executed on X58 with
# `VITL_KAGGLE_LOG` and `KWORK` pointing to the downloaded log and output files of the Kaggle run
# (`andrevale69/an2dl-final-vitl`, 2026-12-06, 1.69 h on 2 × T4). Section 2 prints the recorded log of that run
# instead of re-training, and sections 3–4 are computed here from its output files. On Kaggle, without
# these variables, the notebook trains as described.

# %% [markdown]
# ## 1. Training/inference worker
#
# One process per GPU (`torch.multiprocessing.spawn`), jobs (seed, fold) interleaved across the GPUs, no
# cross-GPU communication. The cell below writes the worker to a file and the next cell launches it, streaming
# its log into this notebook.
#
# Recipe: official DINOv2 ViT-L/14 weights; the last 12 of 24 blocks trainable, patch embedding, first 12 blocks
# and final norm frozen; CLS → LayerNorm (no affine) → Dropout(0.1) → Linear(1024, 10); AdamW (blocks 3e-5, head
# 1e-3, weight decay 0.01), batch 32, 20 epochs, 2 warm-up epochs + cosine, gradient clipping 1.0; 224 px bicubic,
# ImageNet normalisation; random D4 views; CUDA fp16 autocast + GradScaler (loss and softmax in fp32).
# Inference: C4 = mean softmax over the 4 rotations, M4 = the same on the mirrored image, **D4 = (C4 + M4) / 2**.
# Test images whose channels are permuted are first put back in RGB order using the frozen per-image order
# found by our channel-order detector (4,522 of 14,736 images).

# %%
%%writefile vitl_worker.py
"""DINOv2 ViT-L/14 strict-fold worker (one process per GPU)."""
import hashlib, json, math, os, sys, time
T0 = time.time(); DEADLINE = 11.0 * 3600
W = os.environ.get("KWORK", "/kaggle/working"); OUT = W + "/out"
SMOKE = bool(os.environ.get("D2_SMOKE"))
SEEDS = [int(s) for s in os.environ.get("VITL_SEEDS", "42").split(",")]
JOBS = [("vitl", s, f) for s in SEEDS for f in (1, 2, 3, 4)]
WNAME = "dinov2_vitl14_pretrain.pth"; WSHA = "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428"
NTRAIN = 12  # trainable last blocks of 24


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def find(name):
    """Locate a file inside the attached Kaggle datasets."""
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
    sys.path.insert(0, pkg); from dinov2.hub import backbones          # official DINOv2 model code (rev 7764ea0f)
    WD = find(WNAME)
    if index == 0 and not SMOKE: assert sha(f"{WD}/{WNAME}") == WSHA, "weight digest"
    SD = torch.load(f"{WD}/{WNAME}", map_location="cpu", weights_only=True)
    d = pd.read_csv(find("strict_development.csv") + "/strict_development.csv")   # id, label, fold (1-4), group
    assert len(d) == 2104 and d.group.nunique() == 2097 and set(d.fold) == {1, 2, 3, 4}, "strict population"
    IMG = find("train_00000.png"); TEST = find("test_00000.png"); RO = pd.read_csv(find("test_rgb_order.csv") + "/test_rgb_order.csv")
    assert len(RO) == 14736 and (RO.order != "RGB").sum() == 4522, "rgb order"
    if SMOKE: d = d.groupby("fold").head(6).reset_index(drop=True); RO = RO.head(6)
    MEAN = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)
    PC = [f"p{i}" for i in range(10)]

    def load(path, order="RGB"):
        """Read a PNG, undo its channel permutation (test only), resize 256 -> 224 bicubic (uint8)."""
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
            with torch.no_grad():                      # frozen part: no activations kept for backward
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
                idx = order[j:j + bs]; n = len(idx); rots = rng.integers(0, 4, n); flips = rng.integers(0, 2, n)   # random D4 view
                xb = norm(X[idx]); xb = torch.stack([torch.rot90(torch.flip(x, (-1,)) if fl else x, int(r), (-2, -1)) for x, r, fl in zip(xb, rots, flips)])
                yb = torch.from_numpy(y[idx]).to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(**AC): logits = net(xb)
                loss = F.cross_entropy(logits.float(), yb)
                scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(params, 1.); scaler.step(opt); scaler.update(); sched.step()
                lsum += float(loss.detach()) * n
            lv = lsum / len(y); assert math.isfinite(lv), "nonfinite loss"
            hist.append(dict(epoch=ep + 1, loss=lv, seconds=time.time() - t0)); print("GPU", index, "seed", seed, "epoch", ep + 1, "loss", round(lv, 4), f"{hist[-1]['seconds']:.0f}s", flush=True)
        net.eval(); return net, hist

    def predict(net, get, n):
        """C4 = mean softmax over 4 rotations; M = the same on the mirrored image."""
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
        print("GPU", index, "START seed", seed, "fold", f, "train", len(tr), "held-out", len(va), flush=True)
        net, h = train(list(tr.id), tr.label.to_numpy().astype(np.int64), seed, 1 if SMOKE else 20)
        vx = np.stack([RAW[i] for i in va.id]); C, M = predict(net, lambda s: vx[s], len(vx))
        pr = va[["id", "label", "fold", "group"]].copy(); pr[PC] = C; pr.to_csv(f"{out}/fold{f}.csv", index=False)
        pm = va[["id", "label", "fold", "group"]].copy(); pm[PC] = M; pm.to_csv(f"{out}/fold{f}_mirror.csv", index=False)
        json.dump(dict(arm=arm, seed=seed, fold=f, history=h, weight_sha256=WSHA, gpu=index, ntrain=NTRAIN, train_views="D4",
                       backend="cpu-smoke" if SMOKE else "kaggle-t4-fp16", torch=torch.__version__), open(f"{out}/fold{f}.json", "w"), indent=1)
        print("GPU", index, "DONE-OOF seed", seed, "fold", f, f"{time.time() - T0:.0f}s", flush=True)
        TC, TM = predict(net, lambda s: np.stack([load(f"{TEST}/{i}.png", o) for i, o in zip(RO.id[s], RO.order[s])]), len(RO))
        np.savez_compressed(f"{out}/test_fold{f}.tmp.npz", c4=TC.astype(np.float32), mirror=TM.astype(np.float32)); os.replace(f"{out}/test_fold{f}.tmp.npz", f"{out}/test_fold{f}.npz")
        print("GPU", index, "DONE-TEST seed", seed, "fold", f, f"{time.time() - T0:.0f}s", flush=True)
        del net
        if not SMOKE: torch.cuda.empty_cache()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if SMOKE:
        JOBS[:] = [("vitl", SEEDS[0], 1)]; job(0, 1)
    else:
        import torch, torch.multiprocessing as mp
        n = torch.cuda.device_count(); print("torch", torch.__version__, "gpus", n, [torch.cuda.get_device_name(i) for i in range(n)], flush=True)
        mp.spawn(job, args=(n,), nprocs=n, join=True)
    done = {f"{a}_s{s}": sorted(os.listdir(f"{OUT}/{a}_s{s}")) for a, s in sorted({(a, s) for a, s, _ in JOBS}) if os.path.isdir(f"{OUT}/{a}_s{s}")}
    json.dump(dict(done=done, seconds=time.time() - T0), open(W + "/RESULT.json", "w"), indent=1); print("RESULT", done, flush=True)

# %% [markdown]
# ## 2. Run (seed 42, folds 1–4 on the two T4 GPUs)

# %%
import json, os, subprocess, sys, time
os.environ.setdefault("VITL_SEEDS", "42")
LOG = os.environ.get("VITL_KAGGLE_LOG")
if LOG:  # off Kaggle: show the stdout recorded by the Kaggle run of this cell, do not re-train
    print(f"[recorded log of the Kaggle run: {os.path.basename(LOG)}]\n")
    for line in "".join(r["data"] for r in json.load(open(LOG)) if r["stream_name"] == "stdout").splitlines(keepends=True):
        if "Warning" in line or "warn(" in line: continue
        print(line, end="")
        if line.startswith("total wall time"): break
else:
    t0 = time.time()
    proc = subprocess.Popen([sys.executable, "-u", "vitl_worker.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        if "Warning" in line or "warn(" in line: continue
        print(line, end="", flush=True)
    assert proc.wait() == 0, "worker failed"
    print(f"total wall time {(time.time() - t0) / 3600:.2f} h")

# %% [markdown]
# ## 3. Local performance: strict out-of-fold weighted F1 (seed 42)
#
# The four held-out folds together cover the 2,104 development images once. We compare the three TTA variants;
# **D4** was chosen *before* scoring, because training used D4 views.

# %%
import json
import numpy as np, pandas as pd
from sklearn.metrics import classification_report, f1_score
W = os.environ.get("KWORK", "/kaggle/working"); OUT = W + "/out"; PC = [f"p{i}" for i in range(10)]
seed = int(os.environ["VITL_SEEDS"].split(",")[0])
c4 = pd.concat([pd.read_csv(f"{OUT}/vitl_s{seed}/fold{f}.csv") for f in (1, 2, 3, 4)]).set_index("id").sort_index()
m4 = pd.concat([pd.read_csv(f"{OUT}/vitl_s{seed}/fold{f}_mirror.csv") for f in (1, 2, 3, 4)]).set_index("id").loc[c4.index]
y, fold = c4.label.to_numpy(), c4.fold.to_numpy()
P = {"C4 (rotations)": c4[PC].to_numpy(), "mirror C4": m4[PC].to_numpy(), "D4 = (C4 + mirror)/2": (c4[PC].to_numpy() + m4[PC].to_numpy()) / 2}
wf1 = lambda y, p: f1_score(y, p.argmax(1), average="weighted")
rows = [{"TTA": k, **{f"fold {f}": wf1(y[fold == f], p[fold == f]) for f in (1, 2, 3, 4)}, "all (n=2104)": wf1(y, p)} for k, p in P.items()]
print(pd.DataFrame(rows).set_index("TTA").round(4).to_string())
for f in (1, 2, 3, 4):
    h = json.load(open(f"{OUT}/vitl_s{seed}/fold{f}.json"))["history"]
    print(f"fold {f}: final train loss {h[-1]['loss']:.4f}, {sum(e['seconds'] for e in h) / 60:.0f} min of training")
print(classification_report(y, P["D4 = (C4 + mirror)/2"].argmax(1), digits=3))

# %% [markdown]
# ## 4. Test predictions (fold ensemble)

# %%
ids = pd.read_csv(f"{OUT}/test_ids.csv").id
T = np.mean([(lambda z: (z["c4"] + z["mirror"]) / 2)(np.load(f"{OUT}/vitl_s{seed}/test_fold{f}.npz")) for f in (1, 2, 3, 4)], 0)
assert T.shape == (14736, 10) and np.allclose(T.sum(1), 1, atol=1e-3)
pd.DataFrame(T, columns=PC).assign(id=ids)[["id", *PC]].to_csv(f"{W}/vitl_s{seed}_test_d4.csv", index=False)
print("test D4 fold-ensemble:", T.shape, " predicted class counts:", np.bincount(T.argmax(1), minlength=10).tolist())
