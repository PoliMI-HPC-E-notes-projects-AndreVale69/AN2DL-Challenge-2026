"""Masked-patch adaptation (MPA) of DINOv2 ViT-B/14 on unlabeled competition images -- Astra proposal 2026-12-05, stages 1-2.
Predeclared before any result (frozen recipe = src/masked_patch_adaptation_smoke.ipynb, scaled to the full pool):
  pool      all 14,736 official test images minus the 7 verified dev->test same-field copies (Astra xhigh4 audit, RESEARCH_LOG_HP
            2026-12-01): test_00753 01502 13619 13366 03484 10439 01385 -> 14,729 images. No labels read. No fold-0 images read.
  view      frozen test_rgb_order.csv correction (as K21), 224 px bicubic, ImageNet norm; no augmentation; teacher and student see
            the identical view.
  teacher   official DINOv2 ViT-B/14 (sha 0b8b82f8...), frozen, eval; targets = x_norm_patchtokens (256 x 768) on the full image.
  student   copy of the teacher; only blocks[-2:] train. Mask: 16x16 patch grid in 4x4 tiles; per image 2 of the 4 central tiles and
            2 of the 12 outer tiles (64 patches) replaced by the encoder's mask token.
  loss      mean (1 - cosine) between student and teacher descriptors at masked positions (fp32).
  optim     AdamW lr 1e-5 (constant), wd .01, clip 1.0, batch 32, 2 passes (2 x 461 = 922 updates), seed 42. Dell XPU bf16 autocast.
  monitor   every 100 updates on a fixed probe (64 pool images, fixed masks): masked loss and top-1 retrieval of the correct image's
            hidden descriptor among the 64 images' descriptors at the same position (chance 1/64).
Output: adapted.pth (full student state_dict, fp32) + adapted.json (pool sha, history, governor). Thermal governor = K21 Dell verbatim.
"""
import copy, hashlib, importlib.util, json, math, os, sys, time
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from PIL import Image

W = os.path.expanduser("~/an2dl_mpa_20261205"); SMOKE = bool(os.environ.get("MPA_SMOKE")); OUT = W + ("/smoke" if SMOKE else "")
os.makedirs(OUT, exist_ok=True)
spec = importlib.util.spec_from_file_location("k21", os.path.expanduser("~/an2dl_overnight_20261203/k21dell/dell_k21save.py"))
k21 = importlib.util.module_from_spec(spec); spec.loader.exec_module(k21)
GOV = k21.ThermalGovernor(OUT + "/heartbeat.json")
torch.set_num_threads(int(os.environ.get("MPA_THREADS", "4"))); os.environ["XFORMERS_DISABLED"] = "1"
dev = torch.device("xpu"); AC = dict(device_type="xpu", dtype=torch.bfloat16)
from torch.nn.attention import sdpa_kernel, SDPBackend  # Dell XPU: grad-free fused bf16 SDPA fails; same patch as K21
_sdpa = F.scaled_dot_product_attention
def _sdpa_xpu(*a, **k):
    if torch.is_grad_enabled() and any(torch.is_tensor(v) and v.requires_grad for v in a): return _sdpa(*a, **k)  # frozen blocks -> math
    with sdpa_kernel(SDPBackend.MATH): return _sdpa(*a, **k)
F.scaled_dot_product_attention = _sdpa_xpu

V = os.path.expanduser("~/hp6dell/vendor"); WSHA = k21.WSHA
assert k21.sha(f"{V}/dinov2_vitb14_pretrain.pth") == WSHA
sys.path.insert(0, f"{V}/dinov2"); from dinov2.hub.backbones import dinov2_vitb14

# ---- stage 1: frozen pool ----
EXCL = ["test_00753", "test_01502", "test_13619", "test_13366", "test_03484", "test_10439", "test_01385"]
RO = pd.read_csv(os.path.expanduser("~/hp6dell/inputs/test_rgb_order.csv"))
assert len(RO) == 14736 and (RO.order != "RGB").sum() == 4522 and set(EXCL) <= set(RO.id)
pool = RO[~RO.id.isin(EXCL)].sort_values("id").reset_index(drop=True); assert len(pool) == 14729
pool_sha = hashlib.sha256("\n".join(pool.id).encode()).hexdigest()
if not SMOKE: pool.to_csv(f"{W}/pool_ids.csv", index=False)
if SMOKE: pool = pool.head(40)
print("pool", len(pool), pool_sha, flush=True)
TEST = os.path.expanduser("~/hp6dell/data/test")

def load(i, order):  # identical to K21 load() + prep() up to normalisation (uint8 bicubic resize, then /255)
    with Image.open(f"{TEST}/{i}.png") as im: a = np.asarray(im.convert("RGB"))
    a = a[..., [order.index(c) for c in "RGB"]]
    return np.asarray(Image.fromarray(a).resize((224, 224), Image.Resampling.BICUBIC), np.uint8)

t0 = time.time(); X = np.stack([load(i, o) for i, o in zip(pool.id, pool.order)]); print("loaded", X.shape, round(time.time() - t0), "s", flush=True)
MEAN = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)
def batch(ix): return (torch.from_numpy(X[ix]).to(dev).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD

CENTRAL = torch.tensor([5, 6, 9, 10]); OUTER = torch.tensor([n for n in range(16) if n not in (5, 6, 9, 10)])
def patch_mask(n, g):  # notebook's patch_mask verbatim
    tiles = torch.zeros(n, 16, dtype=torch.bool)
    for row in tiles:
        row[CENTRAL[torch.randperm(4, generator=g)[:2]]] = True; row[OUTER[torch.randperm(12, generator=g)[:2]]] = True
    return tiles.view(n, 4, 4).repeat_interleave(4, 1).repeat_interleave(4, 2).flatten(1)

torch.manual_seed(42); np.random.seed(42); torch.xpu.manual_seed_all(42); rng = np.random.default_rng(42); gm = torch.Generator().manual_seed(42)
teacher = dinov2_vitb14(pretrained=False); teacher.load_state_dict(torch.load(f"{V}/dinov2_vitb14_pretrain.pth", map_location="cpu", weights_only=True), strict=True)
teacher = teacher.to(dev).eval().requires_grad_(False); student = copy.deepcopy(teacher); student.blocks[-2:].requires_grad_(True)
trainable = [p for p in student.parameters() if p.requires_grad]; assert len(trainable) == sum(1 for _ in student.blocks[-2:].parameters())
opt = torch.optim.AdamW(trainable, lr=1e-5, weight_decay=.01)

def targets(x):
    with torch.no_grad(), torch.autocast(**AC): return teacher.forward_features(x)["x_norm_patchtokens"].float()
def pred(x, m):
    with torch.autocast(**AC): return student.forward_features(x, masks=m)["x_norm_patchtokens"].float()

pr_ix = np.sort(np.random.default_rng(7).choice(len(pool), min(64, len(pool)), replace=False)); pr_m = patch_mask(len(pr_ix), torch.Generator().manual_seed(7)).to(dev)
def probe():
    with torch.no_grad():
        x = batch(pr_ix); t = F.normalize(targets(x), dim=-1); p = F.normalize(pred(x, pr_m), dim=-1)
        loss = float((1 - (p * t).sum(-1))[pr_m].mean())
        sim = torch.einsum("ipd,jpd->pij", p, t)  # per position: student image i vs teacher image j
        hit = (sim.argmax(-1) == torch.arange(len(pr_ix), device=dev)[None]).T  # (i, p)
        return dict(probe_loss=loss, probe_top1=float(hit[pr_m].float().mean()))

bs = 8 if SMOKE else 32; passes = 1 if SMOKE else 2; hist = []; step = 0; T0 = time.time()
total = passes * math.ceil(len(pool) / bs); rec = dict(step=0, **probe()); hist.append(rec); print("PROBE", rec, flush=True)
for ep in range(passes):
    order = rng.permutation(len(pool)); lsum = 0.; nsum = 0
    for j in range(0, len(pool), bs):
        ix = np.sort(order[j:j + bs]); x = batch(ix); m = patch_mask(len(ix), gm).to(dev)
        t = targets(x); opt.zero_grad(set_to_none=True)
        loss = (1 - F.cosine_similarity(pred(x, m)[m], t[m], dim=-1)).mean()
        assert torch.isfinite(loss), "nonfinite loss"
        loss.backward(); gn = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True); opt.step(); step += 1
        lsum += float(loss) * len(ix); nsum += len(ix)
        GOV.step(); _tt = GOV.temp(); time.sleep(min(3.0, max(0.0, _tt - 77) * 0.3))  # K21 duty cycle verbatim
        if step % (2 if SMOKE else 100) == 0 or step == total:
            rec = dict(step=step, pass_=ep + 1, train_loss_running=lsum / nsum, grad_norm=float(gn), seconds=round(time.time() - T0), **probe())
            hist.append(rec); print("PROBE", rec, flush=True); json.dump(dict(history=hist), open(f"{OUT}/progress.json", "w"), indent=1)
    GOV.cool()
assert step == total
sd = {k: v.detach().float().cpu() for k, v in student.state_dict().items()}
ref = torch.load(f"{V}/dinov2_vitb14_pretrain.pth", map_location="cpu", weights_only=True)
changed = sorted({k.split(".")[1] for k in sd if not torch.equal(sd[k], ref[k].float())} if True else [])
assert set(sd) == set(ref) and all(k.startswith("blocks.") for k in sd if not torch.equal(sd[k], ref[k].float())), "only blocks may change"
torch.save(sd, f"{OUT}/adapted.pth.tmp"); os.replace(f"{OUT}/adapted.pth.tmp", f"{OUT}/adapted.pth")
h = hashlib.sha256(open(f"{OUT}/adapted.pth", "rb").read()).hexdigest()
json.dump(dict(pool_n=len(pool), pool_sha256=pool_sha, excluded=EXCL, updates=step, batch=bs, passes=passes, lr=1e-5, wd=.01, clip=1.,
               changed_blocks=changed, adapted_sha256=h, base_sha256=WSHA, history=hist, governor=GOV.summary(), torch=torch.__version__,
               seconds=round(time.time() - T0)), open(f"{OUT}/adapted.json", "w"), indent=1)
print("MPA DONE", step, "updates; changed blocks", changed, "sha", h, flush=True)
