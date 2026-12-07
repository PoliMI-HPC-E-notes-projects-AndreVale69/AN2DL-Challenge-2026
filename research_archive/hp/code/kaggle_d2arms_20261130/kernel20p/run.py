"""[k20p: TPU v5e-8 feasibility probe, 2026-12-02] Environment + speed only (random tensors, no data, no labels).
Checks torch/torch_xla versions, then on each of the 8 TPU cores independently (xmp.spawn, no collectives) runs the k19
ViT-L/14 'last 6 of 24 blocks' training step (bf16 autocast, fixed batch 32, C4 rotation via fixed-graph mask select)
and a batch-64 C4 inference step, timing steady-state steps after XLA compilation."""
import json, os, subprocess, sys, time
W = "/kaggle/working"
print(subprocess.run([sys.executable, "-m", "pip", "list"], capture_output=True, text=True).stdout[:0], flush=True)
import torch
print("torch", torch.__version__, flush=True)
try:
    import torch_xla; print("torch_xla", torch_xla.__version__, flush=True)
except Exception as e: print("NO torch_xla", repr(e), flush=True); raise
for mod in ("timm", "numpy", "PIL", "pandas", "sklearn"):
    try: m = __import__(mod); print(mod, getattr(m, "__version__", "?"), flush=True)
    except Exception as e: print("missing", mod, e, flush=True)


def find(name):
    for root, _, files in os.walk("/kaggle/input", followlinks=True):
        if name in files: return root
    raise SystemExit("missing " + name)


def job(index):
    os.environ["XFORMERS_DISABLED"] = "1"
    import torch_xla.core.xla_model as xm
    from torch import nn
    from torch.nn import functional as F
    dev = xm.xla_device(); B9 = find("dinov2_vitl14_pretrain.pth"); pkg = os.path.dirname(os.path.dirname(find("backbones.py")))
    sys.path.insert(0, pkg); from dinov2.hub import backbones
    m = backbones.dinov2_vitl14(pretrained=False); m.load_state_dict(torch.load(f"{B9}/dinov2_vitl14_pretrain.pth", map_location="cpu", weights_only=True))
    m.requires_grad_(False)
    for b in m.blocks[-6:]: b.requires_grad_(True)
    head = nn.Linear(1024, 10); m, head = m.to(dev), head.to(dev)
    params = [p for b in m.blocks[-6:] for p in b.parameters()] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=3e-5, weight_decay=.01)

    def fwd(x):
        with torch.no_grad():
            z = m.prepare_tokens_with_masks(x)
            for b in m.blocks[:-6]: z = b(z)
        for b in m.blocks[-6:]: z = b(z)
        return head(m.norm(z)[:, 0])

    def rot(x, r):  # fixed graph: all 4 rotations, select per sample
        R = torch.stack([torch.rot90(x, k, (-2, -1)) for k in range(4)], 1)
        return (R * F.one_hot(r, 4).to(x.dtype)[:, :, None, None, None]).sum(1)
    g = torch.Generator().manual_seed(index); res = {}
    for name, n in (("train", 25), ("infer", 10)):
        ts = []
        for s in range(n):
            t0 = time.time()
            if name == "train":
                x = torch.randn(32, 3, 224, 224, generator=g).to(dev); y = torch.randint(0, 10, (32,), generator=g).to(dev); r = torch.randint(0, 4, (32,), generator=g).to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("xla", dtype=torch.bfloat16): loss = F.cross_entropy(fwd(rot(x, r)).float(), y)
                loss.backward(); nn.utils.clip_grad_norm_(params, 1.); opt.step(); xm.mark_step(); loss.item()
            else:
                x = torch.randn(64, 3, 224, 224, generator=g).to(dev)
                with torch.no_grad(), torch.autocast("xla", dtype=torch.bfloat16):
                    P = sum(F.softmax(fwd(torch.rot90(x, k, (-2, -1))).float(), 1) for k in range(4)) / 4
                xm.mark_step(); P.cpu()
            ts.append(time.time() - t0)
        res[name] = dict(first=round(ts[0], 1), second=round(ts[1], 1), steady=round(sum(ts[5:]) / len(ts[5:]), 3))
    print("CORE", index, json.dumps(res), flush=True)
    json.dump(res, open(f"{W}/core{index}.json", "w"))


if __name__ == "__main__":
    import torch_xla.distributed.xla_multiprocessing as xmp
    t0 = time.time(); xmp.spawn(job, args=()); print("TOTAL", round(time.time() - t0), flush=True)
