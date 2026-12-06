"""MaxViT-T (torchvision IMAGENET1K_V1) feasibility on HP GTX 1050 4 GB, 2026-12-05: synchronized step time + peak memory,
full fine-tune, 224 px, AdamW, fp16 autocast + GradScaler (Pascal has no bf16). Synthetic inputs; no data, no results."""
import time, sys, torch, torchvision
from torch import nn
dev = torch.device("cuda")
m = torchvision.models.maxvit_t(weights=torchvision.models.MaxVit_T_Weights.IMAGENET1K_V1)
m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 10); m.to(dev).train()
print("params M", round(sum(p.numel() for p in m.parameters()) / 1e6, 2))
opt = torch.optim.AdamW(m.parameters(), lr=1e-5); sc = torch.amp.GradScaler()
for ckpt in (False,):
    for bs in [int(b) for b in sys.argv[1:]] or (32, 16, 8):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            x = torch.randn(bs, 3, 224, 224, device=dev); y = torch.randint(0, 10, (bs,), device=dev); ts = []
            for i in range(6):
                torch.cuda.synchronize(); t = time.time(); opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", torch.float16): loss = nn.functional.cross_entropy(m(x).float(), y)
                sc.scale(loss).backward(); sc.step(opt); sc.update(); torch.cuda.synchronize(); ts.append(time.time() - t)
            st = sorted(ts[2:])[len(ts[2:]) // 2]
            print(f"bs {bs}: step {st:.3f}s  {bs/st:.1f} img/s  peak {torch.cuda.max_memory_allocated()/2**20:.0f} MiB  "
                  f"-> 20 ep x 1578 img = {20*1578/(bs/st)/60:.0f} min/fold (train only)", flush=True)
        except torch.OutOfMemoryError:
            print(f"bs {bs}: OOM", flush=True)
        del x
