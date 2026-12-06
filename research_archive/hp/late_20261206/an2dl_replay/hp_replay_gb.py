"""HP6 seed 42 replay under the out-of-fold GB detector (gb_post_oof.npz). For every GB-flagged image-variant, HP6 is
scored (C4 mean, as deployed) under each undone order with GB posterior >= .01; gbsoft = posterior-weighted average over
those orders (renormalised; HP6 deployed rule), gbhard = argmax-order undo. Unflagged -> the stored ident prediction.
Output s42_fold{f}_gb.npz: prob_gb (6 variants, 2 policies, n, 10) + per-order scores of the flagged cases."""
import os, sys, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "4"
from pathlib import Path
import numpy as np, torch
from PIL import Image
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, "/home/andre/AN2DL-HP-foundation/src")
import replay_common as RC
import hp_independent_v3_hp6 as V
from hp_foundation import ROOT, MEAN, STD
from hp_wave2 import DEVICE
from hp_runtime_safety import ThermalGovernor
OUT = HERE / "out_hp6"; GOV = ThermalGovernor(heartbeat=OUT / "heartbeat_gb.json")
G = np.load(HERE / "gb_post_oof.npz"); gidx = {i: j for j, i in enumerate(G["ids"])}


def tensor(a):
    x = np.asarray(Image.fromarray(a).resize((224, 224), Image.Resampling.BICUBIC), np.float32) / 255
    return torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1).copy())


torch.set_num_threads(4)
for fold in (1, 2, 3, 4):
    dst = OUT / f"s42_fold{fold}_gb.npz"
    if dst.exists(): continue
    z = np.load(OUT / f"s42_fold{fold}.npz"); ids = z["ids"]; n = len(ids)
    post = np.stack([G["post"][:, gidx[i]] for i in ids], 1)  # (6 variants, n, 6)
    ck = torch.load(ROOT / f"outputs/runs/hp/wave5/train/six_block/fold{fold}/final.pt", map_location="cpu", weights_only=True)
    net, _ = V.new(); net.restore(ck["state"]); net.eval(); net.to(DEVICE)

    def member(arrs):
        out = []
        for j in range(0, len(arrs), 16):
            x = torch.stack([tensor(a) for a in arrs[j:j + 16]]).to(DEVICE)
            with torch.inference_mode():
                lg = np.stack([net.images(torch.rot90(x, v, (-2, -1))).float().cpu().numpy() for v in range(4)], 1)
            GOV.step(); out.append(V.aggregate(lg, "prob"))
        return np.concatenate(out) if out else np.zeros((0, 10))

    def load(i):
        with Image.open(ROOT / "data/train" / f"{i}.png") as im: return np.asarray(im.convert("RGB"))

    PG = np.repeat(z["prob"][:, :1], 2, 1).copy()  # default: ident
    jobs, arrs, t = [], [], time.time(); GOV.cool()
    for i in range(n):
        raw = None
        for vi, v in enumerate(RC.VARIANTS):
            p = post[vi, i]; k = int(p.argmax())
            if not (k != 0 and p[k] >= .8): continue
            raw = load(ids[i]) if raw is None else raw; img = RC.variant(raw, ids[i], v)
            for c in range(1, 6):
                if p[c] >= .01: jobs.append((i, vi, c)); arrs.append(RC.permute(img, RC.inverse(RC.ORDERS[c])))
        if len(arrs) >= 256 or i == n - 1:
            pr = member(arrs); sc = {}
            for (ii, vi, c), q in zip(jobs, pr): sc.setdefault((ii, vi), {})[c] = q
            for (ii, vi), s in sc.items():
                p = post[vi, ii]; s[0] = z["prob"][vi, 0, ii]; keep = [c for c in range(6) if p[c] >= .01]; w = p[keep] / p[keep].sum()
                PG[vi, 0, ii] = sum(wi * s[c] for wi, c in zip(w, keep)); PG[vi, 1, ii] = s[int(p.argmax())]
            jobs, arrs = [], []
            print("GB fold", fold, i + 1, n, f"{time.time()-t:.0f}s", flush=True)
    np.savez_compressed(dst, ids=ids, prob_gb=PG, policies=np.array(["gbsoft", "gbhard"]), post_gb=post)
    print("DONE", dst.name, f"{time.time()-t:.0f}s", flush=True)
    del net; torch.cuda.empty_cache()
