"""Corruption replay, HP6 member (DINOv2 ViT-B/14 six-block), strict folds 1-4, seeds from argv.

For every held-out image of fold f the fold-f model (never trained on it) scores 6 variants x up to 6 undone orders,
C4 probability-mean TTA exactly as deployed. Output per seed/fold: npz with ids, posterior (6 variants x 6 orders)
and probabilities P[variant, policy, image, class]. Resumable per fold. Reproduction gate: clean/ident must equal the
archived fold probabilities.csv (max abs < 1e-4). Thermal governor unchanged (hp_runtime_safety defaults).
"""
import os, sys, time, json
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "4"
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, "/home/andre/AN2DL-HP-foundation/src")
import replay_common as RC
import hp_independent_v3_hp6 as V
from hp_foundation import ROOT, MEAN, STD
from hp_wave2 import DEVICE
from hp_runtime_safety import ThermalGovernor

W5 = ROOT / "outputs/runs/hp/wave5"
DIRS = {42: W5 / "train/six_block", 43: W5 / "train_s43/six_block", 44: W5 / "train_s44/six_block"}
OUT = HERE / "out_hp6"; OUT.mkdir(exist_ok=True)
GOV = ThermalGovernor(heartbeat=OUT / "heartbeat.json")
POST = RC.Posterior(HERE / "permutation_model.json")


def tensor(a):
    x = np.asarray(Image.fromarray(a).resize((224, 224), Image.Resampling.BICUBIC), np.float32) / 255
    return torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1).copy())


def main():
    torch.set_num_threads(4)
    for seed in [int(s) for s in sys.argv[1:]]:
        for fold in (1, 2, 3, 4):
            dst = OUT / f"s{seed}_fold{fold}.npz"
            if dst.exists(): print("SKIP", dst.name, flush=True); continue
            d = DIRS[seed] / f"fold{fold}"
            ref = pd.read_csv(d / "probabilities.csv"); ids = ref.id.to_numpy(str); P0 = ref[V.PC].to_numpy(np.float64)
            ck = torch.load(d / "final.pt", map_location="cpu", weights_only=True); assert ck["epoch"] == 20
            net, _ = V.new(); net.restore(ck["state"]); net.eval(); net.to(DEVICE)

            def member(arrs):
                out = []
                for j in range(0, len(arrs), 16):
                    x = torch.stack([tensor(a) for a in arrs[j:j + 16]]).to(DEVICE)
                    with torch.inference_mode():
                        lg = np.stack([net.images(torch.rot90(x, v, (-2, -1))).float().cpu().numpy() for v in range(4)], 1)
                    GOV.step(); out.append(V.aggregate(lg, "prob"))
                return np.concatenate(out)

            def load(i):
                with Image.open(ROOT / "data/train" / f"{i}.png") as im: return np.asarray(im.convert("RGB"))

            GOV.cool()
            err = float(np.abs(member([load(i) for i in ids[:16]]) - P0[:16]).max()); print("REPRO", seed, fold, err, flush=True)
            assert err < 1e-4, err
            n = len(ids); PR = np.zeros((6, 6, n)); PP = np.zeros((6, 3, n, 10)); t = time.time()
            for s in range(0, n, 16):
                if s % 160 == 0: GOV.cool()
                ii = range(s, min(s + 16, n)); jobs = []; arrs = []
                for i in ii:
                    raw = load(ids[i])
                    for vi, v in enumerate(RC.VARIANTS):
                        img = RC.variant(raw, ids[i], v); post = POST(img); PR[vi, :, i] = post
                        for c, a in RC.requests(img, post): jobs.append((i, vi, c)); arrs.append(a)
                probs = member(arrs); sc = {}
                for (i, vi, c), p in zip(jobs, probs): sc.setdefault((i, vi), {})[c] = p
                for (i, vi), scored in sc.items(): PP[vi, :, i] = RC.combine(PR[vi, :, i], scored)
                if s % 160 == 0: print("S", seed, "F", fold, s + len(ii), n, f"{time.time()-t:.0f}s views/img {len(arrs)/len(ii):.1f}", flush=True)
            assert np.abs(PP[0, 0] - P0).max() < 1e-4
            np.savez_compressed(dst.with_suffix(".tmp.npz"), ids=ids, label=ref.label.to_numpy(), group=ref.group.to_numpy(),
                                fold=ref.fold.to_numpy(), post=PR, prob=PP, variants=np.array(RC.VARIANTS), policies=np.array(RC.POLICIES))
            os.replace(dst.with_suffix(".tmp.npz"), dst)
            json.dump(dict(seed=seed, fold=fold, repro=err, seconds=time.time() - t, thermal=GOV.summary()),
                      open(dst.with_suffix(".json"), "w"), indent=1, default=str)
            print("DONE", dst.name, f"{time.time()-t:.0f}s", flush=True)
            del net; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
