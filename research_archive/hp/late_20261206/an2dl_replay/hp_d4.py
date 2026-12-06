"""Mirror TTA test (logbook 05/12 'Ask me in mirrors'), HP6 member, strict folds 1-4, seeds from argv. Inference only.
For every held-out image the fold model (never trained on it) scores 8 views: rot90^k (k=0..3) of the image and of its left-right
mirror. Saves raw logits (n, 8, 10); view order [r0 r1 r2 r3 | m r0..r3]. C4 = softmax-mean of views 0-3 (deployed; reproduction gate
vs archived probabilities.csv < 1e-4); D4 = softmax-mean of all 8. Clean images, no RGB policy (as the archived OOF)."""
import os, sys, time, json
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "4"
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, "/home/andre/AN2DL-HP-foundation/src")
import hp_independent_v3_hp6 as V
from hp_foundation import ROOT, MEAN, STD
from hp_wave2 import DEVICE
from hp_runtime_safety import ThermalGovernor

W5 = ROOT / "outputs/runs/hp/wave5"
DIRS = {42: W5 / "train/six_block", 43: W5 / "train_s43/six_block", 44: W5 / "train_s44/six_block"}
OUT = HERE / "out_d4"; OUT.mkdir(exist_ok=True)
GOV = ThermalGovernor(heartbeat=OUT / "heartbeat.json")


def tensor(a):
    x = np.asarray(Image.fromarray(a).resize((224, 224), Image.Resampling.BICUBIC), np.float32) / 255
    return torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1).copy())


def sm(z): z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)


def main():
    torch.set_num_threads(4)
    for seed in [int(s) for s in sys.argv[1:]]:
        for fold in (1, 2, 3, 4):
            dst = OUT / f"hp6_s{seed}_fold{fold}.npz"
            if dst.exists(): print("SKIP", dst.name, flush=True); continue
            d = DIRS[seed] / f"fold{fold}"
            ref = pd.read_csv(d / "probabilities.csv"); ids = ref.id.to_numpy(str); P0 = ref[V.PC].to_numpy(np.float64)
            ck = torch.load(d / "final.pt", map_location="cpu", weights_only=True); assert ck["epoch"] == 20
            net, _ = V.new(); net.restore(ck["state"]); net.eval(); net.to(DEVICE)
            L = np.zeros((len(ids), 8, 10), np.float32); t = time.time(); GOV.cool()
            for j in range(0, len(ids), 16):
                if j % 320 == 0: GOV.cool()
                x = []
                for i in ids[j:j + 16]:
                    with Image.open(ROOT / "data/train" / f"{i}.png") as im: x.append(tensor(np.asarray(im.convert("RGB"))))
                x = torch.stack(x).to(DEVICE); xm = torch.flip(x, (-1,))
                with torch.inference_mode():
                    L[j:j + 16] = np.stack([net.images(torch.rot90(z, v, (-2, -1))).float().cpu().numpy() for z in (x, xm) for v in range(4)], 1)
                GOV.step()
            c4 = V.aggregate(L[:, :4].astype(np.float64), "prob"); err = float(np.abs(c4 - P0).max()); print("REPRO", seed, fold, err, flush=True)
            assert err < 1e-4, err
            np.savez_compressed(dst.with_suffix(".tmp.npz"), ids=ids, label=ref.label.to_numpy(), group=ref.group.to_numpy(), fold=ref.fold.to_numpy(), logits=L)
            os.replace(dst.with_suffix(".tmp.npz"), dst)
            json.dump(dict(seed=seed, fold=fold, repro=err, seconds=time.time() - t, thermal=GOV.summary()), open(dst.with_suffix(".json"), "w"), indent=1, default=str)
            print("DONE", dst.name, f"{time.time()-t:.0f}s", flush=True)
            del net; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
