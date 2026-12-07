"""X58 job (Astra 6.2 high #7, exp. 2, 2026-12-02): D4 test-time views for HP6 on strict OOF, no training.
For each strict fold f in 1-4, the wave5 six_block fold-f checkpoint (trained on folds != f) predicts its own held-out fold-f
rows on the 4 rotations of the horizontally reflected image (clean RGB). Saved as mean softmax; the scorer on HP averages them
equally with the archived 4 C4 views. Reproduction check: un-flipped C4 views must match the archived probabilities.
GPU thermal governor (90 C limit unchanged). No labels used, no test images, no upload."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hp_independent_v3_hp6 as V
from hp_foundation import ROOT, MEAN, STD, sha
from hp_wave2 import DEVICE
from hp_runtime_safety import ThermalGovernor
OUT = ROOT / "outputs/runs/hp/x58_hp6_d4_20261202"; OUT.mkdir(parents=True, exist_ok=True)
CK = ROOT / "outputs/runs/hp/wave5/train/six_block"
GOV = ThermalGovernor(heartbeat=OUT / "heartbeat.json")


def tensor(a):
    x = np.asarray(Image.fromarray(a).resize((224, 224), Image.Resampling.BICUBIC), np.float32) / 255
    return torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1).copy())


def main():
    torch.set_num_threads(8)
    dev = pd.read_csv(ROOT / "inputs/strict_development.csv"); assert len(dev) == 2104
    for f in (1, 2, 3, 4):
        o = OUT / f"fold{f}"
        if (o / "DONE").exists(): continue
        o.mkdir(exist_ok=True); va = dev[dev.fold.eq(f)].reset_index(drop=True)
        ck = torch.load(CK / f"fold{f}/final.pt", map_location="cpu", weights_only=True)
        net, _ = V.new(); net.restore(ck["state"]); net.eval(); net.to(DEVICE)
        Pc = np.zeros((len(va), 10), np.float32); Pf = np.zeros((len(va), 10), np.float32); t = time.time(); GOV.cool()
        for j in range(0, len(va), 32):
            arrs = []
            for i in va.id[j:j + 32]:
                with Image.open(ROOT / "data/train" / f"{i}.png") as im: arrs.append(np.asarray(im.convert("RGB")))
            x = torch.stack([tensor(a) for a in arrs]).to(DEVICE)
            with torch.inference_mode():
                for P, z in ((Pc, x), (Pf, torch.flip(x, (-1,)))):
                    lg = [net.images(torch.rot90(z, v, (-2, -1))).float().cpu().numpy() for v in range(4)]
                    P[j:j + len(arrs)] = V.aggregate(np.stack(lg, 1), "prob")
            GOV.step()
        assert np.isfinite(Pf).all() and np.allclose(Pf.sum(1), 1, atol=1e-4)
        ref = pd.read_csv(CK / f"fold{f}/probabilities.csv").set_index("id").loc[va.id, V.PC].to_numpy()
        err = float(np.abs(Pc - ref).max())
        out = va[["id", "label", "fold", "group"]].copy(); out[V.PC] = Pf; out.to_csv(o / "flip_c4.csv", index=False)
        json.dump(dict(fold=f, rows=len(va), repro_max_abs=err, seconds=time.time() - t, checkpoint_sha256=sha(CK / f"fold{f}/final.pt"),
                       thermal=GOV.summary()), open(o / "provenance.json", "w"), indent=1, default=str)
        print("FOLD", f, "rows", len(va), "repro max abs", err, f"{time.time() - t:.0f}s", flush=True); (o / "DONE").touch()


if __name__ == "__main__":
    main()
