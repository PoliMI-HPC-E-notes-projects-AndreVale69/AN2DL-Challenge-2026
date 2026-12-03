"""HP job (2026-12-03, HP6 seed bag deployment): seed-variant copy of src/hp_x58_hp6_fold_test.py for checkpoints from src/hp_wave5_seed.py.
Original purpose (X58, 2026-12-01): fold-honest HP6 teacher outputs for semi-supervised work.
For each strict outer fold f in 1-4, the wave5 six_block fold-f checkpoint (trained on folds != f only) predicts
  (a) all 14,736 test images (channel order corrected with the frozen posterior argmax, as Kaggle k16) and
  (b) all 2,104 strict development images (clean),
with 4 rotation views: mean softmax probabilities + mean head-input (CLS) features. Outputs feed the kNN/label-propagation graph
(fold-f encoder for every node) and Noisy-Student/co-training teacher caches. Reproduction check: fold-f validation rows must match
the archived wave5 fold probabilities. GPU thermal governor (90 C limit unchanged). No labels of fold f are used. No upload."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hp_independent_v3_hp6 as V
from hp_foundation import ROOT, MEAN, STD, sha
from hp_wave2 import DEVICE
from hp_runtime_safety import ThermalGovernor
SEED = int(sys.argv[1]); assert SEED != 42
OUT = ROOT / f"outputs/runs/hp/hp6_seed_fold_test/s{SEED}"; OUT.mkdir(parents=True, exist_ok=True)
CK = ROOT / f"outputs/runs/hp/wave5/train_s{SEED}/six_block"
GOV = ThermalGovernor(heartbeat=OUT / "heartbeat.json")


def tensor(a):
    x = np.asarray(Image.fromarray(a).resize((224, 224), Image.Resampling.BICUBIC), np.float32) / 255
    return torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1).copy())


def load(path, order="RGB"):
    with Image.open(path) as im: a = np.asarray(im.convert("RGB"))
    return a if order == "RGB" else a[..., ["RGB".index(c) for c in "".join("RGB"[order.index(c)] for c in "RGB")]]


def main():
    torch.set_num_threads(8)
    ro = pd.read_csv(ROOT / "outputs/runs/hp/kaggle_d2arms_20261130/bundle7/test_rgb_order.csv"); assert len(ro) == 14736 and (ro.order != "RGB").sum() == 4522
    dev = pd.read_csv(ROOT / "outputs/runs/hp/kaggle_d2arms_20261130/bundle/strict_development.csv"); assert len(dev) == 2104
    folds = [int(a) for a in sys.argv[2:]] or [1, 2, 3, 4]
    for f in folds:
        o = OUT / f"fold{f}"
        if (o / "DONE").exists(): continue
        o.mkdir(exist_ok=True)
        ck = torch.load(CK / f"fold{f}/final.pt", map_location="cpu", weights_only=True)
        net, _ = V.new(); net.restore(ck["state"]); net.eval(); net.to(DEVICE); feat = {}
        net.head.register_forward_pre_hook(lambda m, inp: feat.__setitem__("x", inp[0].detach().float().cpu()))

        def run(arrs):
            x = torch.stack([tensor(a) for a in arrs]).to(DEVICE); lg, ft = [], []
            with torch.inference_mode():
                for v in range(4):
                    lg.append(net.images(torch.rot90(x, v, (-2, -1))).float().cpu().numpy()); ft.append(feat["x"].numpy())
            GOV.step(); return V.aggregate(np.stack(lg, 1), "prob"), np.mean(ft, 0)

        for name, ids, paths in (("dev", dev.id.tolist(), [(ROOT / "data/train" / f"{i}.png", "RGB") for i in dev.id]),
                                 ("test", ro.id.tolist(), [(ROOT / "data/test" / f"{i}.png", r) for i, r in zip(ro.id, ro.order)])):
            if (o / f"{name}_probs.npy").exists(): continue
            P = np.zeros((len(ids), 10), np.float32); Fe = np.zeros((len(ids), 768), np.float16); t = time.time(); GOV.cool()
            for j in range(0, len(ids), 32):
                p, fe = run([load(*q) for q in paths[j:j + 32]]); P[j:j + 32] = p; Fe[j:j + 32] = fe
                if j % 1600 == 0: print(f, name, j, len(ids), f"{time.time() - t:.0f}s", flush=True)
            assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-4)
            np.save(o / f"{name}_feats.npy", Fe); np.save(o / f"{name}_probs.npy", P)
            pd.Series(ids).to_csv(o / f"{name}_ids.csv", index=False, header=["id"])
        ref = pd.read_csv(CK / f"fold{f}/probabilities.csv").set_index("id"); P = np.load(o / "dev_probs.npy"); dv = dev.set_index("id")
        vi = [i for i in dev.id if i in ref.index]; ix = pd.Index(dev.id).get_indexer(vi)
        err = float(np.abs(P[ix] - ref.loc[vi, V.PC].to_numpy()).max()) if vi else None
        json.dump(dict(fold=f, repro_rows=len(vi), repro_max_abs=err, checkpoint_sha256=sha(CK / f"fold{f}/final.pt"), thermal=GOV.summary()), open(o / "provenance.json", "w"), indent=1, default=str)
        print("FOLD", f, "repro rows", len(vi), "max abs", err, flush=True); (o / "DONE").touch()


if __name__ == "__main__":
    main()
