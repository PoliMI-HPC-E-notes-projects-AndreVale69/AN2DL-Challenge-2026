"""Dark-sky robustness probe for the existing D2_full DINOv3 fold models (inference only).

Motivation (HP 2026-11-29): clean training sky medians lie in 32-37 (1st pct 32.3), but 12.7% of test
images have sky median <30 and 2.9% <20; MAD scales with the median, i.e. the shift is multiplicative
(gain ~0.5-0.8). The model normalises with fixed ImageNet mean/std, so gain is not cancelled.
Here each strict validation fold (1-4) is re-predicted with its own fold model under gains 0.8/0.65/0.5
(uint8 round+clip, before the usual crop/resize and 8-view D4 TTA). Fold 0 and test are not read.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

W = Path(__file__).resolve().parents[1] / "wave11_foundation_optimization_20261128"
SRC = W / "phase2/source"
sys.path.insert(0, str(SRC))
import worker  # noqa: E402
from core import ROOT, historical, read, verify, PC  # noqa: E402
from model import Foundation  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

OUT = Path(__file__).resolve().parent
JOBS = {"D2_full": W / "phase2/jobs/D2_full"}
GAINS = [0.8, 0.65, 0.5]


def main():
    extract, _ = historical()
    dev = "xpu" if torch.xpu.is_available() else "cpu"
    res = {}
    for name, job in JOBS.items():
        for fold in (1, 2, 3, 4):
            d = job / f"fold{fold}"
            cfg = read(d / "config.json")
            net = Foundation(cfg["variant"]).to(dev)
            st = torch.load(verify(d / "final.pt", read(d / "fit_digest.json")["sha256"]), weights_only=True)
            worker.restore(net, st["model"], worker.state_names(net))
            net.configure(worker.EPOCHS - 1); net.eval()
            val = pd.read_csv(d / "evaluation_membership.csv")
            raw = worker.read_images(val.id, ROOT / "data/train")
            for g in [1.0, *GAINS]:
                path = OUT / f"{name}_fold{fold}_gain{g}.csv"
                if not path.exists():
                    t = time.time()
                    x = np.clip(np.rint(raw.astype(np.float32) * g), 0, 255).astype(np.uint8)
                    p = worker.predict(net, x, val.id, "clean_d4", dev, extract)
                    fr = val[["id", "label", "fold"]].copy(); fr[PC] = p; fr.to_csv(path, index=False)
                    print(name, fold, g, f"{time.time()-t:.0f}s", flush=True)
            del net
    rows = []
    for g in [1.0, *GAINS]:
        fr = pd.concat([pd.read_csv(OUT / f"D2_full_fold{f}_gain{g}.csv") for f in (1, 2, 3, 4)])
        y, p = fr.label.to_numpy(), fr[PC].to_numpy().argmax(1)
        c = f1_score(y, p, average=None, labels=range(10), zero_division=0)
        rows.append(dict(gain=g, wF1=f1_score(y, p, average="weighted"), macro=c.mean(), c0=c[0], c6=c[6], c7=c[7],
                         pred_dist=np.bincount(p, minlength=10).tolist()))
    json.dump(rows, open(OUT / "results.json", "w"), indent=1, default=float)
    print(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    main()
