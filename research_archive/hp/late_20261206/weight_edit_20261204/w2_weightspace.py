"""Level-2 weight-space edits on HP6 (DINOv2 ViT-B/14, last 6 blocks fine-tuned), strict folds 1-4.

For every fold f we load the fold-f models (trained on the other three folds only) for seeds
43 and 44 and evaluate, on the held-out fold-f images with C4 probability-mean inference:
  s43, s44                    unchanged (reproduction check vs stored view_logits.npz)
  soup                        uniform average of all trainable weights of s43 and s44
  wise_s{43,44}_a{A}          WiSE-FT: 6 fine-tuned blocks = pre + A*(ft - pre), head unchanged
  wise_soup_a{A}              WiSE-FT applied to the soup
Nothing is fitted on fold f. Output: wspace/fold{f}.npz with view logits per config.
The frozen first 6 blocks are computed from images with the vendored pretrained checkpoint
(the archived prefix cache is not needed).
"""
import sys, time
from pathlib import Path
import numpy as np, torch
SRC = Path.home() / "AN2DL-HP-foundation/src"; sys.path.insert(0, str(SRC))
from hp_wave5_train import new, SPECS
from hp_wave5_audit import load_strict
from hp_foundation import load_image
from hp_wave2 import DEVICE, prefix

W5 = Path.home() / "AN2DL-HP-foundation/outputs/runs/hp/wave5"
OUT = Path(__file__).resolve().parent / "wspace"; OUT.mkdir(exist_ok=True)
ALPHAS = (0.5, 0.7, 0.85)
SEEDS = (43, 44)
torch.set_num_threads(4)


def run():
    d = load_strict()
    net, _ = new(SPECS["six_block"]); net.eval()
    pre = net.train_state()  # pretrained blocks (+ an unused random head)
    for fold in (1, 2, 3, 4):
        if (OUT / f"fold{fold}.npz").exists(): print("skip fold", fold); continue
        ft = {s: torch.load(W5 / f"train_s{s}/six_block/fold{fold}/final.pt", map_location="cpu", weights_only=True) for s in SEEDS}
        for s in SEEDS: assert ft[s]["config"]["fold"] == fold and ft[s]["config"]["seed"] == s and ft[s]["epoch"] == 20
        st = {f"s{s}": ft[s]["state"] for s in SEEDS}
        st["soup"] = {k: sum(ft[s]["state"][k] for s in SEEDS) / len(SEEDS) for k in st["s43"]}

        def wise(base, a):
            return {k: (pre[k] + a * (v - pre[k])) if not k.startswith("head") else v for k, v in base.items()}
        for a in ALPHAS:
            for nm in ("s43", "s44", "soup"):
                st[f"wise_{nm}_a{a}"] = wise(st[nm], a)
        va = np.flatnonzero(d.fold.eq(fold).to_numpy()); ids = d.id.iloc[va].to_numpy(dtype=str)
        t0 = time.time(); Z = []
        net.restore(pre)
        with torch.inference_mode():
            for j in range(0, len(va), 16):
                ii = va[j:j + 16]
                Z.append(torch.stack([prefix(net.model, torch.stack([torch.rot90(load_image(d.id.iloc[i], 224), v, (-2, -1)) for i in ii]).to(DEVICE), 6).cpu() for v in range(4)], 1))
        Z = torch.cat(Z)  # (n, 4 views, tokens, dim)
        print(f"fold {fold} prefix {tuple(Z.shape)} {time.time() - t0:.0f}s", flush=True)
        res = {}
        with torch.inference_mode():
            for nm, s in st.items():
                net.restore(s); L = []
                for j in range(0, len(va), 32):
                    z = Z[j:j + 32].to(DEVICE)
                    L.append(torch.stack([net(z[:, v]) for v in range(4)], 1).float().cpu().numpy())
                res[nm] = np.concatenate(L)
        stored = {s: np.load(W5 / f"train_s{s}/six_block/fold{fold}/view_logits.npz") for s in SEEDS}
        for s in SEEDS:
            assert (stored[s]["ids"] == ids).all()
            print(f"  repro s{s} max|dlogit| {np.abs(stored[s]['logits'] - res[f's{s}']).max():.4f} argmax agree {(stored[s]['logits'].mean(1).argmax(1) == res[f's{s}'].mean(1).argmax(1)).mean():.4f}", flush=True)
        np.savez_compressed(OUT / f"fold{fold}.npz", ids=ids, names=np.array(list(res)), logits=np.stack(list(res.values())))
        print(f"fold {fold} done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    run()
