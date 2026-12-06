"""Cross-fitted diagnostic on cached C4 representations, strict folds only."""
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import f1_score, log_loss
from torch import nn

from hp_wave5_probes import features, load_strict, W5


def run():
    torch.set_num_threads(2)
    d = load_strict()
    columns = [f"p{i}" for i in range(10)]
    ref = pd.read_csv(W5 / "oof/six_block/probabilities.csv").set_index("id").loc[d.id]
    assert np.array_equal(ref.label, d.label) and np.array_equal(ref.fold, d.fold)
    original = ref[columns].to_numpy()
    out = W5.parent / "hp6_probe_diagnostic"
    out.mkdir(exist_ok=True)
    for size in ("base", "small"):
        cls, radial, _ = features(size, d)
        x = torch.from_numpy(np.concatenate([cls, radial], axis=-1))
        y = torch.tensor(d.label.to_numpy())
        for fraction, objective in [(1,"hard"), (.5,"hard"), (1,"neighbor"), (1,"uniform")]:
            if size == "small" and (fraction != 1 or objective != "hard"):
                continue
            prob = np.zeros_like(original)
            for fold in range(1,5):
                tr = np.flatnonzero(d.fold != fold)
                va = np.flatnonzero(d.fold == fold)
                # Nested group sample. Keep number of draws and updates fixed.
                groups = np.random.default_rng(42).permutation(d.group.iloc[tr].unique())
                sub = tr[d.group.iloc[tr].isin(groups[:round(len(groups)*fraction)])]
                targets = nn.functional.one_hot(y,10).float()
                if objective == "uniform":
                    targets = .9*targets + .01
                elif objective == "neighbor":
                    vectors = x[sub].mean(1).numpy()
                    near = NearestNeighbors(metric="cosine").fit(vectors).kneighbors(vectors, n_neighbors=12, return_distance=False)
                    neighbors = [sub[row[d.group.to_numpy()[sub[row]] != d.group.iloc[i]][:8]] for i,row in zip(sub,near)]
                    assert all(len(k)==8 for k in neighbors)
                    targets[sub] = .9*targets[sub] + .1*targets[np.stack(neighbors)].mean(1)
                torch.manual_seed(42)
                head = nn.Sequential(nn.LayerNorm(x.shape[-1]), nn.Linear(x.shape[-1],10))
                opt = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,24)
                for epoch in range(24):
                    rng = np.random.default_rng(1042+epoch)
                    order = np.concatenate([rng.permutation(sub) for _ in range(int(np.ceil(len(tr)/len(sub))))])[:len(tr)]
                    views = rng.integers(0,4,len(order))
                    for start in range(0,len(order),64):
                        rows = order[start:start+64]
                        opt.zero_grad()
                        logits = head(x[rows,views[start:start+64]])
                        nn.functional.cross_entropy(logits,targets[rows]).backward()
                        opt.step()
                    sched.step()
                with torch.no_grad():
                    prob[va] = head(x[va]).softmax(-1).mean(1).numpy()
            tag = f"{size}_{fraction}_{objective}"
            np.save(out / f"{tag}.npy",prob)
            for weight in (1,.25):
                p = weight*prob + (1-weight)*original
                print(tag, weight, f1_score(y,p.argmax(1),average="weighted"), log_loss(y,p), flush=True)


if __name__ == "__main__":
    run()
