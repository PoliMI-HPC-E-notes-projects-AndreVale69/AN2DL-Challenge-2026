"""Paired safety-group bootstrap for the strict development diagnostics."""
from pathlib import Path
import numpy as np
import pandas as pd


def weighted_f1(c):
    support = c.sum(axis=-1)
    denom = support + c.sum(axis=-2)
    per_class = np.divide(2*c.diagonal(axis1=-2,axis2=-1),denom,
                          out=np.zeros_like(denom,dtype=float),where=denom>0)
    return (per_class*support).sum(axis=-1)/support.sum(axis=-1)


def compare(d, candidate, baseline):
    assert candidate.shape == baseline.shape == (len(d),10)
    y = d.label.to_numpy()
    a,b = candidate.argmax(1),baseline.argmax(1)
    groups = np.unique(d.group, return_inverse=True)[1]
    cells = np.zeros((groups.max()+1,2,10,10),dtype=np.int16)
    for i,pred in enumerate([a,b]):
        np.add.at(cells,(groups,i,y,pred),1)
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(2000):
        f = weighted_f1(cells[rng.integers(len(cells),size=len(cells))].sum(0))
        deltas.append(f[0]-f[1])
    f = weighted_f1(cells.sum(0))
    return dict(f1=f[0],delta=f[0]-f[1],ci=np.quantile(deltas,[.025,.975]).tolist(),
                rescued=int(((a==y)&(b!=y)).sum()),lost=int(((a!=y)&(b==y)).sum()))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]/"outputs/runs/hp"
    d = pd.read_csv(root/"wave5/strict_development.csv")
    hp = pd.read_csv(root/"wave5/oof/six_block/probabilities.csv").set_index("id").loc[d.id]
    baseline = hp[[f"p{i}" for i in range(10)]].to_numpy()
    probes = root/"hp6_probe_diagnostic"
    full = np.load(probes/"base_1_hard.npy")
    for tag in ["base_0.5_hard","base_1_uniform","base_1_neighbor","small_1_hard"]:
        print(tag,compare(d,np.load(probes/f"{tag}.npy"),full))
    print("frozen blend",compare(d,.75*baseline+.25*full,baseline))
    val = d[d.fold==4]
    trajectory = root/"hp6_trajectory_diagnostic"
    for p in sorted(trajectory.glob("*.npy")):
        print(p.stem,compare(val,np.load(p),baseline[d.fold==4]))
    smoothed = trajectory.with_name(trajectory.name+"_smooth0.1")
    if (smoothed/"epoch20.npy").exists() and (trajectory/"epoch20.npy").exists():
        replay = np.load(trajectory/"epoch20.npy")
        print("replay maximum probability difference",np.max(np.abs(replay-baseline[d.fold==4])))
        for path in sorted(smoothed.glob("*.npy")):
            matched = np.load(trajectory/path.name)
            print("smoothed",path.stem,"vs matched control",compare(val,np.load(path),matched))
    representation = root/"hp6_representation_diagnostic"
    full_rep = np.load(representation/"strength1.0.npy")
    for strength in (0.,.5):
        p = np.load(representation/f"strength{strength}.npy")
        print("representation",strength,"vs fully adapted",compare(val,p,full_rep))
    if (trajectory/"average12_16_20.npy").exists():
        checkpoints = [np.load(trajectory/f"epoch{e}.npy") for e in (12,16,20)]
        print("mean checkpoint probabilities vs epoch20",compare(val,np.mean(checkpoints,axis=0),checkpoints[-1]))
