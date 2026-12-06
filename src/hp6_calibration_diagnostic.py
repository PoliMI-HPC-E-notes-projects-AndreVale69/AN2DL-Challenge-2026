"""Fixed T=2 before or after averaging four rotations, all strict OOF rows."""
import numpy as np
import pandas as pd
from scipy.special import softmax
from hp_wave5_audit import W5,load_strict
from hp_wave3 import score
from hp6_diagnostic_summary import compare


def main():
    d = load_strict()
    ref = pd.read_csv(W5/"oof/six_block/probabilities.csv").set_index("id").loc[d.id]
    baseline = ref[[f"p{i}" for i in range(10)]].to_numpy()
    candidate = np.empty_like(baseline)
    for fold in range(1,5):
        mask = d.fold==fold
        z = np.load(W5/f"train/six_block/fold{fold}/view_logits.npz")
        assert np.array_equal(z["ids"],d.id[mask])
        assert np.allclose(softmax(z["logits"],axis=-1).mean(1),baseline[mask],atol=1e-6)
        candidate[mask] = softmax(z["logits"]/2,axis=-1).mean(1)
    for name,p in [("original",baseline),("T2 after averaging",softmax(np.log(baseline)/2,axis=-1)),("T2 before averaging",candidate)]:
        s = score(d,p)
        print(name,{k:s[k] for k in ["weighted_f1","macro_f1","nll","ece15","brier"]},compare(d,p,baseline))


if __name__ == "__main__":
    main()
