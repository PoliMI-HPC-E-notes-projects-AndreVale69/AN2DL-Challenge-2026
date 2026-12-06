"""Verify the read-only loaders reproduce each team's saved fold-4 probabilities."""
import sys, time, json; sys.path.insert(0, 'outputs/runs/dell/photometric_shift/src')
import numpy as np, pandas as pd, ps_models as M
from sklearn.metrics import f1_score
X = np.load('outputs/cache/train_u8.npy', mmap_mode='r'); ids = pd.read_csv('data/train.csv').id.tolist(); ix = {k: i for i, k in enumerate(ids)}
out = {}
for name, views in [('dell', 'd4'), ('hp', 'c4'), ('x58', 'ordinary')]:
    ref = pd.read_csv(M.REF[name]); ref = ref.sort_values('id').reset_index(drop=True)
    PC = [f'p{i}' for i in range(10)]
    t = time.perf_counter(); m = M.build(name)
    p = M.predict(m, [X[ix[i]] for i in ref.id], views=views)
    dt = time.perf_counter() - t
    r = ref[PC].to_numpy()
    out[name] = dict(n=len(ref), views=views, max_abs_diff=float(np.abs(p - r).max()), argmax_agree=float((p.argmax(1) == r.argmax(1)).mean()),
                     wF1_reproduced=float(f1_score(ref.label, p.argmax(1), average='weighted')), wF1_saved=float(f1_score(ref.label, r.argmax(1), average='weighted')), seconds=dt)
    print(name, out[name], flush=True)
    del m
json.dump(out, open('outputs/runs/dell/photometric_shift/results/stageB_model_verification.json', 'w'), indent=1)
