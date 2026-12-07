"""Stage B — sensitivity of existing fold-4 models to controlled photometric changes.

Paired design: the same 603 clean fold-4 development galaxies (never used to train these
checkpoints) are presented under each transformation; geometry is unchanged.
Transformation parameters are fixed a priori (standard torchvision-like magnitudes);
nothing is fitted to test images. Probabilities are cached per (model, condition).
Usage: PYTHONPATH=outputs/runs/dell/direct_deps uv run --locked --no-sync python .../ps_stageB.py [models...]
"""
import sys, json, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import ps_models as M, ps_transforms as T

ROOT = M.ROOT; O = ROOT / 'outputs/runs/dell/photometric_shift'; P = O / 'results/stageB_probs'; P.mkdir(parents=True, exist_ok=True)

def conditions():
    C = {'identity': []}
    for p in ['RBG', 'GRB', 'GBR', 'BRG', 'BGR']: C[f'perm_{p}'] = [('permute', p)]
    C['grayscale'] = [('saturation', 0.0)]
    for s in (0.5, 2.0, 3.0): C[f'sat_{s}'] = [('saturation', s)]
    for g in (0.5, 0.7, 1.4, 2.0): C[f'gamma_{g}'] = [('gamma', g)]
    for b in (0.6, 1.5): C[f'gain_{b}'] = [('brightness', b)]
    for c in (0.6, 1.5): C[f'contrast_{c}'] = [('contrast', c)]
    for s in (0.7, 1.0, 1.5): C[f'blur_{s}'] = [('blur', s)]
    C['hue_+0.15'] = [('hue', 0.15)]
    C['noise_8'] = 'noise'
    C['mixture_A'] = 'mixture'
    return C

def seed_of(id_, tag):
    return int.from_bytes(hashlib.sha256(f'psB|{tag}|{id_}'.encode()).digest()[:8], 'little')

def mixture_spec(id_):
    """A-priori 'photometric mixture' benchmark: each family drawn independently per image."""
    r = np.random.default_rng(seed_of(id_, 'mixA'))
    spec = []
    if r.random() < 0.5: spec.append(('gamma', float(np.exp(r.uniform(np.log(0.5), np.log(2.0))))))
    if r.random() < 0.3: spec.append(('blur', float(r.uniform(0.5, 1.5))))
    if r.random() < 0.3: spec.append(('saturation', float(np.exp(r.uniform(np.log(0.5), np.log(2.0))))))
    if r.random() < 0.5: spec.append(('permute', ['RBG', 'GRB', 'GBR', 'BRG', 'BGR'][r.integers(5)]))
    return spec

def transform(img, id_, spec):
    if spec == 'noise':
        r = np.random.default_rng(seed_of(id_, 'noise8'))
        return np.clip(np.rint(img.astype(np.float32) + r.normal(0, 8, img.shape)), 0, 255).astype(np.uint8)
    if spec == 'mixture':
        spec = mixture_spec(id_)
    return T.apply(img, spec)

def fold4():
    m = pd.read_csv(ROOT / 'outputs/manifests/data_manifest_v1.csv')
    d = m[(~m.grey) & (~m.blank) & (m.overlay_decision == 'clean') & (m.fold == 4)].sort_values('id').reset_index(drop=True)
    assert len(d) == 603
    return d

def main(models):
    d = fold4(); X = np.load(ROOT / 'outputs/cache/train_u8.npy', mmap_mode='r')
    ix = {k: i for i, k in enumerate(pd.read_csv(ROOT / 'data/train.csv').id)}
    base = [np.asarray(X[ix[i]]) for i in d.id]
    C = conditions(); log = []
    for name in models:
        model = M.build(name)
        for cname, spec in C.items():
            out = P / f'{name}__{cname}.npy'
            if out.exists(): continue
            t = time.perf_counter()
            imgs = [transform(im, i, spec) for im, i in zip(base, d.id)]
            t1 = time.perf_counter()
            p = M.predict(model, imgs)
            np.save(out, p.astype(np.float32))
            log.append(dict(model=name, condition=cname, transform_s=t1 - t, infer_s=time.perf_counter() - t1))
            print(log[-1], flush=True)
        del model
    d[['id', 'label', 'group', 'fold']].to_csv(O / 'results/stageB_ids.csv', index=False)
    if log:
        pd.DataFrame(log).to_csv(O / f'results/stageB_timing_{"_".join(models)}.csv', index=False)

if __name__ == '__main__':
    main(sys.argv[1:] or ['x58', 'dell', 'hp'])
