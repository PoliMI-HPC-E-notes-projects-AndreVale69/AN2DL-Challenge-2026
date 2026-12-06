"""Reference adapter: exposes the RESEARCH implementations behind a stable API.

A future consolidated package provides `impl_package.py` with the same function names and signatures;
`test_equivalence.py` then checks it against the golden fixtures produced from this module.

Design: wherever importing a research module would pull a heavy or machine-specific dependency chain,
the exact function (or inline expression) is extracted from the research source with `ast` and
executed. The golden values therefore come from the research code text itself, not from a
re-typed copy, and `SOURCES` records the SHA-256 of every file used.

Paths (read-only):
  WT  - Dell worktree (research + production scripts, pinned by approval hashes)
  XS  - X58 source transferred to the Dell (final_gate/x58_native_fold4/src)
  HS  - HP source transferred to the Dell (received_wave3_inference_20261125/src, hp_seed43_complete/src)
"""
import ast, hashlib, importlib.util, math, os, sys, types
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image

MAIN = Path(os.environ.get('AN2DL_MAIN', Path(__file__).resolve().parents[3]))
WT = Path(os.environ.get('AN2DL_WORKTREE', MAIN.parent/'AN2DL-Challenge-2026-dell-modern-cnn-hybrid'))
G = WT/'outputs/runs/dell/wave4/final_gate'
XS = G/'x58_native_fold4/src'
HS3 = WT/'outputs/runs/hp/received_wave3_inference_20261125/src'
HS43 = G/'hp_seed43_complete/src'
SOURCES = {}

def _sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def _tree(path):
    path = Path(path); SOURCES[str(path.relative_to(WT) if WT in path.parents else path)] = _sha(path)
    return ast.parse(path.read_text()), path.read_text()
def _function(path, name, glb):
    """Exec the first (possibly nested) `def name` found in `path` with globals `glb`."""
    t, s = _tree(path)
    node = next(n for n in ast.walk(t) if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = dict(glb); exec(compile(ast.Module([node], []), str(path), 'exec'), ns); return ns[name]
def _assign_expr(path, func, target):
    """Return the source of the RHS of `target = ...` inside function `func` of `path`."""
    t, s = _tree(path)
    f = next(n for n in ast.walk(t) if isinstance(n, ast.FunctionDef) and n.name == func)
    a = next(n for n in ast.walk(f) if isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id == target for x in n.targets))
    return ast.get_source_segment(s, a.value)
def _module(path, name):
    SOURCES[str(Path(path).relative_to(WT) if WT in Path(path).parents else path)] = _sha(path)
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def _const(path, name):
    t, s = _tree(path)
    a = next(n for n in t.body if isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id == name for x in n.targets))
    return eval(compile(ast.Expression(a.value), str(path), 'eval'), {'np': np})

# ---------------------------------------------------------------- preprocessing
def efficientnet_norm():
    import json
    c = json.loads((WT/'outputs/runs/dell/direct_weights/tf_efficientnetv2_s.in1k.config.json').read_text())['pretrained_cfg']
    return np.array(c['mean'], np.float32), np.array(c['std'], np.float32)
def preprocess_efficientnet(ids):
    """(N,3,224,224) float32: RGB, bicubic 224, /255, (x-mean)/std. Research: dell_modern_cnn_direct.arr."""
    arr = _function(WT/'src/dell_modern_cnn_direct.py', 'arr', dict(ROOT=WT, Image=Image, np=np, torch=torch))
    m, s = efficientnet_norm(); return torch.stack([arr(i, m, s) for i in ids]).numpy()
def preprocess_efficientnet_inference(ids):
    """Same pipeline through the production inference loader dell_submit_v1_native.load_image."""
    li = _function(WT/'src/dell_submit_v1_native.py', 'load_image', dict(ROOT=WT, Image=Image, np=np, torch=torch))
    m, s = efficientnet_norm(); return torch.stack([li(i, 'development', dict(mean=m.tolist(), std=s.tolist())) for i in ids]).numpy()
def preprocess_dinov2(ids):
    """(N,3,224,224): HP research loader hp_foundation.load_image with HP MEAN/STD (ImageNet)."""
    f = HS43/'hp_foundation.py'
    li = _function(f, 'load_image', dict(ROOT=WT, Image=Image, np=np, torch=torch, MEAN=_const(f, 'MEAN'), STD=_const(f, 'STD')))
    return torch.stack([li(i, 224) for i in ids]).numpy()
def preprocess_dinov2_adapter(ids):
    """Same through the native final adapter dell_gate_hp_native_v2.image."""
    f = HS43/'hp_foundation.py'
    im = _function(WT/'src/dell_gate_hp_native_v2.py', 'image', dict(ROOT=WT, Image=Image, np=np, torch=torch))
    return torch.stack([im(i, 'development', _const(f, 'MEAN'), _const(f, 'STD')) for i in ids]).numpy()
def _gf(): return _module(XS/'galaxy_features.py', 'x58_galaxy_features')
def preprocess_x58(ids):
    """(N,3,128,128): noise normalisation, asinh(x/3), 2x2 box mean. Research: x58 predict_release.preprocess."""
    pre = _function(XS/'x58/wave2/predict_release.py', 'preprocess', dict(np=np, train=types.SimpleNamespace(gf=_gf())))
    out = []
    for i in ids:
        with Image.open(WT/'data/train'/f'{i}.png') as im: out.append(pre(im))
    return np.stack(out)

# ---------------------------------------------------------------- symmetry
def d4_view(x, v):
    """Dell convention: v>=4 -> horizontal flip first, then rot90 by v%4 on (-2,-1)."""
    return _function(WT/'src/dell_wave3_rotation.py', 'view', dict(torch=torch))(x, v)
def x58_dihedral(x, k, flip):
    """X58 convention: rot90 by k on dims (2,3), then flip dim 3."""
    return _function(XS/'x58/train.py', 'dihedral', dict(torch=torch))(x, k, flip)

# ---------------------------------------------------------------- architectures
def x58_models():
    sym = _module(XS/'x58/architectures/symmetry.py', 'x58_symmetry'); mod = _module(XS/'x58/models.py', 'x58_models')
    return dict(baseline=lambda: mod.SmallCNN(), multiview=lambda: sym.SharedViewCNN(mod.SmallCNN().features, views=4), c4=lambda: sym.C4CNN())
def x58_checkpoint_predict(ids):
    """Restore the hash-pinned legacy X58-010 fold-4 epoch-80 checkpoint and predict single-view probs."""
    p = G/'x58_native_fold4/outputs/runs/x58/X58-010_shared_c4_128_seed42/last.pt'
    assert _sha(p) == '8c3db2a845dc902e821728f5bb1fbb760649bde55cd1e7f0e56e20e3384199bc'
    allowed = [np.ndarray, np.dtype, np._core.multiarray._reconstruct] + [type(np.dtype(k)) for k in ('float16', 'float32', 'float64', 'int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64', 'bool')]
    with torch.serialization.safe_globals(allowed): ck = torch.load(p, map_location='cpu', weights_only=True)
    m = x58_models()['multiview'](); m.load_state_dict(ck['model']); m.eval()
    with torch.inference_mode(): return torch.softmax(m(torch.from_numpy(preprocess_x58(ids))), 1).numpy()
def _dell():
    sys.path.insert(0, str(WT/'outputs/runs/dell/direct_deps')); sys.path.insert(0, str(WT/'src'))
    import dell_submit_v1_native as d; SOURCES['src/dell_submit_v1_native.py'] = _sha(WT/'src/dell_submit_v1_native.py'); return d
def efficientnet_decomposition(ids):
    """Frozen-prefix decomposition f = tail(prefix(x)) with pretrained weights; returns (prefix, pooled, full)."""
    d = _dell(); m, c = d.configure(); m.eval(); x = torch.from_numpy(preprocess_efficientnet(ids))
    with torch.inference_mode():
        z = d.prefix(m, x); t = d.tail(m, z); full = m(x)
    return z.numpy(), t.numpy(), full.numpy()
def dell_fold4_ensemble_predict(ids):
    """Research Dell 3-seed D4 ensemble for fold 4 (W2-003 seed42 + W3-010i seeds 43/44), CPU."""
    d = _dell(); q, each, _ = d.predict(list(ids), d.checkpoint_paths(4), 'cpu', 4, 'development'); return q, each

# ---------------------------------------------------------------- learning-rate schedules
def dell_lr_factor(ep):
    """Final Dell schedule (12 epochs), expression extracted from dell_submit_v1_native.fit."""
    e = _assign_expr(WT/'src/dell_submit_v1_native.py', 'fit', 'factor'); return eval(e, dict(math=math, min=min, ep=ep))
def dell_lr_factor_research(ep, epochs):
    e = _assign_expr(WT/'src/dell_wave2_finetune.py', 'train', 'factor'); return eval(e, dict(math=math, min=min, max=max, ep=ep, epochs=epochs))
def hp_lr_scale(step, warm, total):
    """HP step-wise warm-up + cosine (nested `scale` inside hp_wave3_train.train)."""
    return _function(HS43/'hp_wave3_train.py', 'scale', dict(math=math, warm=warm, total=total))(step)
def hp_lr_scale_adapter(step, warm, total):
    return _function(WT/'src/dell_gate_hp_native_v2.py', 'scale', dict(math=math, warm=warm, total=total))(step)
def x58_lr_at(step, total, warm):
    return _function(XS/'x58/train.py', 'lr_at', dict(math=math))(step, total, warm)
def lambdalr_sequence(scale, base_lr, steps):
    """LR seen by optimizer.step() k=0..steps-1 under torch LambdaLR (scheduler.step() after each step)."""
    p = torch.nn.Parameter(torch.zeros(1)); o = torch.optim.SGD([p], lr=base_lr); s = torch.optim.lr_scheduler.LambdaLR(o, scale); out = []
    for _ in range(steps): out.append(o.param_groups[0]['lr']); o.step(); s.step()
    return np.array(out)

# ---------------------------------------------------------------- metrics and statistics
def score(y, p):
    sys.path.insert(0, str(WT/'src')); import dell_wave3_ensemble as e; SOURCES['src/dell_wave3_ensemble.py'] = _sha(WT/'src/dell_wave3_ensemble.py')
    return e.score(np.asarray(y), np.asarray(p))
def macro_f1_final_inference(y, pred):
    """final_inference.py computes macro F1 WITHOUT labels=arange(10) (differs when a class is absent)."""
    s = (WT/'src/final_inference.py').read_text(); assert "f1_score(y,pred,average='macro')" in s
    from sklearn.metrics import f1_score; return f1_score(y, pred, average='macro')
def group_bootstrap(out_dir, d, probs, arms, nboot, pairs):
    sys.path.insert(0, str(WT/'src')); import dell_wave3_ensemble as e
    Path(out_dir).mkdir(parents=True, exist_ok=True); e.evaluate(Path(out_dir), d, probs, arms, nboot, pairs)
    return pd.read_csv(Path(out_dir)/'bootstrap.csv')
def calibration_metrics(d, p):
    """dell_wave4_integrate.metrics (weighted/macro F1, accuracy, NLL, Brier, ECE-15, mean confidence)."""
    from sklearn.metrics import log_loss
    sys.path.insert(0, str(WT/'src')); import dell_wave3_ensemble as e
    f = _function(WT/'src/dell_wave4_integrate.py', 'metrics', dict(np=np, log_loss=log_loss, score=e.score))
    return f(d, p)

# ---------------------------------------------------------------- aggregation and submission
def hp_aggregate(logits, mode):
    f = HS3/'hp_wave3.py'; sm = _function(f, 'softmax', dict(np=np))
    return _function(f, 'aggregate', dict(np=np, softmax=sm))(logits, mode)
def weighted_fusion(members, weights):
    """final_inference.py: sum_i w_i * P_i (expression checked in source)."""
    assert 'probs.append(w[n]*q)' in (WT/'src/final_inference.py').read_text() and 'q=np.sum(probs,axis=0)' in (WT/'src/final_inference.py').read_text()
    return np.sum([w * p for p, w in zip(members, weights)], axis=0)
def write_submission(ids, q, path):
    """final_inference.py submission writer: DataFrame(id, label=argmax).to_csv(index=False)."""
    assert "sub=pd.DataFrame(dict(id=d.id,label=q.argmax(1)));sub.to_csv(out/'submission.csv',index=False)" in (WT/'src/final_inference.py').read_text()
    pd.DataFrame(dict(id=pd.Series(ids), label=q.argmax(1))).to_csv(path, index=False)
def contract():
    sys.path.insert(0, str(WT/'src')); import dell_wave4_contract as c, submission_validation as v
    SOURCES['src/dell_wave4_contract.py'] = _sha(WT/'src/dell_wave4_contract.py'); SOURCES['src/submission_validation.py'] = _sha(WT/'src/submission_validation.py')
    return c, v
