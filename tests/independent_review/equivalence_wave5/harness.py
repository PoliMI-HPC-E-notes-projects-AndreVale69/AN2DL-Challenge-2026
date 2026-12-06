"""CPU harness that runs the REAL Wave 5 code (dell_wave5_train) with tiny stand-ins.

Only the expensive or device-bound parts are replaced:
  * backbone tail  -> a trainable Linear(1280,1280) on cached 1280-d stand-in features
  * prefix caches  -> deterministic random features indexed by row (clean/grey/aug views)
  * XPU calls      -> no-ops; DEV='cpu' (BF16 autocast still active on CPU)
  * evaluate()     -> uniform probabilities (evaluation is not under test here)
The pair selection, partition guards, normalisation, lambda weighting, auxiliary objectives,
history logging, frozen/BN checks and checkpointing execute unmodified from the real source.
`load(mutations)` returns a fresh module built from the real source with optional textual
mutations (for mutation testing). Nothing is written outside a temporary directory.
"""
import os, sys, types, tempfile, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
WT = Path(os.environ.get('AN2DL_WORKTREE', Path(__file__).resolve().parents[4]/'AN2DL-Challenge-2026-dell-modern-cnn-hybrid'))
sys.path.insert(0, str(WT/'outputs/runs/dell/direct_deps')); sys.path.insert(0, str(WT/'src'))
SRC = WT/'src/dell_wave5_train.py'
CALLS = []

def load(mutations=()):
    text = SRC.read_text()
    for a, b in mutations:
        assert a in text, f'mutation anchor not found: {a[:60]}'
        text = text.replace(a, b)
    mod = types.ModuleType('w5_under_test'); mod.__file__ = str(SRC)
    exec(compile(text, str(SRC), 'exec'), mod.__dict__)
    return mod

class Tiny(nn.Module):
    """Stand-in backbone: frozen 'prefix' params + BN buffer, trainable tail Linear."""
    def __init__(self):
        super().__init__(); self.frozen = nn.Linear(4, 4); self.frozen.requires_grad_(False)
        self.bn = nn.BatchNorm1d(4); self.bn.requires_grad_(False); self.lin = nn.Linear(1280, 1280)
        with torch.no_grad(): self.lin.weight.copy_(torch.eye(1280) + .01 * torch.randn(1280, 1280)); self.lin.bias.zero_()

_BASE = {}
def feats(kind, idx, view):
    key = (kind, view)
    if key not in _BASE:
        g = torch.Generator().manual_seed(1000 * ('clean', 'grey', 'synthetic').index(kind) + view); _BASE[key] = torch.randn(2500, 1280, generator=g)
    return _BASE[key][torch.as_tensor(np.asarray(idx), dtype=torch.long)]

def patch(mod, workdir):
    d, p = mod.data()
    report = dict(prefix_state_sha256='stub')
    def tensors(x, ii, v=0):
        CALLS.append((x, np.asarray(ii).copy(), v)); return feats(x, ii, v)
    def model(seed):
        torch.manual_seed(seed); np.random.seed(seed)
        m = Tiny(); h = mod.head(False)
        return m, h, torch.optim.AdamW([{'params': h.parameters(), 'lr': .001}, {'params': [q for q in m.parameters() if q.requires_grad], 'lr': 3e-5}], weight_decay=.01)
    def evaluate(m, h, x, ix, emb=False):
        q = np.full((len(ix), 10), .1); z = np.ones((len(ix), 1280)) / np.sqrt(1280); return q, (z if emb else None)
    mod.DEV = 'cpu'; mod.tensors = tensors; mod.model = model; mod.tail = lambda m, x: m.lin(x)
    mod.prefix_hash = lambda m: 'stub'; mod.sync = lambda: None; mod.evaluate = evaluate; mod.O = Path(workdir)
    import shutil; real = WT/'outputs/runs/dell/wave5'; shutil.copy(real/'pairs_v1.csv', Path(workdir)/'pairs_v1.csv'); (Path(workdir)/'cache_report.json').write_text('{}')
    torch.xpu.reset_peak_memory_stats = lambda *a, **k: None; torch.xpu.max_memory_allocated = lambda *a, **k: 0
    return (d, p, 'clean', 'grey', 'synthetic', report)

def run(mod, kind, lam, fold=4, fraction=.25, budget='epochs', seed=42):
    """Execute the real train() and return (history, used clean ids per update, used pair rows, config)."""
    CALLS.clear(); work = tempfile.mkdtemp(prefix='w5h_', dir=Path(__file__).parent)
    A = patch(mod, work)
    mod.train(A, f'H_{kind}', kind, lam, fold, seed, fraction, budget)
    dest = Path(work)/'runs'/f'H_{kind}_fold{fold}_seed{seed}'
    hist = pd.read_csv(dest/'history.csv'); cfg = json.loads((dest/'config.json').read_text())
    clean = [c[1] for c in CALLS if c[0] == 'clean' and c[2] == 0]
    grey = [c[1] for c in CALLS if c[0] == 'grey']
    aug = [c[1] for c in CALLS if c[0] == 'clean' and c[2] == 1]
    import shutil; shutil.rmtree(work)
    return dict(hist=hist, clean=clean, grey=grey, aug=aug, cfg=cfg, d=A[0], p=A[1])
