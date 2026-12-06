"""Stage D — matched training experiments with training-only photometric augmentation.

Architecture/recipe identical to DELL-W7-003-control (EfficientNetV2-S ImageNet, final stage +
conv_head + bn2 affine + MLP head trainable, frozen BN/eval mode, AdamW head 1e-3 / backbone 3e-5,
wd .01, 12 epochs, batch 16, 2-epoch warm-up then cosine to 0.1, clip 5, BF16 train, FP32 D4 eval,
random D4 view per exposure). Train: clean folds 1-3 (1,779). Evaluate: clean fold 4 (603).
The ONLY difference between arms is the per-exposure photometric transform applied to the
256-px uint8 image before the usual resize/normalisation. Every arm has exactly the same number
of optimizer updates and image exposures (augmentation replaces, never adds, exposures).
Augmentation ranges are fixed a priori (not fitted to test statistics); see POLICIES.
Fold 0 and test images are never read.
"""
import sys, json, math, time, hashlib, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent))
import ps_models as M, ps_transforms as T
from ps_stageB import fold4, conditions, transform as bench_transform

ROOT = M.ROOT; O = ROOT / 'outputs/runs/dell/photometric_shift'; RUNS = O / 'runs'; DEV = M.DEV
PERMS5 = ['RBG', 'GRB', 'GBR', 'BRG', 'BGR']

def _lu(r, lo, hi): return float(np.exp(r.uniform(np.log(lo), np.log(hi))))
def pol_none(r): return []
def pol_perm(r): return [('permute', PERMS5[r.integers(5)])] if r.random() < 0.5 else []
def pol_blur(r): return [('blur', float(r.uniform(0.5, 1.5)))] if r.random() < 0.3 else []
def pol_tone(r):
    s = []
    if r.random() < 0.5: s.append(('gamma', _lu(r, 0.5, 2.0)))
    if r.random() < 0.3: s.append(('saturation', _lu(r, 0.5, 2.0)))
    return s
def pol_gray(r): return [('saturation', 0.0)] if r.random() < 0.5 else []
def pol_full(r): return pol_tone(r) + pol_blur(r) + pol_perm(r)
def pol_physical(r):
    # 'physically plausible' subset only: tone curve (display stretch), seeing (blur), mild
    # colour balance (per-channel gain 0.8-1.25) -- no channel permutations.
    s = pol_tone(r) + pol_blur(r)
    if r.random() < 0.3: s.append(('gain', [_lu(r, 0.8, 1.25) for _ in range(3)]))
    return s
def pol_permblur(r): return pol_blur(r) + pol_perm(r)
POLICIES = dict(none=pol_none, perm=pol_perm, blur=pol_blur, tone=pol_tone, gray=pol_gray, full=pol_full, physical=pol_physical, permblur=pol_permblur)

class DS(torch.utils.data.Dataset):
    def __init__(self, ids, labels, policy, seed, epoch, views, mean, std):
        self.ids, self.labels, self.policy, self.seed, self.epoch, self.views = ids, labels, policy, seed, epoch, views
        self.mean, self.std = mean, std
        self.X = None
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        if self.X is None:
            self.X = np.load(ROOT / 'outputs/cache/train_u8.npy', mmap_mode='r')
            self.ix = {k: j for j, k in enumerate(pd.read_csv(ROOT / 'data/train.csv').id)}
        id_ = self.ids[i]
        img = np.asarray(self.X[self.ix[id_]])
        r = np.random.default_rng(int.from_bytes(hashlib.sha256(f'psD|{self.policy}|{self.seed}|{self.epoch}|{id_}'.encode()).digest()[:8], 'little'))
        spec = POLICIES[self.policy](r)
        if spec: img = T.apply(img, spec)
        x = M.resize224(img, self.mean, self.std)
        v = int(self.views[i]); x = torch.rot90(x, v % 4, (1, 2))
        if v >= 4: x = torch.flip(x, (2,))
        return x, int(self.labels[i])

def build_trainable(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = M.Dell.__new__(M.Dell); torch.nn.Module.__init__(net)
    import timm
    from safetensors.torch import load_file
    W = ROOT / 'outputs/runs/dell/direct_weights'
    cfg = json.loads((W / 'tf_efficientnetv2_s.in1k.config.json').read_text())['pretrained_cfg']
    net.mean = np.array(cfg['mean'], np.float32); net.std = np.array(cfg['std'], np.float32)
    m = timm.create_model('tf_efficientnetv2_s.in1k', pretrained=False)
    m.load_state_dict(load_file(W / 'tf_efficientnetv2_s.in1k.safetensors'), strict=True); m.reset_classifier(0)
    net.m = m.eval(); net.h = torch.nn.Sequential(torch.nn.Linear(1280, 128), torch.nn.GELU(), torch.nn.Dropout(.3), torch.nn.Linear(128, 10))
    m.requires_grad_(False)
    for mod in (m.blocks[-1], m.conv_head, m.bn2): mod.requires_grad_(True)
    return net.to(DEV)

def run(policy, seed=42, fold=4, epochs=12, batch=16, workers=6, tag=None):
    name = tag or f'PSD-{policy}_fold{fold}_seed{seed}'
    dest = RUNS / name
    if (dest / 'final.pt').exists(): print('exists', name); return dest
    dest.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(ROOT / 'outputs/manifests/data_manifest_v1.csv')
    d = man[(~man.grey) & (~man.blank) & (man.overlay_decision == 'clean') & (man.fold != 0)].sort_values('id').reset_index(drop=True)
    tr = d[d.fold != fold].reset_index(drop=True); va = d[d.fold == fold].reset_index(drop=True)
    assert set(tr.group).isdisjoint(va.group) and len(tr) + len(va) == 2382
    net = build_trainable(seed); m, h = net.m, net.h
    opt = torch.optim.AdamW([{'params': h.parameters(), 'lr': .001}, {'params': [p for p in m.parameters() if p.requires_grad], 'lr': 3e-5}], weight_decay=.01)
    gen = torch.Generator().manual_seed(seed); vrng = np.random.default_rng(seed + 700)
    cfg = dict(name=name, policy=policy, seed=seed, fold=fold, epochs=epochs, batch=batch, train_n=len(tr), eval_n=len(va),
               recipe='DELL-W7-003-control matched (see module docstring)', policy_source=POLICIES[policy].__name__,
               augmentation_applied='per exposure, 256px uint8, before resize; replaces exposure (no extra samples)')
    (dest / 'config.json').write_text(json.dumps(cfg, indent=1))
    tr[['id', 'label', 'group', 'fold']].to_csv(dest / 'train_ids.csv', index=False)
    hist = []; t0 = time.perf_counter(); updates = 0
    for ep in range(1, epochs + 1):
        e0 = time.perf_counter(); m.eval(); h.train()
        factor = min(1., ep / 2) * (.1 + .9 * (1 + math.cos(math.pi * (ep - 1) / (epochs - 1))) / 2)
        for pg, lr in zip(opt.param_groups, [.001, 3e-5]): pg['lr'] = lr * factor
        order = torch.randperm(len(tr), generator=gen).numpy(); views = vrng.integers(0, 8, len(order))
        ds = DS(tr.id.to_numpy()[order], tr.label.to_numpy()[order], policy, seed, ep, views, net.mean, net.std)
        dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers, persistent_workers=False)
        tot = n = 0
        for x, y in dl:
            x, y = x.to(DEV), y.to(DEV); opt.zero_grad(set_to_none=True)
            with torch.autocast(DEV, dtype=torch.bfloat16):
                loss = F.cross_entropy(net(x), y)
            assert torch.isfinite(loss).item(); loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 5, error_if_nonfinite=True); opt.step()
            tot += loss.item() * len(y); n += len(y); updates += 1
        hist.append(dict(epoch=ep, loss=tot / n, exposure=n, updates=updates, lr_factor=factor, seconds=time.perf_counter() - e0))
        print(name, hist[-1], flush=True); pd.DataFrame(hist).to_csv(dest / 'history.csv', index=False)
    train_s = time.perf_counter() - t0
    torch.save(dict(state={k: v.detach().cpu() for k, v in m.named_parameters() if v.requires_grad}, head=h.state_dict(), config=cfg), dest / 'final.pt')
    evaluate(net, va, dest)
    meta = json.loads((dest / 'config.json').read_text()); meta.update(training_seconds=train_s, updates=updates, exposures=int(sum(x['exposure'] for x in hist)))
    (dest / 'config.json').write_text(json.dumps(meta, indent=1))
    return dest

def evaluate(net, va, dest, bench=('identity', 'perm_RBG', 'perm_GRB', 'perm_GBR', 'perm_BRG', 'perm_BGR', 'grayscale', 'sat_2.0', 'gamma_0.5', 'gamma_2.0', 'blur_1.0', 'blur_1.5', 'mixture_A')):
    net.eval(); net.views = 'c4'
    X = np.load(ROOT / 'outputs/cache/train_u8.npy', mmap_mode='r'); ix = {k: j for j, k in enumerate(pd.read_csv(ROOT / 'data/train.csv').id)}
    base = [np.asarray(X[ix[i]]) for i in va.id]
    C = conditions(); out = {}
    p = M.predict(net, base, views='d4'); np.save(dest / 'eval_clean_d4.npy', p.astype(np.float32))
    for c in bench:
        q = M.predict(net, [bench_transform(im, i, C[c]) for im, i in zip(base, va.id)], views='c4')
        np.save(dest / f'eval_{c}_c4.npy', q.astype(np.float32))
    va[['id', 'label', 'group', 'fold']].to_csv(dest / 'eval_ids.csv', index=False)

if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('policies', nargs='+'); a.add_argument('--seeds', default='42'); a.add_argument('--fold', type=int, default=4); a.add_argument('--epochs', type=int, default=12)
    a = a.parse_args()
    for s in map(int, a.seeds.split(',')):
        for p in a.policies:
            run(p, seed=s, fold=a.fold, epochs=a.epochs)
