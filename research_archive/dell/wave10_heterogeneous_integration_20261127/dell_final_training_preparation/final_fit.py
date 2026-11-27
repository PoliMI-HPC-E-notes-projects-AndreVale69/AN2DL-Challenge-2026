"""Dell final permutation-trained EfficientNetV2-S fitting (Wave 10 preparation). NOT YET AUTHORIZED TO FIT.

Recipe = Dell Wave 9 'perm' arm, unchanged (imported from the Wave 9 engine): frozen eval-mode prefix, last stage +
conv_head + bn2 affine + head trainable, identity training geometry, p=0.5 uniform non-identity RGB permutation per
(seed, epoch, id), 12 epochs, batch 16, AdamW head 1e-3 / backbone 3e-5, wd 0.01, warmup2 + cosine floor 0.1, bf16, clip 5.
Population = HP6 authorized final population (2,979 approved clean rows; 6 rows of 3 discordant families excluded).
Inference (separately authorized) = clean D4 8-view probability mean per seed; equal 3-seed mean.

Actions:
  qualify            no authorization needed; no fold-0 or test pixels; verifies contract + one optimizer step on strict-dev rows
  cache              requires authorization_final_fit.json   (prefix banks for 2,979 rows: identity + 5 permutations, view 0)
  train --seed S     requires authorization_final_fit.json   (S in 42,43,44)
  infer              requires authorization_test_inference.json (14,736 test ids, D4, 3 seeds, validated CSVs)
Run from the Dell experimental worktree root (AN2DL-Challenge-2026-dell-modern-cnn-hybrid) — see README.md.
"""
import os, sys, json, math, time, hashlib, argparse, shutil, resource
from pathlib import Path
HERE = Path(__file__).resolve().parent
WAVE9 = HERE.parents[1] / 'wave9_overnight_robustness_20261126'
os.environ.setdefault('WAVE9_OUT', str(WAVE9))
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
sys.path.insert(0, str(Path.cwd() / 'src' / 'wave9'))
import engine as E  # unchanged Wave 9 engine (sha verified below)

ENGINE_SHA = None  # filled by qualify into contract.json
MANIFEST = HERE / 'final_training_manifest.csv'; MANIFEST_SHA = 'dbf6b01957d4bac1b980cd27189fbbc1058307ed554e6b16a5f598703bc03db1'
EXCLUDED = ['train_00284', 'train_00713', 'train_00854', 'train_00944', 'train_01821', 'train_02152']
SEEDS = [42, 43, 44]
OUT = HERE / 'final_runs'


def sha(p): return E.sha(p)
def atomic(p, x): E.atomic(p, x)


def contract():
    d = pd.read_csv(MANIFEST)
    E.require(sha(MANIFEST) == MANIFEST_SHA, 'final manifest digest')
    E.require(len(d) == 2979 and d.id.is_unique and set(EXCLUDED).isdisjoint(d.id), 'final population / exclusions')
    E.require(d.label.between(0, 9).all() and sorted(d.label.unique()) == list(range(10)), 'labels')
    tr = pd.read_csv(E.ROOT / 'data/train.csv').set_index('id')
    E.require((tr.loc[d.id].label.to_numpy() == d.label.to_numpy()).all(), 'labels equal official train.csv')
    strict = pd.read_csv(WAVE9 / 'manifests/strict_development.csv')
    return d.sort_values('id').reset_index(drop=True), strict


def resources(min_disk=10, min_ram=3):
    E.require(shutil.disk_usage(HERE).free / 2**30 >= min_disk, 'disk reserve')
    ram = int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))) / 2**20
    E.require(ram >= min_ram, 'RAM reserve'); E.require(torch.xpu.is_available(), 'XPU unavailable')


def authorized(name, scope):
    p = HERE / name
    E.require(p.exists(), f'{name} missing: final fitting/inference has NOT been authorized')
    a = json.loads(p.read_text()); E.require(a.get('status') == 'TEAM_APPROVED' and scope in a.get('scopes', []), f'{name} does not approve {scope}')
    return a


def sources():
    return {'final_fit.py': sha(Path(__file__)), 'engine.py': sha(Path(E.__file__)), 'protocol.json': sha(E.PROTO), 'ps_transforms.py': sha(WAVE9 / 'src/ps_transforms.py'),
            'final_training_manifest.csv': MANIFEST_SHA}


def qualify():
    t0 = time.perf_counter(); d, strict = contract(); resources()
    E.require(sha(Path(E.__file__)) == sha(WAVE9 / 'src/engine.py'), 'engine differs from Wave 9 delivered engine')
    E.require(E.C['epochs'] == 12 and E.C['batch'] == 16 and E.C['permutation_probability'] == .5, 'Wave 9 protocol values')
    fold0 = int((d.fold == 0).sum()); in_strict = int(d.id.isin(strict.id).sum())
    m, c = E.init(); m = m.to(E.DEVICE).eval()
    ids = strict.id.iloc[:4].tolist()  # strict-dev rows only: no fold-0 or test pixels touched during qualification
    with torch.inference_mode():
        zi = E.prefix(m, torch.stack([E.transform(i, 'identity', c) for i in ids]).to(E.DEVICE))
        zp = E.prefix(m, torch.stack([E.transform(i, 'perm_BGR', c) for i in ids]).to(E.DEVICE))
    del m
    m, h, opt = E.model(42); fr, bn = E.frozen_hash(m), E.bn_hash(m); h.train()
    yy = torch.tensor(strict.label.iloc[:4].to_numpy()).to(E.DEVICE)
    with torch.autocast(E.DEVICE, dtype=torch.bfloat16):
        loss = F.cross_entropy(E.logits(h, E.tail(m, torch.cat([zi[:2], zp[2:]]).clone())).float(), yy)
    loss.backward(); torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], E.C['gradient_clip'], error_if_nonfinite=True); opt.step()
    E.require(fr == E.frozen_hash(m) and bn == E.bn_hash(m) and torch.isfinite(loss).item(), 'frozen state / finite loss')
    steps = math.ceil(len(d) / E.C['batch'])
    rep = dict(status='qualified', final_rows=len(d), families=int(d.acquisition_family.nunique()), safety_guards=int(d.safety_guard.nunique()),
               class_counts=d.label.value_counts().sort_index().to_dict(), fold0_training_only_rows=fold0, rows_in_strict_dev=in_strict,
               excluded_conflicting=EXCLUDED, updates_per_seed=steps * 12, exposures_per_seed=len(d) * 12, qualification_loss=float(loss.item()),
               prefix_sha256=E.prefix_hash(m), sources=sources(), device='xpu', seconds=time.perf_counter() - t0,
               estimates=dict(cache_images=len(d) * 6, cache_disk_gib=round(len(d) * 6 * 160 * 14 * 14 * 4 / 2**30, 2), train_minutes_per_seed='~6 (Wave 9: ~3 min per 1,589-row fold on this XPU; scales with rows)',
                              test_inference_forward_passes=14736 * 8, test_inference_minutes='~25-40 (prefix once per view, 3 seed tails)'),
               no_fold0_or_test_pixels_read=True, uploaded=False)
    atomic(HERE / 'qualification.json', rep); print(json.dumps(rep, indent=1))


def cache():
    authorized('authorization_final_fit.json', 'final_fit'); d, _ = contract(); resources(min_disk=15)
    m, c = E.init(); m = m.to(E.DEVICE).eval(); ph = E.prefix_hash(m); (OUT / 'cache').mkdir(parents=True, exist_ok=True)
    d[['id', 'label']].to_csv(OUT / 'cache/ids.csv', index=False)
    for cond in ['identity'] + [f'perm_{p}' for p in E.PERMS]:
        f = OUT / 'cache' / f'{cond}.npy'
        if f.exists() and (OUT / 'cache' / f'{cond}.json').exists(): continue
        a = np.lib.format.open_memmap(OUT / 'cache' / f'{cond}.tmp.npy', mode='w+', dtype=np.float32, shape=(len(d), 160, 14, 14)); t = time.perf_counter()
        with torch.inference_mode():
            for j in range(0, len(d), 16):
                a[j:j + 16] = E.prefix(m, torch.stack([E.transform(i, cond, c) for i in d.id.iloc[j:j + 16]]).to(E.DEVICE)).cpu().numpy()
        a.flush(); del a; (OUT / 'cache' / f'{cond}.tmp.npy').replace(f)
        atomic(OUT / 'cache' / f'{cond}.json', dict(cond=cond, sha256=sha(f), prefix_sha256=ph, ids_sha256=sha(OUT / 'cache/ids.csv'), seconds=time.perf_counter() - t, sources=sources()))
        print('CACHE', cond, flush=True)


def train(seed):
    authorized('authorization_final_fit.json', 'final_fit'); E.require(seed in SEEDS, 'seed'); d, _ = contract(); resources()
    z = {k: np.load(OUT / 'cache' / f'{k}.npy', mmap_mode='r') for k in ['identity'] + [f'perm_{p}' for p in E.PERMS]}
    for k in z: E.require(json.loads((OUT / 'cache' / f'{k}.json').read_text())['sha256'] == sha(OUT / 'cache' / f'{k}.npy'), 'cache digest')
    dest = OUT / f'perm_final_seed{seed}'; dest.mkdir(parents=True, exist_ok=True)
    cfg = dict(arm='perm', seed=seed, population='HP6 authorized final population', rows=len(d), manifest_sha256=MANIFEST_SHA, epochs=E.C['epochs'], batch=E.C['batch'],
               head_lr=E.C['head_lr'], backbone_lr=E.C['backbone_lr'], weight_decay=E.C['weight_decay'], gradient_clip=E.C['gradient_clip'], permutation_probability=.5,
               schedule='epoch warmup2 cosine floor .1', model='tf_efficientnetv2_s.in1k', precision='bf16 train / fp32 eval', sources=sources(), evaluation='none (final fit)')
    if (dest / 'config.json').exists(): E.require(json.loads((dest / 'config.json').read_text()) == cfg, 'resume config mismatch')
    else: atomic(dest / 'config.json', cfg)
    m, h, opt = E.model(seed); fr, bn = E.frozen_hash(m), E.bn_hash(m)
    y = torch.tensor(d.label.to_numpy()); hist = []; start = 1; updates = 0
    if (dest / 'last.pt').exists():
        s = torch.load(dest / 'last.pt', map_location='cpu', weights_only=True); E.require(s['config'] == cfg, 'checkpoint config')
        with torch.no_grad():
            for k, v in m.named_parameters():
                if v.requires_grad: v.copy_(s['state'][k])
        h.load_state_dict(s['head']); opt.load_state_dict(s['optimizer']); hist = s['history']; start = s['epoch'] + 1; updates = s['updates']
        torch.set_rng_state(s['cpu_rng']); torch.xpu.set_rng_state(s['xpu_rng'])
    def choice(ep, i):  # identical stream definition to Wave 9 engine.train
        r = E.rng_for('wave9-perm', seed, ep, d.id.iloc[i]); return int(r.integers(1, 6)) if r.random() < .5 else 0
    for ep in range(start, E.C['epochs'] + 1):
        resources(); t = time.perf_counter(); m.eval(); h.train()
        factor = min(1., ep / 2) * (.1 + .9 * (1 + math.cos(math.pi * (ep - 1) / 11)) / 2)
        for pg, lr in zip(opt.param_groups, [E.C['head_lr'], E.C['backbone_lr']]): pg['lr'] = lr * factor
        order = torch.randperm(len(d), generator=torch.Generator().manual_seed(seed * 1000 + ep)).numpy(); tot = 0.; n = 0; trans = 0
        for ii in np.array_split(order, np.arange(E.C['batch'], len(order), E.C['batch'])):
            ch = np.array([choice(ep, i) for i in ii])
            x = torch.from_numpy(np.stack([z['identity'][i] if c_ == 0 else z['perm_' + E.PERMS[c_ - 1]][i] for i, c_ in zip(ii, ch)])).to(E.DEVICE)
            yy = y[ii].to(E.DEVICE); opt.zero_grad(set_to_none=True)
            with torch.autocast(E.DEVICE, dtype=torch.bfloat16): loss = F.cross_entropy(E.logits(h, E.tail(m, x)).float(), yy)
            E.require(torch.isfinite(loss).item(), 'nonfinite loss'); loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], E.C['gradient_clip'], error_if_nonfinite=True); opt.step()
            tot += loss.item() * len(ii); n += len(ii); trans += int((ch != 0).sum()); updates += 1
        E.sync(); hist.append(dict(epoch=ep, loss=tot / n, transformed=trans, updates=updates, seconds=time.perf_counter() - t))
        torch.save(dict(epoch=ep, state={k: v.detach().cpu() for k, v in m.named_parameters() if v.requires_grad}, head=h.state_dict(), optimizer=opt.state_dict(),
                        history=hist, config=cfg, updates=updates, cpu_rng=torch.get_rng_state(), xpu_rng=torch.xpu.get_rng_state()), dest / 'last.tmp')
        (dest / 'last.tmp').replace(dest / 'last.pt'); print(seed, hist[-1], flush=True)
    E.require(updates == math.ceil(len(d) / E.C['batch']) * 12 and E.frozen_hash(m) == fr and E.bn_hash(m) == bn, 'exposure / frozen state')
    torch.save(dict(epoch=12, state={k: v.detach().cpu() for k, v in m.named_parameters() if v.requires_grad}, head=h.state_dict(), config=cfg), dest / 'final.pt')
    atomic(dest / 'completion.json', dict(status='complete', final_sha256=sha(dest / 'final.pt'), updates=updates, history=hist))


def infer():
    a = authorized('authorization_test_inference.json', 'test_inference')
    raise SystemExit('Test inference is implemented only after explicit authorization is recorded; extend here using engine.transform("identity") + '
                     'engine.view(x, v) for v in 0..7, softmax mean per seed, equal 3-seed mean, then the Stage E validator. Not executed in Wave 10.')


if __name__ == '__main__':
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser(); ap.add_argument('action', choices=['qualify', 'cache', 'train', 'infer']); ap.add_argument('--seed', type=int, default=42)
    x = ap.parse_args()
    {'qualify': qualify, 'cache': cache, 'infer': infer}.get(x.action, lambda: train(x.seed))()
