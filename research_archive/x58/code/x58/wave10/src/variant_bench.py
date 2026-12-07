"""Fixed benchmark for Wave 8 runs and archived Wave4 Shared C4 N0 checkpoints (inference only, held-out fold only).
Usage:
  bench.py run <arch> <norm> <fold> [infer_norm]   full BENCH at epoch 80 (+ SNAP_BENCH at 20/40/60/80 if infer_norm == norm)
  bench.py w4 <fold> <infer_norm> [conds...]       archived wave4 baseline_seed43_fold<f> (N0-trained), inference-only screen
  bench.py render <norm> <folds> [conds...]        pre-render inputs on CPU
infer_norm != training norm is labelled INFERENCE-ONLY (not a matched retrain)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from w8_common import *  # noqa
import importlib.util
_spec = importlib.util.spec_from_file_location('w8fit', Path(__file__).with_name('variant_fit.py')); fit = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fit)  # avoid older 'fit' modules on sys.path
DEV = torch.device(os.environ.get('W8_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu'))


def net_from(arch, state):
    m = fit.build(arch); m.load_state_dict(state); return m.to(DEV).eval()


def save_pred(out, name, va, p, extra):
    q = va[C].copy(); q[PC] = p; tmp = out / f'{name}.tmp.csv'; q.to_csv(tmp, index=False); tmp.rename(out / f'{name}.csv')
    v = extra_metrics(va.label.to_numpy(), p); v.update(extra, probabilities_sha256=sha(out / f'{name}.csv')); dump(out / f'{name}.json', v); return v


def bench(arch, run_dir, ckpt_sha, fold, infer_norm, out, conds, snapshots=None, ordinary=None):
    out.mkdir(parents=True, exist_ok=True); _, va = members(fold); res = {}
    ck = torch.load(run_dir / 'last.pt', map_location='cpu', weights_only=False); assert ck['epoch'] == 80; m = net_from(arch, ck['model']); del ck
    for cond in conds:
        if (out / f'{cond}.json').exists():
            res[cond] = j(out / f'{cond}.json'); continue
        x = rendered(infer_norm, fold, cond); p, t = train.predict(m, x, DEV, 16, False); extra = dict(condition=cond, infer_norm=infer_norm, checkpoint_sha256=ckpt_sha, inference_s=t, bench_source_sha256=sha(Path(__file__)))
        if cond in ('identity', 'rotation90', 'rotation180', 'rotation270') and ordinary is not None:
            extra['max_abs_vs_ordinary'] = float(np.abs(p - ordinary).max())
            if cond == 'identity' or arch not in ('resgc8','resgd8','resgc16','resgd16'): assert extra['max_abs_vs_ordinary'] < 1e-4, (cond, extra)
        res[cond] = save_pred(out, cond, va, p, extra); print('BENCH', out.name, cond, round(res[cond]['weighted_f1'], 5), flush=True)
    if snapshots:
        for ep in (20, 40, 60, 80):
            ck = torch.load(run_dir / f'epoch{ep}.pt', map_location='cpu', weights_only=False); assert ck['epoch'] == ep; sm = net_from(arch, ck['model'])
            for cond in snapshots:
                nm = f'snap{ep}_{cond}'
                if (out / f'{nm}.json').exists():
                    continue
                p, _ = train.predict(sm, rendered(infer_norm, fold, cond), DEV, 16, False); save_pred(out, nm, va, p, dict(condition=cond, epoch=ep, snapshot_sha256=sha(run_dir / f'epoch{ep}.pt')))
            print('SNAP', out.name, ep, flush=True)
    dump(out / 'benchmark.json', dict(arch=arch, run=str(run_dir.relative_to(X)), fold=fold, infer_norm=infer_norm, checkpoint_sha256=ckpt_sha,
                                      conditions={c: dict(weighted_f1=v['weighted_f1'], sha256=v['probabilities_sha256']) for c, v in res.items()}, utc=now()))


def ordinary_of(d, va):
    return wc.check_probs(pd.read_csv(d / 'ordinary.csv'), va)


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'render':
        norm = sys.argv[2]; conds = sys.argv[4:] or BENCH
        for f in map(int, sys.argv[3].split(',')):
            for c in conds:
                t = time.time(); rendered(norm, f, c); print('RENDER', norm, f, c, round(time.time() - t, 1), flush=True)
    elif a == 'run':
        arch, norm, fold = sys.argv[2], sys.argv[3], int(sys.argv[4]); inorm = sys.argv[5] if len(sys.argv) > 5 else norm
        d = O / 'runs' / f'{arch}_{norm}_seed43_fold{fold}'; md = j(d / 'metadata.json'); assert sha(d / 'last.pt') == md['checkpoint_sha256']
        _, va = members(fold); same = inorm == norm
        out = O / 'metrics' / (d.name if same else f'{d.name}__INFERENCE_ONLY_{inorm}')
        bench(arch, d, md['checkpoint_sha256'], fold, inorm, out, BENCH if same else ['identity', 'blur_0.7', 'blur_1.0', 'skyblur_0.7', 'mixture_A', 'noise_8'],
              snapshots=SNAP_BENCH if same else None, ordinary=ordinary_of(d, va) if same else None)
    elif a == 'w4':
        fold, inorm = int(sys.argv[2]), sys.argv[3]; conds = sys.argv[4:] or BENCH
        d, md = wc.verify_baseline(fold); _, va = members(fold)
        out = O / 'metrics' / (f'w4A_N0_fold{fold}' if inorm == 'N0' else f'w4A_N0_fold{fold}__INFERENCE_ONLY_{inorm}')
        bench('shared_c4', d, md['checkpoint_sha256'], fold, inorm, out, conds, ordinary=ordinary_of(d, va) if inorm == 'N0' else None)
