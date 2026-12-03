"""Wave 8 matched strict training. Replicates the Wave4 train_strict.run loop exactly (seed 43, AdamW 2e-3/1e-4,
3-epoch warm-up + cosine, 80 epochs, effective batch 64 / micro 16, label smoothing 0.1, dihedral+roll(8) geometry,
FP32, fixed epoch-80 checkpoint, no validation-based selection). Only the architecture and the input normaliser vary.
Adds: epoch-20/40/60/80 snapshots, per-epoch class-0/7 trajectory, atomic resume, thermal pause, deadline stop.
Usage: fit.py <arch: shared_c4|resgc4|resgc4_max> <norm: N0|N1|N2> <fold>"""
import sys, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from w8_common import *  # noqa
import gcnn
import w10_models
from torch.nn import functional as F
from sklearn.metrics import f1_score, roc_auc_score
sys.path.insert(0, str(W4.parents[2] / 'src/x58/wave4'))
from train_strict import model as w4model, reference_config  # noqa
SNAPS = (20, 40, 60, 80)
STOP = float(os.environ.get('W8_TRAIN_STOP_EPOCH', '1e18'))


def build(arch):
    if arch == 'shared_c4':
        m = w4model('baseline'); assert sum(p.numel() for p in m.parameters()) == 584170; return m
    return w10_models.make(arch)


def traj(y, p):
    pr = p.argmax(1); s = (y == 0) | (y == 7); lp = np.log(np.maximum(p, 1e-12))
    return dict(class0_f1=float(f1_score(y == 0, pr == 0, zero_division=0)), class0_recall=float((pr[y == 0] == 0).mean()),
                pred0=int((pr == 0).sum()), true0_to7=int(((y == 0) & (pr == 7)).sum()),
                auroc_0v7=float(roc_auc_score(y[s] == 0, p[s, 0] - p[s, 7])), logmargin_0m7_true0=float((lp[y == 0, 0] - lp[y == 0, 7]).mean()),
                class7_f1=float(f1_score(y == 7, pr == 7, zero_division=0)))


def thermal_ok():
    for _ in range(30):
        r = resource()
        assert r['free_gib'] >= 25, 'disk guard'
        if r['gpu_temp'] <= 80:
            return r
        print('THERMAL PAUSE', r['gpu_temp'], flush=True); time.sleep(30)
    raise SystemExit('GPU temperature guard: >80C for 15 min')


def run(arch, norm, fold, seed=43):
    fold = int(fold); c = reference_config(); assert c['epochs'] == 80 and c['peak_lr'] == .002 and c['weight_decay'] == .0001 and c['warmup_epochs'] == 3 and c['label_smoothing'] == .1 and c['max_shift'] == 8
    d = O / 'runs' / f'{arch}_{norm}_seed{seed}_fold{fold}'; d.mkdir(parents=True, exist_ok=True)
    if (d / 'metadata.json').exists():
        print('ALREADY COMPLETE', d.name); return d
    tr, va = members(fold)
    torch.set_num_threads(4); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); dev = torch.device('cuda')
    x, ix = train_cache(norm, fold); ti = ix.get_indexer(tr.id); vi = ix.get_indexer(va.id); assert ti.min() >= 0 and vi.min() >= 0
    yt = torch.tensor(tr.label.to_numpy()); yv = va.label.to_numpy(); xv = x[vi]
    m = build(arch).to(dev); n = sum(p.numel() for p in m.parameters()); steps = math.ceil(len(tr) / 64)
    opt = torch.optim.AdamW(m.parameters(), lr=c['peak_lr'], weight_decay=c['weight_decay'])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: train.lr_at(s, 80 * steps, c['warmup_epochs'] * steps)); g = torch.Generator().manual_seed(seed)
    src = {p.name: sha(p) for p in [Path(__file__), Path(__file__).with_name('w8_common.py'), Path(__file__).with_name('gcnn.py'), Path(__file__).with_name('w10_models.py'), ROOT / 'src/x58/architectures/symmetry.py', ROOT / 'src/x58/wave4/train_strict.py', ROOT / 'src/galaxy_features.py', ROOT / 'src/x58/train.py']}
    cfg = dict(arch=arch, norm=norm, seed=seed, fold=fold, parameters=n, epochs=80, reference_recipe=c, train_n=len(tr), val_n=len(va),
               train_groups=int(tr.safety_guard.nunique()), val_groups=int(va.safety_guard.nunique()), strict_manifest_sha256=sha(W4 / 'strict_manifest.csv'),
               protocol_sha256=sha(O / 'configs/protocol.json'), source_hashes=src, input_cache_sha256=sha(W4 / 'cache/clean128.npy') if norm == 'N0' else j(Path(str(CACHE / (f'train_N1_fold{fold}' if norm == 'N1' else 'train_N2')) + '.json'))['sha256'],
               inference='ordinary invariant group readout', precision='FP32', snapshots=list(SNAPS), auxiliary_loss='0.15 CE derived 0/6/7/other' if arch=='resgc4_aux' else None, variant_contract_sha256=sha(O/'configs/architecture_addendum.json'),
               environment=dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__, gpu=torch.cuda.get_device_name()))
    if (d / 'config.json').exists():
        assert j(d / 'config.json') == cfg, 'config drift on resume'
    else:
        tr[C].to_csv(d / 'training_membership.csv', index=False); va[C].to_csv(d / 'evaluation_membership.csv', index=False); dump(d / 'config.json', cfg)
    hist = []; start = 1; elapsed = 0.; updates = exposure = 0
    if (d / 'last.pt').exists():
        ck = torch.load(d / 'last.pt', map_location='cpu', weights_only=False); assert ck['config'] == cfg
        m.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler']); g.set_state(ck['shuffle'])
        torch.set_rng_state(ck['rng']); torch.cuda.set_rng_state_all(ck['cuda_rng']); hist = ck['history']; start = ck['epoch'] + 1; elapsed = ck['elapsed_s']
        updates = hist[-1]['optimizer_updates']; exposure = hist[-1]['exposures']; print('RESUME', d.name, start, flush=True); del ck
    t0 = time.perf_counter()
    for ep in range(start, 81):
        if time.time() > STOP:
            raise SystemExit(75)
        r = thermal_ok(); m.train(); t = time.perf_counter(); perm = torch.randperm(len(tr), generator=g); ls = 0.; pred = []; ys = []; torch.cuda.reset_peak_memory_stats()
        for j0 in range(0, len(perm), 64):
            ids = perm[j0:j0 + 64]; opt.zero_grad(); xb = train.augment(train.batch(x, ti[ids.numpy()]), c['max_shift']); yb = yt[ids]
            for k in range(0, len(ids), 16):
                xx = xb[k:k + 16].to(dev); yy = yb[k:k + 16].to(dev); z = m(xx); loss = F.cross_entropy(z, yy, label_smoothing=c['label_smoothing'])
                if getattr(m,'aux_enabled',False):
                    aux_y=torch.full_like(yy,3);aux_y[yy==0]=0;aux_y[yy==6]=1;aux_y[yy==7]=2
                    loss=loss+0.15*F.cross_entropy(m.last_aux,aux_y)
                assert torch.isfinite(loss); (loss * len(yy) / len(ids)).backward(); ls += loss.item() * len(yy); pred.extend(z.detach().argmax(1).cpu().tolist()); ys.extend(yy.cpu().tolist())
            opt.step(); sched.step(); updates += 1; exposure += len(ids)
        train.sync(dev); secs = time.perf_counter() - t; p, inf = train.predict(m, xv, dev, 16, False); met = extra_metrics(yv, p)
        row = dict(epoch=ep, train_loss=ls / len(tr), train_f1=f1_score(ys, pred, average='weighted', zero_division=0), weighted_f1=met['weighted_f1'], macro_f1=met['macro_f1'],
                   nll=met['nll'], lr=opt.param_groups[0]['lr'], train_s=secs, validation_s=inf, peak_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
                   optimizer_updates=updates, exposures=exposure, resource=r, **traj(yv, p))
        hist.append(row); state = train.cpu_state(m)
        train.save(d / 'last.pt', dict(model=state, config=cfg, epoch=ep, history=hist, elapsed_s=elapsed + time.perf_counter() - t0, optimizer=opt.state_dict(),
                                       scheduler=sched.state_dict(), shuffle=g.get_state(), rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()))
        if ep in SNAPS:
            train.save(d / f'epoch{ep}.pt', dict(model=state, epoch=ep, config=cfg))
            q = va[C].copy(); q[PC] = p; q.to_csv(d / f'epoch{ep}_identity.csv', index=False)
        dump(d / 'history.json', hist); print(d.name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != 'resource'}), flush=True)
    assert updates == steps * 80 and exposure == len(tr) * 80 and len(hist) == 80
    p, inf = train.predict(m, xv, dev, 16, False); met = extra_metrics(yv, p); a = va[C].copy(); a[PC] = p; a.to_csv(d / 'ordinary.csv', index=False)
    dump(d / 'metadata.json', dict(config=cfg, checkpoint_epoch=80, checkpoint_sha256=sha(d / 'last.pt'), snapshot_sha256={e: sha(d / f'epoch{e}.pt') for e in SNAPS},
                                   probabilities_sha256=sha(d / 'ordinary.csv'), metrics=met, training_elapsed_s=elapsed + time.perf_counter() - t0,
                                   peak_allocated_mib=max(h['peak_allocated_mib'] for h in hist), parameters=n, optimizer_updates=updates, exposures=exposure,
                                   inference_s=inf, final_loss=hist[-1]['train_loss'], completed_utc=now()))
    print('COMPLETE', d.name, round(met['weighted_f1'], 6), flush=True); return d


if __name__ == '__main__':
    run(*sys.argv[1:4])
