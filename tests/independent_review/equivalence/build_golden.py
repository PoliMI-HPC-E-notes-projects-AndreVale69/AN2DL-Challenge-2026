"""Build golden fixtures from the RESEARCH implementations (impl_research). CPU only, a few minutes.

Inputs: development images of fold 4 only (never fold 0 or test images), existing development
artifacts, and synthetic data. Writes golden/*.npz, golden/*.csv and golden/MANIFEST.json
(fixture SHA-256, research source SHA-256, library versions, reference cross-checks).

Run (from the main repository root):
  OMP_NUM_THREADS=2 nice -n 19 uv run --locked --no-sync python tmp/claude-independent-review/equivalence/build_golden.py
"""
import json, sys, hashlib, platform, time
from pathlib import Path
import numpy as np, pandas as pd, torch
torch.set_num_threads(2)
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import impl_research as R
OUT = HERE/'golden'; OUT.mkdir(exist_ok=True)
PC = [f'p{i}' for i in range(10)]; t0 = time.perf_counter(); checks = {}
man = pd.read_csv(R.WT/'outputs/manifests/data_manifest_v1.csv')
clean = man[~man.grey & ~man.blank & (man.overlay_decision == 'clean')]
ids8 = sorted(clean[clean.fold == 4].id)[:8]; ids4 = ids8[:4]
assert (man.set_index('id').loc[ids8, 'fold'] == 4).all()
# 1. preprocessing
eff = R.preprocess_efficientnet(ids8); eff_inf = R.preprocess_efficientnet_inference(ids8)
dino = R.preprocess_dinov2(ids8); dino_ad = R.preprocess_dinov2_adapter(ids8); x58 = R.preprocess_x58(ids8)
checks['efficientnet_research_eq_inference_loader'] = float(np.abs(eff - eff_inf).max())
checks['dinov2_research_eq_final_adapter'] = float(np.abs(dino - dino_ad).max())
np.savez_compressed(OUT/'preprocessing.npz', ids=np.array(ids8), efficientnet=eff, dinov2=dino, x58=x58)
# 2. symmetry
g = torch.Generator().manual_seed(0); x = torch.randn(2, 3, 8, 8, generator=g)
dell = torch.stack([R.d4_view(x, v) for v in range(8)]).numpy()
xd = torch.stack([R.x58_dihedral(x, k, f) for f in (False, True) for k in range(4)]).numpy()
mapping = [int(next(j for j in range(8) if np.array_equal(xd[i], dell[j]))) for i in range(8)]
np.savez_compressed(OUT/'symmetry.npz', x=x.numpy(), dell_views=dell, x58_dihedral=xd, x58_to_dell_index=np.array(mapping))
# 3. architectures (state dict + input + output, so init RNG order does not matter)
arch = {}
for name, ctor in R.x58_models().items():
    torch.manual_seed(0); m = ctor()
    for b in m.modules():
        if isinstance(b, torch.nn.BatchNorm2d): b.running_mean.uniform_(-.5, .5); b.running_var.uniform_(.5, 2)
    m.eval(); s = 64 if name == 'c4' else 128; xi = torch.randn(2, 3, s, s, generator=torch.Generator().manual_seed(1))
    with torch.no_grad(): y = m(xi)
    arch[f'{name}_input'] = xi.numpy(); arch[f'{name}_logits'] = y.numpy()
    for k, v in m.state_dict().items(): arch[f'{name}__sd__{k}'] = v.numpy()
np.savez_compressed(OUT/'architectures_x58.npz', **arch)
pz, pooled, full = R.efficientnet_decomposition(ids8[:2])
checks['efficientnet_tail_prefix_eq_full_maxabs'] = float(np.abs(pooled - full).max())
np.savez_compressed(OUT/'architecture_efficientnet.npz', ids=np.array(ids8[:2]), prefix=pz, pooled=pooled)
# 4. checkpoint reconstruction
xq = R.x58_checkpoint_predict(ids8)
ref = pd.read_csv(R.MAIN/'outputs/runs/x58/received_wave1_fixed_schedule_20261125/fold4/X58-010_shared_c4_128_seed42/ordinary.csv').set_index('id').loc[ids8, PC].to_numpy()
checks['x58_ckpt_cpu_vs_recorded_ordinary_maxabs'] = float(np.abs(xq - ref).max())
dq, each = R.dell_fold4_ensemble_predict(ids4)
dref = pd.read_csv(R.WT/'outputs/runs/dell/wave3/adaptive_confirmation/seed_mean_oof.csv').set_index('id').loc[ids4, PC].to_numpy()
checks['dell_ckpt_cpu_vs_recorded_seed_mean_oof_maxabs'] = float(np.abs(dq - dref).max())
np.savez_compressed(OUT/'checkpoints.npz', x58_ids=np.array(ids8), x58_probs=xq, x58_recorded=ref, dell_ids=np.array(ids4), dell_probs=dq, dell_per_seed=each, dell_recorded=dref)
# 5. schedules
sch = dict(dell_final=np.array([R.dell_lr_factor(e) for e in range(1, 13)]),
           dell_research_12=np.array([R.dell_lr_factor_research(e, 12) for e in range(1, 13)]),
           dell_research_20=np.array([R.dell_lr_factor_research(e, 20) for e in range(1, 21)]))
warm, total = 2 * 56, 20 * 56
sch['hp_scale'] = np.array([R.hp_lr_scale(s, warm, total) for s in range(total + 5)])
sch['hp_scale_adapter'] = np.array([R.hp_lr_scale_adapter(s, warm, total) for s in range(total + 5)])
sch['hp_lambdalr_lr'] = R.lambdalr_sequence(lambda s: R.hp_lr_scale(s, warm, total), 3e-5, total)
xt, xw = 80 * 28, 3 * 28
sch['x58_lr_at'] = np.array([R.x58_lr_at(s, xt, xw) for s in range(xt)])
sch['x58_lambdalr_lr'] = R.lambdalr_sequence(lambda s: R.x58_lr_at(s, xt, xw), .002, xt)
checks['dell_final_eq_research_12'] = bool(np.allclose(sch['dell_final'], sch['dell_research_12'], rtol=0, atol=0))
checks['hp_adapter_eq_research'] = bool(np.array_equal(sch['hp_scale'], sch['hp_scale_adapter']))
np.savez_compressed(OUT/'schedules.npz', **sch, hp_warm_total=np.array([warm, total]), x58_total_warm=np.array([xt, xw]))
# 6. metrics, calibration, bootstrap
W4 = R.WT/'outputs/runs/dell/wave4/oof_v1'
def load(n): f = pd.read_csv(W4/f'{n}.csv').sort_values('id').reset_index(drop=True); return f, f[PC].to_numpy(float)
dref_, hp = load('hp2'); _, de = load('dell'); _, h70 = load('hp_dell_70'); y = dref_.label.to_numpy()
met = {n: R.score(y, p) for n, p in (('hp2', hp), ('dell', de), ('hp_dell_70', h70))}
rng = np.random.default_rng(0); ys = rng.integers(0, 9, 200); ps = rng.dirichlet(np.ones(10), 200); ps[:, 9] = 0; ps /= ps.sum(1, keepdims=True)  # class 9 absent from labels AND predictions
met['synthetic_class9_absent_in_y'] = dict(research_score=R.score(ys, ps), final_inference_macro=R.macro_f1_final_inference(ys, ps.argmax(1)))
met['calibration_hp2'] = R.calibration_metrics(dref_, hp)
d = dref_[['id', 'label', 'group', 'fold']]
bs = R.group_bootstrap(OUT/'bootstrap_run', d, dict(hp2=hp, dell=de), dict(hp2=['hp2'], dell=['dell'], mix=['hp2', 'dell']), 200, [('hp2', 'mix'), ('dell', 'hp2')])
bs.to_csv(OUT/'bootstrap.csv', index=False)
json.dump(met, open(OUT/'metrics.json', 'w'), indent=1, default=float)
# 7. aggregation
lg = np.load(R.WT/'outputs/runs/hp/received_wave3_inference_20261125/inference/fold4/logits.npz')
agg = {m: R.hp_aggregate(lg['c4'], m) for m in ('single', 'prob', 'logit')}
hp4 = dref_.set_index('id').loc[lg['ids'], PC].to_numpy()
checks['hp_c4_prob_aggregate_eq_hp2_oof_fold4_maxabs'] = float(np.abs(agg['prob'] - hp4).max())
fus = R.weighted_fusion([hp, de], [.7, .3]); checks['fusion_eq_recorded_hp_dell_70_maxabs'] = float(np.abs(fus - h70).max())
np.savez_compressed(OUT/'aggregation.npz', hp_ids=lg['ids'], hp_c4_logits=lg['c4'], **{f'hp_{k}': v for k, v in agg.items()}, fusion_inputs_ids=d.id.to_numpy(dtype=str), fusion_70_30=fus)
# 8. submission formatting
c, v = R.contract(); t = c.template(); P = np.random.default_rng(1).dirichlet(np.ones(10), len(t))
R.write_submission(t.id, P, OUT/'submission_synthetic.csv')
pr = t[['id']].copy(); pr[PC] = P; pr.to_csv(OUT/'probabilities_synthetic.csv', index=False)
checks['synthetic_submission_valid'] = v.validate(OUT/'submission_synthetic.csv', OUT/'probabilities_synthetic.csv')['valid']
files = sorted(p for p in OUT.rglob('*') if p.is_file())
manifest = dict(created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), seconds=time.perf_counter() - t0, python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__,
                fixture_ids=dict(fold4_clean_first8=ids8), cross_checks=checks, research_sources=R.SOURCES,
                fixtures={str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
json.dump(manifest, open(OUT/'MANIFEST.json', 'w'), indent=1, default=str); print(json.dumps(dict(checks=checks, seconds=manifest['seconds']), indent=1, default=str))
