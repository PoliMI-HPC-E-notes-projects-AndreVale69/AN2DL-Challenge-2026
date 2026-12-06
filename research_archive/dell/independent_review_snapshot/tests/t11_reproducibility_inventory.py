"""T11 - reproducibility inventory: exact files, hashes, sizes and roles for the strongest candidates.

Read-only. Hashes every listed file EXCEPT competition test-prediction outputs, whose existence is
recorded but whose contents are not opened. The training-image directory is fingerprinted as
SHA-256 over sorted (filename, file-SHA-256) lines. Test images are not read.
Roles: inference = needed to regenerate competition probabilities from finished checkpoints;
       training  = additionally needed to regenerate the final checkpoints;
       science   = development evidence (OOF, dev checkpoints, research code, logs) behind the choice.
Usage: python t11_reproducibility_inventory.py <main-root> <worktree-root> <out-dir>
"""
import sys, json, hashlib, re, ast, tomllib
from pathlib import Path
import pandas as pd
M, W, O = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]); O.mkdir(parents=True, exist_ok=True)
D = W/'outputs/runs/dell'; G = D/'wave4/final_gate'; HP = M/'outputs/runs/hp'; X = M/'outputs/runs/x58'; I = D/'independent_submission_v1'
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
rows = []
def add(cand, role, kind, p, note='', hash_it=True):
    p = Path(p); ex = p.exists()
    rows.append(dict(candidate=cand, role=role, kind=kind, path=str(p.relative_to(M.parent)) if M.parent in p.parents else str(p), exists=ex,
                     bytes=p.stat().st_size if ex and p.is_file() else None, sha256=(sha(p) if ex and p.is_file() and hash_it else ('not-hashed: test prediction output' if ex and not hash_it else None)), note=note))
def local_imports(f, seen):
    if f in seen or not f.exists(): return
    seen.add(f); t = ast.parse(f.read_text())
    for n in ast.walk(t):
        mod = n.module if isinstance(n, ast.ImportFrom) else (n.names[0].name if isinstance(n, ast.Import) else None)
        if mod and (f.parent/f'{mod.split(".")[0]}.py').exists(): local_imports(f.parent/f'{mod.split(".")[0]}.py', seen)
# ---- environment
lock = tomllib.loads((W/'uv.lock').read_text()); pins = {p['name']: p['version'] for p in lock['package'] if p['name'] in ('torch', 'numpy', 'pandas', 'scikit-learn', 'scipy', 'pillow', 'pytorch-triton-xpu', 'intel-sycl-rt')}
deps = {p.name.split('-')[0]: p.name.split('-')[1].removesuffix('.dist-info') for p in (D/'direct_deps').glob('*.dist-info')}
for c in ('ALL',):
    for f in ('uv.lock', 'pyproject.toml'): add(c, 'inference', 'environment', W/f, 'root project lock (torch pin, profiles)')
    add(c, 'inference', 'environment', M/'scripts/prepare-env.py', 'backend selection')
# ---- data
dataset = hashlib.sha256('\n'.join(f'{p.name} {sha(p)}' for p in sorted((W/'data/train').glob('*.png'))).encode()).hexdigest()
for c in ('ALL',):
    add(c, 'training', 'data', W/'data/train.csv'); add(c, 'inference', 'data', W/'data/sample_submission.csv', 'official template, ID order')
    add(c, 'training', 'data', W/'outputs/manifests/data_manifest_v1.csv', 'manifest v1'); add(c, 'training', 'data', W/'outputs/splits/split_v1.csv', 'split v1')
    add(c, 'training', 'data', M/'src/01_dataset_reading.ipynb', 'creates split/groups'); add(c, 'training', 'data', M/'src/03_corruption_detection.ipynb', 'overlay decisions')
# ---- C1 Dell independent v1 (final candidate in production)
C = 'C1_dell_effnetv2s_3seed_D4_final'
seen = set(); [local_imports(W/'src'/f, seen) for f in ('dell_submit_v1_native.py', 'final_inference.py', 'submission_validation.py')]
for f in sorted(seen): add(C, 'inference', 'source', f, 'import closure of production path')
add(C, 'inference', 'source', I/'run_pipeline.sh'); add(C, 'inference', 'config', I/'test_inference_authorization.json'); add(C, 'inference', 'config', I/'candidate.md')
for f in ('tf_efficientnetv2_s.in1k.safetensors', 'tf_efficientnetv2_s.in1k.config.json', 'tf_efficientnetv2_s.in1k.revision'): add(C, 'inference', 'pretrained', D/'direct_weights'/f, 'ImageNet-1k, Apache-2.0')
for s in (42, 43, 44):
    add(C, 'inference', 'checkpoint', I/f'seed_{s}/last.pt', f'final fit seed {s}, epoch 12')
    for f in ('config.json', 'history.csv', 'training_complete.json', 'train_ids.csv'): add(C, 'training', 'config', I/f'seed_{s}/{f}')
for f in ('final_training_authorization.json', 'final_train.csv', 'official_rules.json', 'pipeline_status.log'): add(C, 'training', 'config', I/f)
for f in ('metadata.json', 'ids.csv', 'prefix.npy'): add(C, 'training', 'cache', I/'training_prefix'/f, 'frozen-prefix cache (regenerable)')
for f in ('test_dell/probabilities.csv', 'test_dell/per_seed_probabilities.npz', 'test_dell/provenance.json', 'validated_candidate/submission.csv', 'validated_candidate/probabilities.csv', 'completion_report.json'):
    add(C, 'inference', 'output', I/f, 'produced by running pipeline; contents not opened', hash_it=False)
for f in range(1, 5):
    add(C, 'science', 'checkpoint', D/f'wave2/DELL-W2-003_fold{f}_seed42_ep12/last.pt', 'dev fold model seed 42')
    for s in (43, 44): add(C, 'science', 'checkpoint', D/f'wave3/DELL-W3-010i_fold{f}_seed{s}_ep12/last.pt', f'dev fold model seed {s}')
for f in ('dell_wave2_finetune.py', 'dell_wave3_seed_train.py', 'dell_wave3_rotation.py', 'dell_wave3_promote.py', 'dell_wave3_ensemble.py', 'RESEARCH_LOG_DELL.md'): add(C, 'science', 'source', W/'src'/f)
add(C, 'science', 'artifact', D/'wave3/adaptive_confirmation/seed_mean_oof.csv', 'dev OOF 0.718537'); add(C, 'science', 'artifact', D/'wave2/efficientnet_prefix_fp32.npz', 'dev identity prefix cache')
# ---- C2 HP adapted DINOv2-B (seeds 42/43), C3 HP70/Dell30
C = 'C2_hp_dinov2b_1block_cls_C4'
for f in range(1, 5):
    add(C, 'science', 'checkpoint', HP/f'received_wave2_final_20261125/finetune/HP-W2-014_base_cls_fold{f}_seed42/last.pt', 'seed 42 fixed epoch 20 (= HP-W3-002 replay)')
    add(C, 'science', 'checkpoint', G/f'hp_seed43_complete/outputs/runs/hp/wave3/train/HP-W3-010_b1_cls_fold{f}_seed43/final.pt', 'seed 43 fixed epoch 20')
    add(C, 'science', 'artifact', HP/f'received_wave3_inference_20261125/inference/fold{f}/logits.npz', 'C4 logits seed 42')
for f in sorted((HP/'received_wave3_inference_20261125/src').glob('*')) + sorted((G/'hp_seed43_complete/src').glob('*.py')): add(C, 'training', 'source', f, 'transferred HP source copy')
add(C, 'inference', 'source', W/'src/dell_gate_hp_native_v2.py', 'native final adapter (not yet run)')
add(C, 'inference', 'pretrained', Path('<HP machine>/dinov2_vitb14 (sha256 0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73, revision 7764ea0f…)'), 'NOT on the Dell: HP inference not reproducible here')
add(C, 'science', 'artifact', D/'wave4/oof_v1/hp2.csv', 'dev OOF 0.772774'); add(C, 'science', 'artifact', G/'hp_seed43_files.json'); add(C, 'science', 'artifact', G/'paired_vs_hp2seed.json')
C = 'C3_hp70_dell30_ensemble'
for f in ('hp_dell_70.csv', 'ensemble_candidates.csv', 'fold_metrics.csv'): add(C, 'science', 'artifact', D/'wave4/oof_v1'/f)
add(C, 'science', 'source', W/'src/dell_wave4_integrate.py'); add(C, 'inference', 'source', W/'src/final_inference.py', 'weighted probability merger')
add(C, 'science', 'config', G/'complete_artifact_comparison_plan.json'); add(C, 'science', 'config', G/'candidate_selection_provisional.md')
# ---- C4 X58 Shared C4
C = 'C4_x58_shared_c4'
add(C, 'science', 'checkpoint', G/'x58_native_fold4/outputs/runs/x58/X58-010_shared_c4_128_seed42/last.pt', 'fold 4 epoch 80')
for f in (1, 2):
    add(C, 'science', 'checkpoint', G/f'x58_completed_folds12/outputs/runs/x58/wave2/raw/shared_fold{f}_seed42/last.pt', f'fold {f} epoch 80')
    add(C, 'science', 'artifact', G/f'x58_completed_folds12/outputs/runs/x58/wave2/fixed/shared_fold{f}_seed42/ordinary.csv')
add(C, 'science', 'artifact', X/'received_wave1_fixed_schedule_20261125/fold4/X58-010_shared_c4_128_seed42/ordinary.csv')
for f in sorted((G/'x58_native_fold4/src').rglob('*.py')) + sorted((G/'x58_completed_folds12/src').rglob('*.py')): add(C, 'training', 'source', f, 'transferred X58 source copy')
add(C, 'inference', 'source', W/'src/dell_gate_x58_native_v2.py', 'native final adapter (not yet run)')
add(C, 'science', 'artifact', Path('<X58 machine>/fold3 run'), 'MISSING: X58 fold 3 not available')
# ---- C5 physical morphology
C = 'C5_physical_logistic'
for f in ('dell_wave4_physical.py',): add(C, 'inference', 'source', W/'src'/f)
add(C, 'inference', 'source', W/'src/galaxy_features.py'); add(C, 'training', 'artifact', W/'outputs/features/features_v1_plain.csv'); add(C, 'science', 'artifact', D/'wave4/oof_v1/physical.csv')
# ---- historical
C = 'H_historical_public'
add(C, 'science', 'source', M/'src/08_cnn_long_training.ipynb', 'public 0.6661'); add(C, 'science', 'source', M/'src/06_classical_baseline.ipynb', 'public 0.5741')
for f in ('cnn_long_ens3_v1.csv', 'hgb_balanced_v1.csv'): add(C, 'science', 'output', M/'outputs/submissions'/f, 'submitted file; contents not opened', hash_it=False)
inv = pd.DataFrame(rows); inv.to_csv(O/'reproducibility_inventory.csv', index=False)
env = dict(python_requires=tomllib.loads((W/'pyproject.toml').read_text()).get('project', {}).get('requires-python'), uv_lock_pins=pins, dell_direct_deps=deps,
           train_image_dir_fingerprint=dataset, n_train_images=len(list((W/'data/train').glob('*.png'))),
           counts={f'{a}|{b}': int(n) for (a, b), n in inv.groupby(['candidate', 'role']).size().items()}, missing=inv[~inv.exists & ~inv.path.str.startswith('<')].path.tolist(),
           external=inv[inv.path.str.startswith('<')][['candidate', 'path', 'note']].to_dict('records'),
           total_bytes_by_role=inv.groupby('role').bytes.sum().to_dict())
json.dump(env, open(O/'reproducibility_environment.json', 'w'), indent=1, default=str); print(json.dumps(env, indent=1, default=str))
