"""Stage A: verify the common strict protocol across HP/Dell/X58 and build the model registry.

Writes protocols/protocol_verification.json, registry/registry.json, registry/registry.csv,
strict_predictions/index.json. Recomputes every primary metric from the probability matrices.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from w10common import *

m = manifest(); y = m.label.to_numpy(); folds = m.fold.to_numpy()
V = dict(manifest=dict(path=str(MANIFEST), sha256=MANIFEST_SHA, rows=len(m), fold_counts=m.fold.value_counts().sort_index().to_dict(),
                       families=int(m.group.nunique()), class_counts=m.label.value_counts().sort_index().to_dict()), checks=[])

def check(name, ok, **kw):
    V['checks'].append(dict(check=name, passed=bool(ok), **kw)); assert ok, name

# ---- 1. manifests from all machines: semantic equivalence
check('family never spans folds', m.groupby('group').fold.nunique().max() == 1)
check('class order 0..9 present', sorted(m.label.unique()) == list(range(10)))
hp_p = RUNS / 'hp/received_wave5_strict_protocol_20261126/strict_development.csv'
check('HP strict-protocol delivery manifest identical', sha(hp_p) == MANIFEST_SHA)
d9 = DELL9 / 'manifests/strict_development.csv'
check('Dell Wave 9 manifest identical', sha(d9) == MANIFEST_SHA)
xm = pd.read_csv(X58W5 / 'final/configs/strict_manifest.csv').set_index('id').loc[m.id].reset_index() if (X58W5 / 'final/configs/strict_manifest.csv').exists() else pd.read_csv(X58W5 / 'qualified/configs/strict_manifest.csv').set_index('id').loc[m.id].reset_index()
check('X58 manifest semantically equivalent (id,label,fold; group=historical_group; safety_guard=group)',
      len(xm) == 2104 and np.array_equal(xm.label, m.label) and np.array_equal(xm.fold, m.fold)
      and np.array_equal(xm.group, m.historical_group) and np.array_equal(xm.safety_guard, m.group))
emb = pd.read_csv(HP5 / 'historical_clean_embargo.csv')
check('historical embargo (278) disjoint from strict evaluation', len(emb) == 278 and set(emb.id).isdisjoint(m.id))
check('no fold-0 rows in strict manifest', 0 not in set(m.fold))

# ---- 2. per-fold training/evaluation membership on every machine
def membership(train_csv, eval_csv, fold, who):
    tr = pd.read_csv(train_csv); ev = pd.read_csv(eval_csv)
    exp_tr = set(m.id[m.fold != fold]); exp_ev = set(m.id[m.fold == fold])
    gcol = 'safety_guard' if 'safety_guard' in tr.columns else 'group'
    fam_tr = set(m.set_index('id').loc[list(tr.id)].group)
    fam_ev = set(m.set_index('id').loc[list(ev.id)].group)
    check(f'{who} fold{fold} train = strict non-fold rows', set(tr.id) == exp_tr, n=len(tr))
    check(f'{who} fold{fold} eval = strict fold rows', set(ev.id) == exp_ev, n=len(ev))
    check(f'{who} fold{fold} no family overlap', not fam_tr & fam_ev)

for exp in ['hp4_control', 'hp4_cls_radial', 'six_block']:
    for f in FOLDS:
        d = HP5 / 'train' / exp / f'fold{f}'
        membership(d / 'training_membership.csv', d / 'evaluation_membership.csv', f, f'HP {exp}')
for arm in ['none', 'perm']:
    for s in [42, 43, 44]:
        for f in FOLDS:
            d = DELL9 / 'runs' / f'{arm}_fold{f}_seed{s}'
            membership(d / 'training_membership.csv', d / 'evaluation_membership.csv', f, f'Dell {arm} s{s}')
for f in FOLDS:
    d = X58W5 / 'final/wave4_baseline' / f'baseline_seed43_fold{f}'
    membership(d / 'training_membership.csv', d / 'evaluation_membership.csv', f, 'X58 baseline s43')
for pol in ['perm', 'permblur', 'mild']:
    d = X58W5 / 'final/runs' / f'{pol}_seed43_fold4'
    membership(d / 'training_membership.csv', d / 'evaluation_membership.csv', 4, f'X58 {pol} s43')

# ---- 3. OOF prediction files: load, align, recompute
DCOND = {'clean': 'clean_d4', 'identity': 'identity_c4', **{f'perm_{p}': f'perm_{p}' for p in PERMS}, 'blur_1.5': 'blur_1.5', 'mixture_A': 'mixture_A'}
dell_dir = {('none', 42): 'primary_oof_none', ('perm', 42): 'primary_oof_perm', ('none', 43): 'seed43_oof_none',
            ('perm', 43): 'seed43_oof_perm', ('none', 44): 'seed44_oof_none', ('perm', 44): 'seed44_oof_perm'}
X58_CONDS = ['identity'] + [f'perm_{p}' for p in PERMS] + ['blur_0.7', 'blur_1.0', 'blur_1.5', 'mixture_A', 'gain_0.6', 'gain_1.5', 'grayscale', 'noise_8', 'rotation90', 'rotation180', 'rotation270']

models = []
def reg(**r): models.append(r)

hp_cost = pd.read_csv(HP5 / 'train_folds.csv')
for exp, mid, arch in [('hp4_control', 'HP4', 'DINOv2 ViT-B/14, 4 trainable blocks, CLS head'),
                       ('hp4_cls_radial', 'HP4_CLS_RADIAL', 'DINOv2 ViT-B/14, 4 trainable blocks, CLS + radial pooled head'),
                       ('six_block', 'HP6', 'DINOv2 ViT-B/14, 6 trainable blocks, CLS head')]:
    path = HP5 / 'oof' / exp / 'probabilities.csv'
    p = load_probs(path, m, group_col='group')
    c = hp_cost[hp_cost.experiment == exp]
    reported = json.loads((HP5 / 'oof' / exp / 'metrics.json').read_text())
    mm = metrics(p, y, folds)
    reg(model_id=mid, machine='HP', architecture=arch, seed=42, protocol='fully strict retrained (HP Wave 5)', manifest_sha256=MANIFEST_SHA,
        fold_coverage=FOLDS, checkpoint_provenance=[str(HP5 / 'train' / exp / f'fold{f}' / 'final.pt') for f in FOLDS],
        augmentation='random C4 orientation per exposure', inference='C4 probability mean',
        clean_oof=str(path), clean_oof_sha256=sha(path), corruption_oof={}, competition_probabilities=None,
        metrics=mm, reported_weighted_f1=reported['weighted_f1'], recomputed_matches_reported=abs(mm['weighted_f1'] - reported['weighted_f1']) < 1e-9,
        trainable_parameters=int(c.trainable_parameters.iloc[0]), train_seconds_total=float(c.seconds.sum()), inference_seconds_total=float(c.inference_seconds.sum()),
        status='verified', strict_ensemble_eligible=True, competition_ensemble_eligible=False)
reg_hp6 = models[-1]
reg_hp6['competition_probabilities'] = str(HP6SUB / 'inference/probabilities.csv')
reg_hp6['competition_ensemble_eligible'] = True
reg_hp6['competition_note'] = 'Final HP6 refit on 2,979 approved images; same recipe as strict development, different training population.'

for (arm, s), dname in dell_dir.items():
    cor = {}
    for k, v in DCOND.items():
        fp = DELL9 / 'predictions' / dname / f'{v}.csv'
        load_probs(fp, m, group_col='group'); cor[k] = str(fp)
    p = load_probs(cor['clean'], m)
    secs = sum(json.loads((DELL9 / 'runs' / f'{arm}_fold{f}_seed{s}' / 'completion.json').read_text())['training_seconds'] for f in FOLDS)
    reg(model_id=f'DELL_{arm.upper()}_S{s}', machine='Dell', architecture='EfficientNetV2-S (tf_efficientnetv2_s.in1k), frozen prefix, last-stage fine-tune',
        seed=s, protocol='fully strict retrained (Dell Wave 9)', manifest_sha256=MANIFEST_SHA, fold_coverage=FOLDS,
        checkpoint_provenance=[str(DELL9 / 'runs' / f'{arm}_fold{f}_seed{s}' / 'final.pt') for f in FOLDS],
        augmentation=('p=0.5 uniform non-identity RGB permutation' if arm == 'perm' else 'none (identity RGB)') + '; existing geometric policy',
        inference='clean: D4 8-view mean; corruption: C4 4-view mean', clean_oof=cor['clean'], clean_oof_sha256=sha(cor['clean']),
        corruption_oof={k: v for k, v in cor.items() if k != 'clean'}, competition_probabilities=None,
        metrics=metrics(p, y, folds), train_seconds_total=float(secs), status='verified', strict_ensemble_eligible=True,
        competition_ensemble_eligible=False, competition_note='No final-fit Dell Wave 9 model exists; final fitting not authorized.')

# Dell seed ensembles (equal averaging), checked against Wave 9's own seed-mean files
for arm in ['none', 'perm']:
    cor = {}
    out = W / 'strict_predictions' / f'dell_{arm}_3seed'
    out.mkdir(parents=True, exist_ok=True)
    for k, v in DCOND.items():
        ps = [load_probs(DELL9 / 'predictions' / dell_dir[(arm, s)] / f'{v}.csv', m) for s in [42, 43, 44]]
        avg = np.mean(ps, 0)
        ref = load_probs(DELL9 / 'predictions' / f'{arm}_complete_seed_mean' / f'{v}.csv', m)
        check(f'Dell {arm} 3-seed mean reproduces Wave 9 file ({k})', np.abs(avg - ref).max() < 1e-6, max_abs=float(np.abs(avg - ref).max()))
        df = m[['id', 'label', 'fold', 'group']].copy(); df[PC] = avg
        df.to_csv(out / f'{k}.csv', index=False); cor[k] = str(out / f'{k}.csv')
    reg(model_id=f'DELL_{arm.upper()}_3SEED', machine='Dell', architecture='3-seed equal-probability ensemble of EfficientNetV2-S',
        seed=[42, 43, 44], protocol='fully strict retrained (Dell Wave 9)', manifest_sha256=MANIFEST_SHA, fold_coverage=FOLDS,
        checkpoint_provenance='see seed components', augmentation=('p=0.5 RGB permutation' if arm == 'perm' else 'none'),
        inference='clean D4; corruption C4', clean_oof=cor['clean'], clean_oof_sha256=sha(cor['clean']),
        corruption_oof={k: v for k, v in cor.items() if k != 'clean'}, competition_probabilities=None,
        metrics=metrics(load_probs(cor['clean'], m), y, folds), status='verified (derived, equal mean)', strict_ensemble_eligible=True,
        competition_ensemble_eligible=False)

# X58 complete strict seed-43 baseline
cor = {}
for k in X58_CONDS:
    fp = X58W5 / 'final/metrics/baseline_oof' / f'baseline_{k}.csv'
    load_probs(fp, m, group_col='safety_guard'); cor[k] = str(fp)
cor['clean'] = cor.pop('identity')
xsecs = sum(json.loads((X58W5 / 'final/wave4_baseline' / f'baseline_seed43_fold{f}' / 'metadata.json').read_text()).get('training_elapsed_s', np.nan) for f in FOLDS)
reg(model_id='X58_C4_S43', machine='X58', architecture='Shared C4 (rotation-equivariant shared CNN), 128px asinh-normalised input',
    seed=43, protocol='fully strict retrained (X58 Wave 4 baseline, Wave 5 benchmark)', manifest_sha256=MANIFEST_SHA + ' (semantically equivalent X58 CSV)',
    fold_coverage=FOLDS, checkpoint_provenance=[str(X58W5 / 'final/wave4_baseline' / f'baseline_seed43_fold{f}') for f in FOLDS],
    augmentation='original Shared C4 policy (no permutation/blur)', inference='ordinary (identity) X58 inference', clean_oof=cor['clean'],
    clean_oof_sha256=sha(cor['clean']), corruption_oof={k: v for k, v in cor.items() if k != 'clean'},
    competition_probabilities=None, metrics=metrics(load_probs(cor['clean'], m), y, folds), train_seconds_total=float(xsecs),
    status='verified', strict_ensemble_eligible=True, competition_ensemble_eligible=False,
    competition_note='Final X58 competition seeds 42/43 are historical independent fits (Wave 1/2 recipe); no strict seed-42 OOF exists.')

# X58 fold-4-only robust variants
m4 = m[m.fold == 4].reset_index(drop=True)
for pol in ['baseline', 'perm', 'permblur', 'mild']:
    cor = {}
    for k in X58_CONDS:
        fp = X58W5 / 'final/metrics' / f'{pol}_seed43_fold4' / f'{k}.csv'
        if fp.exists(): load_probs(fp, m4, group_col='safety_guard'); cor[k] = str(fp)
    cor['clean'] = cor.pop('identity')
    reg(model_id=f'X58_{pol.upper()}_S43_FOLD4', machine='X58', architecture='Shared C4', seed=43,
        protocol='strict, fold 4 only (525 rows)', manifest_sha256=MANIFEST_SHA, fold_coverage=[4],
        checkpoint_provenance=str(X58W5 / 'final/runs' / f'{pol}_seed43_fold4') if pol != 'baseline' else str(X58W5 / 'final/wave4_baseline/baseline_seed43_fold4'),
        augmentation={'baseline': 'original', 'perm': 'RGB permutation', 'permblur': 'permutation + blur', 'mild': 'permutation + mild blur'}[pol],
        clean_oof=cor['clean'], clean_oof_sha256=sha(cor['clean']), corruption_oof={k: v for k, v in cor.items() if k != 'clean'},
        metrics=metrics(load_probs(cor['clean'], m4), m4.label.to_numpy()), status='verified (fold 4 only; exploratory)',
        strict_ensemble_eligible='fold-4 exploratory only', competition_ensemble_eligible=False)

# Historical / competition-only artifacts (not strict)
for s in [42, 43, 44]:
    fp = X58SUB / 'validated_candidate' / f'seed{s}' / 'probabilities.csv'
    reg(model_id=f'X58_FINAL_S{s}', machine='X58', architecture='Shared C4 (historical independent submission v1)', seed=s,
        protocol='historical final fit (not strict); no strict OOF for this checkpoint', manifest_sha256=None, fold_coverage=[],
        checkpoint_provenance=str(X58SUB / f'seed_{s}' / 'last.pt') if s != 44 else str(X58SUB / 'seed_44'),
        clean_oof=None, corruption_oof={}, competition_probabilities=str(fp) if fp.exists() else None,
        competition_probabilities_sha256=sha(fp) if fp.exists() else None, status='competition probabilities only',
        strict_ensemble_eligible=False, competition_ensemble_eligible=fp.exists())
reg(model_id='HP4_FINAL', machine='HP', architecture='DINOv2 ViT-B/14 HP4 (historical final fit)', protocol='historical final fit (not strict)',
    clean_oof=None, competition_probabilities=None, status='not located in this wave (prior submissions used it); not required', strict_ensemble_eligible=False,
    competition_ensemble_eligible=False)

V['all_passed'] = all(c['passed'] for c in V['checks'])
V['n_checks'] = len(V['checks'])
V['notes'] = [
    'X58 stores HP family as safety_guard and historical_group as group; mapping verified row-by-row.',
    'Strict training populations are exactly the other three strict folds (no embargoed or fold-0 rows).',
    'Dell clean = D4 8-view mean; Dell corruption conditions and identity_c4 = C4 4-view mean. X58 identity = its ordinary inference. HP = C4 mean.',
    'Corruption transforms: Dell and X58 import byte-identical ps_transforms.py (sha 772f0b5a...); mixture_A seeds = sha256("psB|mixA|<id>") in both; transforms applied to native 256x256 uint8 before each model\'s own resize (Dell 224 bicubic; X58 2x2 mean to 128 after per-channel noise normalisation + asinh). X58 permutations are applied to its normalised cache; per-channel normalisation, elementwise asinh and spatial pooling commute with a channel permutation, so this is equivalent up to float rounding.',
    'Fold 0 is not part of any Wave 10 input; no fold-0 labels were read.']
dump(W / 'protocols/protocol_verification.json', V)
dump(W / 'registry/registry.json', models)
rows = []
for r in models:
    mm = r.get('metrics') or {}
    rows.append(dict(model_id=r['model_id'], machine=r['machine'], seed=r.get('seed'), protocol=r['protocol'], folds=r.get('fold_coverage'),
                     weighted_f1=mm.get('weighted_f1'), macro_f1=mm.get('macro_f1'), accuracy=mm.get('accuracy'), nll=mm.get('nll'), brier=mm.get('brier'),
                     ece15=mm.get('ece15'), targeted=(mm.get('targeted_confusions') or {}).get('total'), n_corruption_conditions=len(r.get('corruption_oof') or {}),
                     competition_probabilities=r.get('competition_probabilities'), strict_eligible=r['strict_ensemble_eligible'],
                     competition_eligible=r['competition_ensemble_eligible'], status=r['status']))
pd.DataFrame(rows).to_csv(W / 'registry/registry.csv', index=False)
print(pd.DataFrame(rows)[['model_id', 'folds', 'weighted_f1', 'macro_f1', 'nll', 'ece15', 'targeted', 'status']].to_string())
print('checks', V['n_checks'], 'all passed', V['all_passed'])
