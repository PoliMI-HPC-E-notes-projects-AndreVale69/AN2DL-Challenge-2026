"""Frozen inputs, immutable run contracts and atomic campaign I/O."""
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(os.environ.get('WAVE10_ROOT', str(Path(__file__).resolve().parents[2]))).resolve()
DELL = (ROOT / 'outputs/runs/dell').resolve()
CAMPAIGN = DELL / 'wave10_autonomous_campaign_20261128'
W12 = DELL / 'wave12_adaptation_integration_20261128'
W11 = DELL / 'wave11_multiscale_foundation_20261127'
A3 = CAMPAIGN / 'A3_channel_permutation'
FINAL = DELL / 'independent_submission_v3_dinov3_d2_20261128'
PROTOCOL_SHA = '4f4df29ad9cb9fe12c1f7e3d3388c87d9238a9dfb1936f296dd69426d22c091d'
A3_PROTOCOL_SHA = '806f587af9c2b2cd531f6be1f4c1b5ae9e0153780bd9a5e7d506d9640062e003'
A3_SOURCE_SHA = 'dcaf82ca6f9531b3b26a8032e42a23d481d90771d92f87a1865d6dcfe36a3153'
STRICT_SHA = '2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8'
DINO_SHA = 'a7637753a2e85d709d1a5474e13382d39e7bc581a35868b477585c970f36847f'
V2_SHA = '6652fd90fc9c23977659e58515778e16fbbcd43f0b01fc693089cebe6d64c2a9'
TRAIN_SHA = 'dd19cf10197e9d7600c27748cfa5eb024f59ad69145597526c3a27f35856d797'
FAMILY_SHA = 'dbf6b01957d4bac1b980cd27189fbbc1058307ed554e6b16a5f598703bc03db1'
TEMPLATE_SHA = '417de953194f8497793abf5952baac3ed0ac832570979b41af6a3a026a65a73d'
COLS = ['id', 'label', 'fold', 'group']
PC = [f'p{i}' for i in range(10)]
PERMS = ('RBG', 'GRB', 'GBR', 'BRG', 'BGR')
ROBUST = tuple(f'perm_{p}' for p in PERMS) + ('mixture_A',)
CONDITIONS = ('clean_d4', 'identity', *ROBUST, 'blur_1.5')
EXTRA = ('grayscale', 'sat_0.5', 'sat_2.0', 'gamma_0.5', 'gamma_2.0',
         'gain_0.6', 'gain_1.5', 'contrast_0.6', 'contrast_1.5', 'blur_0.7',
         'hue_+0.15', 'noise_8')
EPOCHS = {'A3': 12, 'A4': 12, 'A5': 12, 'A6': 12, 'A6_CE': 12,
          'B': 80, 'B2': 80, 'B_noise': 80, 'B_photo': 80, 'C': 80, 'C_D8': 80, 'C_D16': 80,
          'D': 12, 'E': 12, 'E_polar': 12, 'G': 80}
POLICIES = {
    'A3': 'D2, half uniform nonidentity RGB permutations',
    'A4': 'D2, half clean and half sampled photometric families/mixture',
    'A5': 'D2, luminance replicated into RGB at training and evaluation',
    'A6': 'D2, paired same-D4 clean plus photometric CE + 0.5 JS',
    'A6_CE': 'A6 exposure-matched paired CE control (zero JS)',
    'B': 'Scratch RGB, one-level Haar, clean D4',
    'B2': 'Scratch RGB, two-level Haar, clean D4',
    'B_noise': 'One-level Haar, outer-border noise normalization and asinh',
    'B_photo': 'B_noise with A4 photometric exposure',
    'C': 'Scratch true D4 group convolution, exact lattice actions',
    'C_D8': 'True group convolution with 8 rotations, interpolated 45-degree actions',
    'C_D16': 'True group convolution with 16 rotations, conditioning on qualified D8',
    'D': 'ConvNeXt V2 Tiny verified ImageNet weights, last-stage adaptation, A4 augmentation',
    'E': 'DINOv3 stages 2 and 3, pooled multiscale fusion and adaptation',
    'E_polar': 'E plus concentric linear/log radii and circular angular branch',
    'E_specialist': 'Frozen DINOv3 embeddings, train-only 0/6/7 specialist, fixed mass redistribution',
    'F': 'Group-disjoint six-order predictor, confidence abstention, archived D2 with matched views',
    'G': 'D4 group stem fused with Haar features',
    'D2_extra': 'Archived D2 inference only on extended matched corruption panel',
}
CONTROLS = {'A3': 'D2', 'A4': 'D2', 'A5': 'D2', 'A6': 'A6_CE', 'F': 'D2'}
KNOWN_BLOCKERS = {
    'D_two_stage_full': 'Deferred pending the V2 final-stage result and a separate exposure/compute contract',
    'E_contrastive': 'Conditional objective has no frozen positive-pair and compute comparison',
    'adaptive_weights': 'Archived outer-fold members have overlapping fit populations; nested refits are unavailable',
    'sky_only_noise': 'Archives provide exact seeded noise_8, with no separate sky-only corruption specification located',
    'exact_final_R_slot': 'Verified standalone final fits can be produced; no exact authorized final ResN2 probabilities found',
    'E_specialist_F_final': 'Development supported; portable auxiliary-model final fit and replay not implemented',
    'A3_external_logits': 'The immutable external fold-4 writer saves probabilities only',
}
SOURCE_NAMES = ('contracts.py', 'analysis.py', 'models.py', 'worker.py', 'controller.py')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=path.parent, prefix=f'.{path.name}.', delete=False) as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def write(path, value):
    atomic(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def hashlist(path):
    return {name.removeprefix('./'): digest
            for digest, name in (line.split(maxsplit=1) for line in Path(path).read_text().splitlines() if line)}


def verify(path, digest):
    require(sha(path) == digest, f'hash mismatch: {path}')


def validate_completion(path, required, expected=None):
    record = read(path / 'completion.json')
    require(record['status'] == 'complete', 'incomplete run')
    hashes = record['files']
    require(set(required) <= hashes.keys(), f'missing completion entries: {path}')
    for name, digest in hashes.items():
        target = path / name
        require(Path(name).name == name and not target.is_symlink() and name != 'completion.json',
                f'invalid completion file: {name}')
        verify(target, digest)
    if expected is not None:
        require(read(path / 'config.json') == expected, f'incompatible run: {path}')
    if 'final.pt' in hashes:
        require(record['checkpoint_sha256'] == hashes['final.pt'], 'checkpoint digest mismatch')
    return record


def complete(path, **metadata):
    files = {p.name: sha(p) for p in path.iterdir()
             if p.is_file() and p.name != 'completion.json' and not p.name.startswith('.') and not p.name.endswith('.tmp')}
    if 'final.pt' in files:
        metadata['checkpoint_sha256'] = files['final.pt']
    write(path / 'completion.json', dict(status='complete', files=files, **metadata))


def external_a3(fold, manifest, common):
    path = A3 / 'runs' / f'D2_fold{fold}'
    verify(A3 / 'protocol.json', A3_PROTOCOL_SHA)
    verify(A3 / 'src/adaptation.py', A3_SOURCE_SHA)
    train = manifest[manifest.fold != fold]
    val = manifest[manifest.fold == fold]
    record = validate_completion(path, [f'{c}.csv' for c in CONDITIONS] +
                                 ['final.pt', 'history.json', 'metrics.json', 'config.json',
                                  'training_membership.csv', 'evaluation_membership.csv'])
    cfg = read(path / 'config.json')
    expected = dict(fold=fold, epochs=12, batch=32, seed=42, train_n=len(train), eval_n=len(val),
                    protocol_sha256=A3_PROTOCOL_SHA, source_sha256=A3_SOURCE_SHA,
                    train_policy=read(A3 / 'protocol.json')['augmentation'],
                    optimizer=dict(stage2=2e-5, stage3=5e-5, head=.001, wd=.05))
    require(all(cfg.get(k) == v for k, v in expected.items()), 'A3 configuration mismatch')
    require(cfg['weights']['weights_sha256'] == DINO_SHA and '+xpu' in cfg['torch'], 'A3 checkpoint or backend mismatch')
    historical = hashlist(W12 / 'SHA256SUMS')
    verify(W12 / 'qualification.json', historical['qualification.json'])
    require(cfg['frozen_prefix_sha256'] == read(W12 / 'qualification.json')['frozen_prefix_sha256'],
            'A3 frozen prefix differs from D2')
    for name, digest in cfg['source_hashes'].items():
        require(name in {'finetune.py', 'extract_features.py', 'w11common.py',
                         'foreground.py', 'ps_transforms.py'}, 'unexpected A3 dependency')
        verify(W11 / 'src' / name, digest)
    require(len(cfg['source_hashes']) == 5, 'A3 dependency hashes missing')
    require(record['exposure'] == len(train) * 12 and record['updates'] == math.ceil(len(train) / 32) * 12,
            'A3 exposure mismatch')
    import pandas as pd
    for name, part in [('training', train), ('evaluation', val)]:
        actual = pd.read_csv(path / f'{name}_membership.csv')
        require(actual[COLS].equals(part[COLS].reset_index(drop=True)), f'A3 {name} membership mismatch')
    for cond in CONDITIONS:
        common.load_probs(path / f'{cond}.csv', val, 'group')
    return path, record
