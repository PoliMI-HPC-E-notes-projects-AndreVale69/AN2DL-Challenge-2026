"""T12 - independent integrity verification of outputs/runs/dell/independent_submission_v1 (read-only).

Prints only booleans, counts, hashes and shapes. Never prints predictions, labels, class counts or
class distributions of the competition outputs (structural invariants only).
Checks:
  * every SHA-256 in completion_report.json['hashes'] equals the current file bytes
  * approvals chain: test approval references the training approval; checkpoint configs reference both
  * script_sha256 pinned in the approval vs current source bytes (detects post-run edits)
  * training: 3 seeds, epoch 12, frozen prefix unchanged, shared prefix cache, train ids == approved manifest
  * approved manifest == conservative clean set from manifest/split v1 (2,985; v1 hashes)
  * submission: header, 14,736 rows, id order == official template, integer labels in [0,9]
  * probabilities: p0..p9, finite, non-negative, rows sum to 1, argmax == submitted label,
    merged == dell-only probabilities (single member, weight 1), per-seed mean == merged
Usage: python t12_dell_submission_v1_verify.py <worktree-root>
"""
import sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd
W = Path(sys.argv[1]).resolve(); I = W/'outputs/runs/dell/independent_submission_v1'; PC = [f'p{i}' for i in range(10)]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
r = json.loads((I/'completion_report.json').read_text()); res = {}
res['report_status'] = r['status']; res['report_no_upload'] = r['no_upload']; res['report_outer_evaluation'] = r['outer_evaluation']
mism = [f for f, h in r['hashes'].items() if sha(I/f) != h]; res['report_hashes_checked'] = len(r['hashes']); res['report_hash_mismatches'] = mism
fa = json.loads((I/'final_training_authorization.json').read_text()); ta = json.loads((I/'test_inference_authorization.json').read_text())
res['approval_chain_ok'] = ta['training_approval_sha256']['final'] == sha(I/'final_training_authorization.json') and fa['training_manifest_sha256']['final'] == sha(I/'final_train.csv') == ta['training_manifest_sha256']['final']
res['script_pins'] = {f: sha(W/'src'/f) == h for f, h in fa['script_sha256'].items()}
res['test_approval_script_pins_equal_training'] = ta['script_sha256'] == fa['script_sha256']
res['pretrained_hash_ok'] = sha(W/'outputs/runs/dell/direct_weights/tf_efficientnetv2_s.in1k.safetensors') == fa['models']['dell']['checkpoint_sha256']
tr = []
for s in (42, 43, 44):
    c = json.loads((I/f'seed_{s}/config.json').read_text()); t = json.loads((I/f'seed_{s}/training_complete.json').read_text())
    h = pd.read_csv(I/f'seed_{s}/history.csv')
    tr.append(dict(seed=s, epoch=t['epoch'], frozen_unchanged=t['frozen_unchanged'], ckpt_ok=t['checkpoint_sha256'] == sha(I/f'seed_{s}/last.pt'),
                   cfg_approval_ok=c['approval_sha256'] == sha(I/'final_training_authorization.json'), cfg_manifest_ok=c['training_manifest_sha256'] == sha(I/'final_train.csv'),
                   history_epochs=len(h), final_loss=round(float(h.train_loss.iloc[-1]), 4), lr_final=round(float(h.lr_factor.iloc[-1]), 4), prefix_cache=t['prefix_cache_sha256'][:12],
                   precision=c['precision'], device=c['device'], batch=c['batch'], script_sha_at_train=c['script_sha256'] == fa['script_sha256']['dell_submit_v1_native.py']))
res['training'] = tr; res['shared_prefix_cache'] = len({x['prefix_cache'] for x in tr}) == 1
# approved manifest == conservative clean v1
man = pd.read_csv(W/'outputs/manifests/data_manifest_v1.csv'); res['manifest_v1_ok'] = sha(W/'outputs/manifests/data_manifest_v1.csv') == fa['manifest_sha256'] and sha(W/'outputs/splits/split_v1.csv') == fa['split_sha256']
c = man[~man.grey & ~man.blank & (man.overlay_decision == 'clean')][['id', 'label', 'fold', 'group']].sort_values('id').reset_index(drop=True)
res['final_train_equals_clean_v1'] = pd.read_csv(I/'final_train.csv').equals(c); res['final_train_rows'] = len(c)
# submission structure (no content statistics printed)
t = pd.read_csv(W/'data/sample_submission.csv'); s = pd.read_csv(I/'validated_candidate/submission.csv')
res['submission'] = dict(columns_ok=list(s.columns) == ['id', 'label'], rows=len(s), ids_in_template_order=s.id.equals(t.id), unique_ids=s.id.is_unique,
                         integer_labels=pd.api.types.is_integer_dtype(s.label), labels_in_0_9=bool(s.label.between(0, 9).all()), template_sha_ok=sha(W/'data/sample_submission.csv') == fa['test_template_sha256'])
p = pd.read_csv(I/'validated_candidate/probabilities.csv'); q = pd.read_csv(I/'test_dell/probabilities.csv')
P = p[PC].to_numpy(float); Q = q.set_index('id').loc[p.id, PC].to_numpy(float)
z = np.load(I/'test_dell/per_seed_probabilities.npz', allow_pickle=False)
res['probabilities'] = dict(class_columns_ok=[k for k in p if k.startswith('p') and k[1:].isdigit()] == PC, finite=bool(np.isfinite(P).all()), nonnegative=bool((P >= 0).all()),
                            max_row_sum_error=float(np.abs(P.sum(1) - 1).max()), ids_in_template_order=p.id.equals(t.id), argmax_equals_submission=bool((P.argmax(1) == s.label.to_numpy()).all()),
                            pred_column_equals_argmax=bool((p.pred.to_numpy() == P.argmax(1)).all()) if 'pred' in p else None,
                            merged_equals_dell_member_maxabs=float(np.abs(P - Q).max()),
                            per_seed_shape=list(z['probabilities'].shape), per_seed_seeds=z['seeds'].tolist(), per_seed_mean_vs_merged_maxabs=float(np.abs(z['probabilities'].mean(0) - P).max()),
                            per_seed_ids_template_order=bool((z['ids'] == t.id.to_numpy(str)).all()))
v = json.loads((I/'submission_validation.json').read_text()); res['validator_report'] = dict(valid=v['valid'], rows=v['rows'], sha_ok=v['sha256'] == sha(I/'validated_candidate/submission.csv'), uploaded=v['uploaded'])
print(json.dumps(res, indent=1, default=str))
