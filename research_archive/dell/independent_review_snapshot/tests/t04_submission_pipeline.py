"""T04 - submission validator / probability checks / central merger with FABRICATED data only.

No test images are read and no real predictions are produced. Only the official sample_submission IDs
(template) and the development manifest are used. Everything is written under the given scratch dir.
  * validate(): accepts a well-formed file; rejects reorder, duplicates, missing row, label 10,
    float labels, NaN label, extra column, argmax mismatch.
  * checked_probs(): rejects unnormalised, negative, NaN, permuted class columns, missing class column,
    duplicated id, partial rows; accepts row-shuffled input and realigns it.
  * final_inference.py --scope development: two fabricated members with weights 0.7/0.3; verifies the
    weighted sum, argmax, and metrics; rejects partial member, wrong scope, mismatched member names,
    tampered probabilities (hash), and weights not summing to 1.
Usage: python t04_submission_pipeline.py <worktree-root> <scratch-dir>
"""
import sys, json, subprocess, shutil
from pathlib import Path
import numpy as np, pandas as pd
R, S = Path(sys.argv[1]), Path(sys.argv[2]); S.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(R/'src'))
from dell_wave4_contract import template, checked_probs, clean, sha, PC
from submission_validation import validate
from sklearn.metrics import f1_score
rng = np.random.default_rng(0); res = {}
def expect_reject(name, fn):
    try: fn(); res[name] = 'ACCEPTED (BAD)'
    except Exception as e: res[name] = f'rejected: {type(e).__name__}: {str(e)[:70]}'
t = template()
P = rng.dirichlet(np.ones(10), len(t)); probs = t[['id']].copy(); probs[PC] = P
pp = S/'probs.csv'; probs.to_csv(pp, index=False)
sub = pd.DataFrame(dict(id=t.id, label=P.argmax(1))); sp = S/'sub.csv'; sub.to_csv(sp, index=False)
res['valid_file_accepted'] = validate(sp, pp)['valid']
def bad(name, frame, with_probs=True):
    p = S/f'{name}.csv'; frame.to_csv(p, index=False); expect_reject('validate_' + name, lambda: validate(p, pp if with_probs else None))
bad('reordered', sub.iloc[::-1])
bad('duplicate_id', pd.concat([sub.iloc[:-1], sub.iloc[:1]]))
bad('missing_row', sub.iloc[:-1])
b = sub.copy(); b.loc[0, 'label'] = 10; bad('label_10', b, False)
b = sub.copy(); b['label'] = b.label.astype(float); bad('float_labels', b, False)
b = sub.copy().astype({'label': 'float'}); b.loc[0, 'label'] = np.nan; bad('nan_label', b, False)
b = sub.copy(); b['extra'] = 0; bad('extra_column', b, False)
b = sub.copy(); b.loc[0, 'label'] = (b.loc[0, 'label'] + 1) % 10; bad('argmax_mismatch', b, True)
# checked_probs
def badp(name, frame):
    p = S/f'p_{name}.csv'; frame.to_csv(p, index=False); expect_reject('probs_' + name, lambda: checked_probs(p, t.id))
f = probs.copy(); f.loc[0, 'p0'] += .01; badp('unnormalised', f)
f = probs.copy(); f.loc[0, 'p0'] = -f.loc[0, 'p0']; f.loc[0, 'p1'] += 2 * probs.loc[0, 'p0']; badp('negative', f)
f = probs.copy(); f.loc[0, 'p0'] = np.nan; badp('nan', f)
f = probs[['id'] + PC[::-1]]; badp('permuted_class_columns', f)
f = probs.drop(columns='p9'); badp('missing_class', f)
f = pd.concat([probs.iloc[:-1], probs.iloc[:1]]); badp('duplicate_id', f)
badp('partial_rows', probs.iloc[:-5])
f = probs.sample(frac=1, random_state=1); p = S/'p_shuffled.csv'; f.to_csv(p, index=False)
res['probs_row_shuffled_realigned'] = bool(np.allclose(checked_probs(p, t.id), P))
# tolerance probe: what drift is tolerated
f = probs.copy(); f.loc[0, 'p0'] += 9e-6; p = S/'p_tol.csv'; f.to_csv(p, index=False)
try: checked_probs(p, t.id); res['probs_sum_drift_9e-6_accepted'] = True
except Exception: res['probs_sum_drift_9e-6_accepted'] = False
# central merger in development scope with fabricated members
d = clean().query('fold != 0').reset_index(drop=True)
A = rng.dirichlet(np.ones(10) * .5, len(d)); B = rng.dirichlet(np.ones(10) * .5, len(d))
def member(name, Q, scope='development', rows=None, shuffle=False):
    fr = d[['id', 'label', 'fold', 'group']].copy(); fr[PC] = Q
    if rows is not None: fr = fr.iloc[:rows]
    if shuffle: fr = fr.sample(frac=1, random_state=3)
    c = S/f'm_{name}.csv'; fr.to_csv(c, index=False)
    j = S/f'm_{name}.json'; j.write_text(json.dumps(dict(scope=scope, probabilities_sha256=sha(c))))
    return [name, str(c), str(j)]
cfg = S/'cfg.json'; cfg.write_text(json.dumps(dict(weights=dict(a=.7, b=.3))))
def run(members, out, config=cfg):
    o = S/out; shutil.rmtree(o, ignore_errors=True)
    cmd = [sys.executable, str(R/'src/final_inference.py'), '--scope', 'development', '--config', str(config), '--output', str(o)]
    for mm in members: cmd += ['--member'] + mm
    return subprocess.run(cmd, capture_output=True, text=True, cwd=R/'src'), o
r, o = run([member('a', A, shuffle=True), member('b', B)], 'merge_ok')
res['merge_ok_returncode'] = r.returncode
if r.returncode == 0:
    q = pd.read_csv(o/'probabilities.csv'); E = .7 * A + .3 * B
    res['merge_weighted_sum_maxdiff'] = float(np.abs(q[PC].to_numpy() - E).max())
    res['merge_ids_order_is_manifest_order'] = bool((q.id.values == d.id.values).all())
    res['merge_pred_is_argmax'] = bool((q.pred.values == E.argmax(1)).all())
    pv = json.loads((o/'provenance.json').read_text())
    res['merge_weighted_f1_matches_sklearn'] = bool(np.isclose(pv['weighted_f1'], f1_score(d.label, E.argmax(1), average='weighted')))
else: res['merge_ok_stderr'] = r.stderr[-400:]
def neg(name, members, config=cfg):
    r, _ = run(members, 'neg_' + name, config); res['merge_' + name] = 'rejected' if r.returncode else 'ACCEPTED (BAD)'
neg('partial_member', [member('a', A, rows=2000), member('b', B)])
neg('wrong_scope', [member('a', A, scope='test'), member('b', B)])
neg('missing_member', [member('a', A)])
neg('name_mismatch', [member('a', A), member('c', B)])
mm = member('a', A); fr = pd.read_csv(mm[1]); fr.loc[0, 'p0'], fr.loc[0, 'p1'] = fr.loc[0, 'p1'], fr.loc[0, 'p0']; fr.to_csv(mm[1], index=False)
neg('tampered_after_hash', [mm, member('b', B)])
c2 = S/'cfg_bad.json'; c2.write_text(json.dumps(dict(weights=dict(a=.7, b=.4)))); neg('weights_not_summing_to_1', [member('a', A), member('b', B)], c2)
fr = d[['id', 'label', 'fold', 'group']].copy(); fr[PC] = A; fr.loc[0, 'label'] = (fr.loc[0, 'label'] + 1) % 10
c = S/'m_lab.csv'; fr.to_csv(c, index=False); j = S/'m_lab.json'; j.write_text(json.dumps(dict(scope='development', probabilities_sha256=sha(c))))
neg('label_metadata_mismatch', [['a', str(c), str(j)], member('b', B)])
print(json.dumps(res, indent=1))
