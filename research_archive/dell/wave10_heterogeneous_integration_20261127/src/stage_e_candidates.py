"""Stage E: fixed HP6/X58 competition candidates S1-S3 from already-approved final probability matrices.

No training, no inference, no tuning, no upload. Weights fixed in the task specification before any test-side computation.
Usage: python stage_e_candidates.py            (build into competition_candidates/)
       python stage_e_candidates.py --verify   (rebuild in memory and compare byte-for-byte with saved files)
"""
import sys, json, argparse, io
from decimal import Decimal, getcontext
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from w10common import *

SAMPLE = ROOT / 'data/sample_submission.csv'; SAMPLE_SHA = '417de953194f8497793abf5952baac3ed0ac832570979b41af6a3a026a65a73d'
INPUTS = {
    'HP6': (HP6SUB / 'inference/probabilities.csv', '50ca05992c117a921eb18cb54835b896307e662df8e13df5e3688e0cd8956dd7'),
    'X58_S42': (X58SUB / 'validated_candidate/seed42/probabilities.csv', '692933eccfc8da9b2d6ace25f0c6ab1866fa750e0a3be9b64178cd950b57977b'),
    'X58_S43': (X58SUB / 'validated_candidate/seed43/probabilities.csv', '4ad2325bf1456cb12db8587903cb3a55dfd2bcbb99cc75779f4b64d9e9f051b1'),
}
CANDS = {'S1': {'HP6': .5, 'X58_S42': .5}, 'S2': {'HP6': .5, 'X58_S43': .5}, 'S3': {'HP6': .5, 'X58_S42': .25, 'X58_S43': .25}}


def verify_inputs():
    rep = {}
    assert sha(SAMPLE) == SAMPLE_SHA
    tm = json.loads((HP6SUB / 'transfer_manifest.json').read_text())
    bad = [k for k, v in tm.items() if sha(HP6SUB / k) != v]
    rep['hp6_transfer_manifest'] = dict(files=len(tm), verified=len(tm) - len(bad), mismatches=bad)
    assert not bad and len(tm) == 43
    prov = json.loads((RUNS / 'hp/heterogeneous_submission_v3/provenance.json').read_text())['source_members']
    for k, s in [('X58_S42', 'x58_seed42'), ('X58_S43', 'x58_seed43')]:
        assert prov[s]['probabilities_sha256'] == INPUTS[k][1], 'X58 file differs from the 0.8282 predecessor input'
    rep['x58_matches_public_best_predecessor_inputs'] = True
    for k, (p, h) in INPUTS.items():
        assert sha(p) == h, f'hash {k}'
    # HP6 delivered submission must be argmax of HP6 probabilities
    hp = pd.read_csv(INPUTS['HP6'][0]); hs = pd.read_csv(HP6SUB / 'validated_candidate/submission.csv')
    assert (hp.id == hs.id).all() and (hp[PC].to_numpy().argmax(1) == hs.label.to_numpy()).all()
    rep['hp6_submission_is_argmax_of_hp6_probabilities'] = True
    return rep


def load(sample):
    P = {}
    for k, (p, _) in INPUTS.items():
        d = pd.read_csv(p, dtype={'id': str})
        assert list(d.columns) == ['id'] + PC and d.id.is_unique and len(d) == 14736
        assert set(d.id) == set(sample.id)
        a = d.set_index('id').loc[sample.id][PC].to_numpy(np.float64)
        assert np.isfinite(a).all() and (a >= 0).all() and np.abs(a.sum(1) - 1).max() < 1e-4
        P[k] = a / a.sum(1, keepdims=True)
    return P


def build(name, w, P, sample):
    p = sum(wt * P[k] for k, wt in w.items()); p = p / p.sum(1, keepdims=True)
    prob = pd.DataFrame(p, columns=PC); prob.insert(0, 'id', sample.id.to_numpy())
    sub = pd.DataFrame({'id': sample.id.to_numpy(), 'label': p.argmax(1).astype(int)})
    return prob, sub


def to_bytes(df, fmt=None):
    b = io.StringIO(); df.to_csv(b, index=False, float_format=fmt); return b.getvalue().encode()


def validate(prob, sub, sample, w, P):
    v = {}
    v['rows'] = len(sub); v['unique_ids'] = int(sub.id.nunique())
    v['exact_sample_order'] = bool((sub.id.to_numpy() == sample.id.to_numpy()).all())
    v['schema'] = list(sub.columns); v['label_range_ok'] = bool(sub.label.between(0, 9).all())
    a = prob[PC].to_numpy()
    v['finite'] = bool(np.isfinite(a).all()); v['nonnegative'] = bool((a >= 0).all())
    v['max_row_sum_error'] = float(np.abs(a.sum(1) - 1).max())
    v['labels_match_argmax'] = bool((a.argmax(1) == sub.label.to_numpy()).all())
    # independent Decimal recomputation on a deterministic 500-row subset + full float64 argmax check
    getcontext().prec = 40
    idx = np.random.default_rng(0).choice(len(sub), 500, replace=False); mx = 0
    for i in idx:
        dec = [sum(Decimal(str(wt)) * Decimal(repr(float(P[k][i, c]))) for k, wt in w.items()) for c in range(10)]
        s = sum(dec); mx = max(mx, max(abs(float(d / s) - a[i, c]) for c, d in enumerate(dec)))
    v['decimal_subset_max_abs_delta'] = mx
    v['class_distribution'] = sub.label.value_counts().sort_index().to_dict()
    v['agreement_with_hp6_argmax'] = float((sub.label.to_numpy() == P['HP6'].argmax(1)).mean())
    v['valid'] = all([v['rows'] == 14736, v['unique_ids'] == 14736, v['exact_sample_order'], v['schema'] == ['id', 'label'], v['finite'],
                      v['nonnegative'], v['max_row_sum_error'] < 1e-6, v['labels_match_argmax'], mx < 1e-9, v['label_range_ok']])
    v['uploaded'] = False
    return v


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--verify', action='store_true'); a = ap.parse_args()
    inrep = verify_inputs()
    sample = pd.read_csv(SAMPLE, dtype={'id': str}); assert sample.id.is_unique and len(sample) == 14736
    P = load(sample); out = W / 'competition_candidates'
    summary = {}
    for name, w in CANDS.items():
        prob, sub = build(name, w, P, sample); d = out / name
        pb, sb = to_bytes(prob, '%.10g'), to_bytes(sub)
        if a.verify:
            assert (d / 'probabilities.csv').read_bytes() == pb and (d / 'submission.csv').read_bytes() == sb, f'{name} not reproduced'
            print(name, 'reproduced byte-for-byte'); continue
        assert not (d / 'submission.csv').exists(), f'{name} exists; refusing to overwrite'
        d.mkdir(parents=True)
        (d / 'probabilities.csv').write_bytes(pb); (d / 'submission.csv').write_bytes(sb)
        rp = pd.read_csv(d / 'probabilities.csv'); rs = pd.read_csv(d / 'submission.csv')
        v = validate(rp, rs, sample, w, P); assert v['valid'], v
        dump(d / 'ensemble_config.json', dict(candidate=name, formula=' + '.join(f'{wt:.2f}*p_{k}' for k, wt in w.items()), weights=w,
                                              aggregation='weighted arithmetic mean of class-probability vectors, renormalised; argmax label',
                                              class_order=list(range(10)), fixed_before_test_computation=True, source='Wave 10 task specification, Stage E',
                                              tuned_on_leaderboard=False))
        dump(d / 'input_manifest.json', {k: dict(path=str(INPUTS[k][0]), sha256=INPUTS[k][1]) for k in w} | dict(sample_submission=dict(path=str(SAMPLE), sha256=SAMPLE_SHA)))
        dump(d / 'validation_report.json', v)
        (d / 'reproduce.md').write_text(f'From the repository root:\n\n```bash\nuv run --locked --no-sync python {(W / "src/stage_e_candidates.py").relative_to(ROOT)} --verify\n```\n\nRebuilds {name} in memory from the hashed inputs and checks byte-for-byte equality with the saved CSVs.\n')
        files = ['submission.csv', 'probabilities.csv', 'ensemble_config.json', 'input_manifest.json', 'validation_report.json', 'reproduce.md']
        (d / 'SHA256SUMS').write_text(''.join(f'{sha(d / f)}  {f}\n' for f in files))
        summary[name] = dict(path=str(d / 'submission.csv'), submission_sha256=sha(d / 'submission.csv'), validation=v)
        print(name, 'valid', v['valid'], 'agree_HP6', round(v['agreement_with_hp6_argmax'], 4))
    if not a.verify:
        # pairwise agreement between candidates on unlabeled test rows (descriptive only, not correctness)
        labs = {n: pd.read_csv(out / n / 'submission.csv').label.to_numpy() for n in CANDS}
        labs['HP6'] = P['HP6'].argmax(1)
        agree = {f'{x}|{y}': float((labs[x] == labs[y]).mean()) for i, x in enumerate(labs) for y in list(labs)[i + 1:]}
        dump(out / 'candidates_summary.json', dict(inputs=inrep, candidates=summary, test_label_agreement=agree,
                                                   note='Agreement on unlabeled test rows is descriptive only; it is not a correctness measure.'))


if __name__ == '__main__':
    main()
