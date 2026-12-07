"""Fixed, matched comparisons against archived strict development members."""
import sys

import numpy as np
import pandas as pd

from contracts import (COLS, CONDITIONS, CONTROLS, PC, ROBUST, W11, W12, hashlist, require, verify, write)

sys.path.insert(0, str(W11 / 'src'))
import w11common as C


def aligned(path, manifest):
    frame = pd.read_csv(path, nrows=0)
    require([name for name in frame if name.startswith('p') and name[1:].isdigit()] == PC,
            f'class order mismatch: {path}')
    return C.load_probs(path, manifest, 'group')


def comparisons(candidate, paths, manifest, destination, control_paths=None, extra_control_paths=None):
    """Use the same predetermined slot, .5 HP6 + .25 ResN2 + .25 candidate."""
    destination.mkdir(parents=True, exist_ok=True)
    folds = sorted(paths)
    m = manifest[manifest.fold.isin(folds)].reset_index(drop=True)
    archive = hashlist(W12 / 'SHA256SUMS')
    base = {}
    cache = {}
    sufficient = set.intersection(*(set(p.stem for p in path.glob('*.csv')) for path in paths.values()))
    conditions = [cond for cond in CONDITIONS if cond in sufficient]
    conditions.extend(sorted(sufficient - set(CONDITIONS) - {'training_membership', 'evaluation_membership', 'corrections'}))

    def archived(name):
        relative = f'oof/{name}.csv'
        path = W12 / relative
        verify(path, archive[relative])
        return aligned(path, manifest)

    def collect(mapping, cond):
        pieces = []
        for fold in folds:
            subset = m[m.fold == fold]
            p = aligned(mapping[fold] / f'{cond}.csv', subset)
            pieces.append(pd.DataFrame(p, index=subset.id, columns=PC))
        return pd.concat(pieces).loc[m.id].to_numpy()

    for cond in conditions:
        pred = collect(paths, cond)
        C.save_probs(destination / f'{cond}.csv', m, pred)
        clean = cond == 'clean_d4'
        key = '' if clean else f'__{cond}'
        if clean or cond in ROBUST or cond == 'blur_1.5':
            hp = archived(f'HP6{key}')
            res = archived(f'ResN2{key}')
            d2 = archived(f'D2{key}__1234')
            idx = manifest.fold.isin(folds).to_numpy()
            hp, res, d2 = hp[idx], res[idx], d2[idx]
            cache[cond] = (.5 * hp + .25 * res + .25 * pred, .5 * hp + .25 * res + .25 * d2)
            base[cond] = d2
        elif control_paths and all((control_paths[f] / f'{cond}.csv').is_file() for f in folds):
            base[cond] = collect(control_paths, cond)
        elif extra_control_paths and all((extra_control_paths[f] / f'{cond}.csv').is_file() for f in folds):
            base[cond] = collect(extra_control_paths, cond)
        elif cond == 'identity':
            by_fold = {f: W12 / 'runs' / f'D2_fold{f}' for f in folds}
            for p in by_fold.values():
                q = p / 'identity.csv'
                verify(q, archive[str(q.relative_to(W12))])
            base[cond] = collect(by_fold, cond)
        if control_paths and cond in CONDITIONS and all((control_paths[f] / f'{cond}.csv').is_file() for f in folds):
            base[cond] = collect(control_paths, cond)
        cache.setdefault(cond, (None, None))
        cache[cond] += (pred,)

    def stats(selection, artifacts=False, include_per_fold=False):
        y = m.label.to_numpy()[selection]
        part = m.iloc[np.flatnonzero(selection)]
        boot = C.FamilyBootstrap(part.group.to_numpy(), seed=20261128)
        detailed = {}
        for cond, (blend, ref, pred) in cache.items():
            p = pred[selection]
            entry = {'candidate': C.metrics(p, y)}
            if cond in base:
                b = base[cond][selection]
                entry['control'] = C.metrics(b, y)
                entry['candidate_minus_control'] = boot.paired_delta(y, p.argmax(1), b.argmax(1))
            if ref is not None:
                q, r = blend[selection], ref[selection]
                entry['ensemble'] = C.metrics(q, y)
                entry['R'] = C.metrics(r, y)
                entry['ensemble_minus_R'] = boot.paired_delta(y, q.argmax(1), r.argmax(1))
                before, after = r.argmax(1), q.argmax(1)
                changed = (before == y) != (after == y)
                entry['rescues'] = int(((before != y) & (after == y)).sum())
                entry['breaks'] = int(((before == y) & (after != y)).sum())
                if artifacts:
                    frame = part[COLS].copy()
                    frame = frame.assign(before=before, after=after, rescued=after == y)
                    frame[changed].to_csv(destination / f'{cond}_rescues_breaks.csv', index=False)
                    C.save_probs(destination / f'{cond}_ensemble.csv', part, q)
            detailed[cond] = entry
        result = decide(candidate, detailed)
        result['conditions'] = detailed
        return result

    selections = {'pool': np.ones(len(m), dtype=bool)}
    selections.update({str(f): m.fold.to_numpy() == f for f in folds})
    if folds == [1, 2, 3, 4]:
        selections['independent'] = m.fold.to_numpy() != 4
    report = {name: stats(mask, name == 'pool') for name, mask in selections.items()}
    if 'independent' in report:
        # Require the same criterion as the screen and the pooled result, positive
        # independent aggregate evidence, and positive effects in >=2 of 3 folds.
        report['confirmed_by'] = [
            gate for gate in report['4']['passed'] if gate in report['pool']['passed']
            and report['independent']['effects'][gate] > 0
            and report['independent']['safety'][gate]
            and sum(report[str(f)]['effects'][gate] > 0 for f in (1, 2, 3)) >= 2
        ]
    write(destination / 'comparison.json', json_clean(report))
    return report


def decide(candidate, details):
    clean = details['clean_d4']
    q, r = clean['ensemble'], clean['R']
    blend = q['weighted_f1'] - r['weighted_f1']
    macro = q['macro_f1'] - r['macro_f1']
    matched = candidate in CONTROLS
    standalone = clean['candidate_minus_control']['delta'] if matched else 0.
    baseline = 'control' if matched else 'R'
    result_key = 'candidate' if matched else 'ensemble'
    robust = float(np.mean([details[c][result_key]['weighted_f1'] - details[c][baseline]['weighted_f1']
                            for c in ROBUST]))
    clean_delta = clean[result_key]['weighted_f1'] - clean[baseline]['weighted_f1']
    count = r['targeted_confusions']['total']
    targeted = (count - q['targeted_confusions']['total']) / count if count else 0.
    effects = dict(ensemble=blend, standalone=standalone, robustness=robust, morphology=targeted)
    safety = dict(ensemble=True, standalone=matched, robustness=clean_delta >= -.005 - 1e-12,
                  morphology=blend >= -.002 - 1e-12 and macro >= -.005 - 1e-12)
    thresholds = dict(ensemble=.003, standalone=.010, robustness=.015, morphology=.10)
    return dict(effects=effects, safety=safety, macro_delta=macro, robustness_clean_delta=clean_delta,
                passed=[k for k in thresholds if safety[k] and effects[k] >= thresholds[k] - 1e-12])


def json_clean(value):
    if isinstance(value, dict):
        return {k: json_clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_clean(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
