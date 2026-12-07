"""Wave 8 analysis: frozen gates, fixed HP6 blends, complementarity, calibration, class-0 trajectories.
Usage: analyze.py screen            (fold 4, all available arms)
       analyze.py confirm <arms>     (folds 1-3 gate + pooled 1-4 heterogeneous evaluation), e.g. confirm C,B
Reads saved probability CSVs only (no models)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from w8_common import *  # noqa
from sklearn.metrics import roc_auc_score, average_precision_score
G = PROT['screen_gate_vs_A']; NSTAR = (j(O / 'metrics/normdiag/normdiag.json')['selection']['selected'] if (O / 'metrics/normdiag/normdiag.json').exists() else None)
RUN = {'A': ('shared_c4', 'N0'), 'B': ('shared_c4', NSTAR), 'C': ('resgc4', 'N0'), 'D': ('resgc4', NSTAR), 'E': ('resgc4_max', NSTAR)}  # E' (addendum 2): anti-aliasing ablation in the N2 context


def mdir(arm, f):
    if arm == 'w4A':
        return O / 'metrics' / f'w4A_N0_fold{f}'
    if arm.endswith('_N1inf') or arm.endswith('_N2inf'):
        base, inf = arm.split('_')[0], arm.split('_')[1][:2]; a_, n_ = RUN[base]
        d = O / 'metrics' / f'{a_}_{n_}_seed43_fold{f}__INFERENCE_ONLY_{inf}'
        if base == 'A' and not d.exists():
            d = O / 'metrics' / f'w4A_N0_fold{f}__INFERENCE_ONLY_{inf}'
        return d
    a_, n_ = RUN[arm]; d = O / 'metrics' / f'{a_}_{n_}_seed43_fold{f}'
    if arm == 'A' and not d.exists() and f != 4 and REPRO_OK:
        d = O / 'metrics' / f'w4A_N0_fold{f}'   # archived matched control (reproduction check passed)
    return d


def get(arm, f, cond):
    _, va = members(f)
    if arm == 'HP6':
        assert cond == 'identity'; return w6.hp(f)
    if arm == 'mild':
        assert cond == 'identity'; p = (W5 / 'metrics/mild_seed43_fold4' if f == 4 else W6 / 'replication/metrics' / f'mild_seed43_fold{f}') / 'identity.csv'
        return wc.check_probs(pd.read_csv(p), va)
    p = mdir(arm, f) / f'{cond}.csv'
    return wc.check_probs(pd.read_csv(p), va) if p.exists() else None


def prof(a, p):
    m = metric(a, p); y = a.label.to_numpy(); s = (y == 0) | (y == 7); lp = np.log(np.maximum(p, 1e-12))
    m.update(auroc_0v7=float(roc_auc_score(y[s] == 0, p[s, 0] - p[s, 7])), ap_0v7=float(average_precision_score(y[s] == 0, p[s, 0] - p[s, 7])),
             logmargin_0m7_true0=float((lp[y == 0, 0] - lp[y == 0, 7]).mean()), logmargin_7m0_true7=float((lp[y == 7, 7] - lp[y == 7, 0]).mean()),
             predicted_frequency=np.bincount(p.argmax(1), minlength=10).tolist())
    for k in ('calibration_bins', 'normalized_confusion'):
        m.pop(k, None)
    return m


def comp(a, p, q):
    """Complementarity of q relative to reference p (error indicators)."""
    y = a.label.to_numpy(); ep = p.argmax(1) != y; eq = q.argmax(1) != y
    return dict(error_correlation=float(np.corrcoef(ep, eq)[0, 1]), double_fault=float((ep & eq).mean()), rescued=int((ep & ~eq).sum()), harmed=int((~ep & eq).sum()),
                agreement=float((p.argmax(1) == q.argmax(1)).mean()), prob_corr_true=float(np.corrcoef(p[np.arange(len(y)), y], q[np.arange(len(y)), y])[0, 1]))


def gate(res, arm, hpd):
    b, c = res['A']['identity'], res[arm]['identity']; s = np.array(b['support']); cd = np.array(c['per_class_f1']) - np.array(b['per_class_f1']); g = G['safety']
    ms = 15 if len(FOLDS) == 1 else 30
    ch = dict(clean=c['weighted_f1'] - b['weighted_f1'] >= -g['clean_drop'], macro=c['macro_f1'] - b['macro_f1'] >= -g['macro_drop'],
              class0_f1=cd[0] >= -g['class0_f1_drop'], class0_recall=c['recall'][0] - b['recall'][0] >= -g['class0_recall_drop'],
              minority=bool(np.all(cd[(s >= ms) & (np.arange(10) != 0)] >= -g['other_class_f1_drop'])), nll=c['nll'] - b['nll'] <= g['nll_increase'],
              ece=c['ece15'] - b['ece15'] <= g['ece_increase'], hp6_blend=hpd >= -g['hp6_equal_blend_drop'])
    bl = res[arm]['blur_0.7']['weighted_f1'] - res['A']['blur_0.7']['weighted_f1']; sk = res[arm]['skyblur_0.7']['weighted_f1'] - res['A']['skyblur_0.7']['weighted_f1']
    if arm in ('B', 'D'):
        ch['benefit_norm_blur07'] = bl >= .02; ch['benefit_norm_skyblur07'] = sk >= .01
    if arm in ('C', 'E'):
        ch['benefit_arch'] = (c['weighted_f1'] - b['weighted_f1'] >= 0) or (hpd >= .002)
    out = dict(passed=all(ch.values()), checks={k: bool(v) for k, v in ch.items()}, clean_delta=c['weighted_f1'] - b['weighted_f1'], macro_delta=c['macro_f1'] - b['macro_f1'],
               class0_f1_delta=float(cd[0]), class0_recall_delta=c['recall'][0] - b['recall'][0], blur07_delta=bl, skyblur07_delta=sk, hp6_blend_delta=hpd,
               nll_delta=c['nll'] - b['nll'], ece_delta=c['ece15'] - b['ece15'])
    if len(FOLDS) > 1:
        fd = {str(f): res[arm]['identity']['per_fold'][str(f)]['weighted_f1'] - res['A']['identity']['per_fold'][str(f)]['weighted_f1'] for f in FOLDS}
        out['fold_clean_deltas'] = fd; out['checks']['fold_guard'] = min(fd.values()) >= -.03; out['passed'] = all(out['checks'].values())
    return out


def trajectories(arm, f):
    a_, n_ = RUN[arm] if arm in RUN else (None, None); d = mdir(arm, f); rd = O / 'runs' / f'{a_}_{n_}_seed43_fold{f}'
    if not (d / 'snap20_identity.csv').exists():
        return None
    _, va = members(f); y = va.label.to_numpy(); t = {}
    P_ = {ep: {c: wc.check_probs(pd.read_csv(d / f'snap{ep}_{c}.csv'), va) for c in SNAP_BENCH} for ep in (20, 40, 60, 80)}
    for ep in P_:
        t[ep] = {c: {k: v for k, v in prof(va, P_[ep][c]).items() if k in ('weighted_f1', 'macro_f1', 'auroc_0v7', 'ap_0v7', 'logmargin_0m7_true0', 'predicted_class0', 'nll', 'ece15')} | dict(class0_f1=prof(va, P_[ep][c])['per_class_f1'][0], class0_recall=prof(va, P_[ep][c])['recall'][0], class0_to7=int(((y == 0) & (P_[ep][c].argmax(1) == 7)).sum())) for c in SNAP_BENCH}
    pr = {ep: P_[ep]['identity'].argmax(1) for ep in P_}; z = y == 0
    sw = {f'{e1}->{e2}': dict(true0_0to7=int((z & (pr[e1] == 0) & (pr[e2] == 7)).sum()), true0_7to0=int((z & (pr[e1] == 7) & (pr[e2] == 0)).sum()),
                              true0_0toother=int((z & (pr[e1] == 0) & (pr[e2] != 0)).sum()), true7_7to0=int(((y == 7) & (pr[e1] == 7) & (pr[e2] == 0)).sum()))
          for e1, e2 in ((20, 40), (40, 60), (60, 80), (40, 80))}
    i40, i80 = t[40]['identity'], t[80]['identity']
    drift = dict(true0_0at40_7at80=sw['40->80']['true0_0to7'], recall40=i40['class0_recall'], recall80=i80['class0_recall'], margin40=i40['logmargin_0m7_true0'], margin80=i80['logmargin_0m7_true0'],
                 auroc40=i40['auroc_0v7'], auroc80=i80['auroc_0v7'])
    drift['reproduced'] = bool(drift['true0_0at40_7at80'] >= 3 and drift['recall80'] < drift['recall40'] and drift['margin80'] < drift['margin40'] and drift['auroc80'] >= drift['auroc40'] - .02)
    hist = j(rd / 'history.json') if (rd / 'history.json').exists() else []
    dense = [{k: h[k] for k in ('epoch', 'weighted_f1', 'class0_f1', 'class0_recall', 'pred0', 'true0_to7', 'auroc_0v7', 'logmargin_0m7_true0', 'class7_f1', 'train_loss')} for h in hist]
    return dict(snapshots=t, switches=sw, drift=drift, dense_history=dense)


def main(mode, arms_arg=None):
    global FOLDS, REPRO_OK
    rep = O / 'metrics/reproduction_check.json'; REPRO_OK = j(rep)['accepted'] if rep.exists() else False
    if mode == 'screen':
        FOLDS = [4]; tag = 'screen_fold4'
        arms = [x for x in ['A', 'B', 'C', 'D', 'E', 'A_N1inf', 'C_N1inf', 'A_N2inf', 'w4A'] if get(x, 4, 'identity') is not None]
    else:
        FOLDS = [1, 2, 3]; tag = f'confirmation_folds123_{arms_arg.replace(",", "")}'; arms = ['A'] + arms_arg.split(',') + [x for x in ['A_N1inf', 'C_N1inf'] if all(get(x, f, 'identity') is not None for f in (1, 2, 3, 4))]
    out = O / 'metrics' / tag; out.mkdir(parents=True, exist_ok=True)
    folds_all = FOLDS if mode == 'screen' else [1, 2, 3, 4]
    res = {}; probs = {}
    for fs, key in ([(FOLDS, 'gate_folds')] + ([] if mode == 'screen' else [([1, 2, 3, 4], 'pooled_1234')])):
        a = pd.concat([members(f)[1][C] for f in fs], ignore_index=True); R = {}; PP = {}
        for arm in arms:
            conds = [c for c in BENCH if all(get(arm, f, c) is not None for f in fs)]
            for c in conds:
                p = np.concatenate([get(arm, f, c) for f in fs]); PP[c, arm] = p; z = prof(a, p)
                if len(fs) > 1:
                    z['per_fold'] = {str(f): {k: v for k, v in prof(a[a.fold.eq(f)].reset_index(drop=True), p[a.fold.eq(f).to_numpy()]).items() if k in ('weighted_f1', 'macro_f1', 'per_class_f1', 'auroc_0v7')} for f in fs}
                R.setdefault(arm, {})[c] = z
            if all(f'perm_{q}' in R[arm] for q in PERMS):
                R[arm]['perm_mean'] = float(np.mean([R[arm][f'perm_{q}']['weighted_f1'] for q in PERMS]))
        h = np.concatenate([get('HP6', f, 'identity') for f in fs]); mi = np.concatenate([get('mild', f, 'identity') for f in fs]); A_ = PP['identity', 'A']
        blends = {'HP6': h, 'HP6+A': .5 * h + .5 * A_, 'HP6_60+A_20+mild_20': .6 * h + .2 * A_ + .2 * mi}
        for arm in arms:
            if arm in ('A', 'w4A'):
                continue
            x = PP['identity', arm]; blends.update({f'HP6+{arm}': .5 * h + .5 * x, f'HP6_50+A_25+{arm}_25': .5 * h + .25 * A_ + .25 * x,
                                                   f'HP6_60+A_20+{arm}_20': .6 * h + .2 * A_ + .2 * x, f'HP6_60+{arm}_20+mild_20': .6 * h + .2 * x + .2 * mi})
        BL = {}
        for n, p in blends.items():
            PP['identity', n] = p; BL[n] = {k: v for k, v in prof(a, p).items() if k in ('weighted_f1', 'macro_f1', 'per_class_f1', 'recall', 'auroc_0v7', 'nll', 'ece15', 'brier', 'predicted_class0')}
            q = a.copy(); q[PC] = p; q.to_csv(out / f'{key}_blend_{n.replace("+", "_")}.csv', index=False)
        CP = {arm: dict(vs_HP6=comp(a, h, PP['identity', arm]), vs_A=comp(a, A_, PP['identity', arm])) for arm in arms}
        bo, cl = wb.bootstrap(a, PP, with_classes=True)
        for arm in arms:
            for c in R[arm]:
                if c == 'perm_mean':
                    continue
                R[arm][c]['ci95'] = np.quantile(bo[c, arm], [.025, .975]).tolist()
                if (c, 'A') in bo and arm != 'A':
                    R[arm][c]['delta_vs_A_ci95'] = np.quantile(bo[c, arm] - bo[c, 'A'], [.025, .975]).tolist()
                    R[arm][c]['class0_delta_vs_A_ci95'] = np.quantile(cl[c, arm][:, 0] - cl[c, 'A'][:, 0], [.025, .975]).tolist()
        for n in BL:
            BL[n]['ci95'] = np.quantile(bo['identity', n], [.025, .975]).tolist()
            ref = 'HP6_60+A_20+mild_20' if ('mild' in n and n != 'HP6_60+A_20+mild_20') else 'HP6+A'
            if n not in ('HP6', 'HP6+A'):
                BL[n]['reference'] = ref; BL[n]['delta_vs_reference'] = BL[n]['weighted_f1'] - BL[ref]['weighted_f1']; BL[n]['delta_vs_reference_ci95'] = np.quantile(bo['identity', n] - bo['identity', ref], [.025, .975]).tolist()
        for arm in arms:  # save pooled OOF matrices
            for c in R[arm]:
                if c != 'perm_mean':
                    q = a.copy(); q[PC] = PP[c, arm]; q.to_csv(out / f'{key}_{arm}_{c}.csv', index=False)
        res[key] = dict(folds=fs, n=len(a), groups=int(a.safety_guard.nunique()), arms=R, blends=BL, complementarity=CP)
    g = res['gate_folds']; gates = {}
    for arm in arms:
        if arm in RUN and arm != 'A':
            gates[arm] = gate(g['arms'], arm, g['blends'][f'HP6+{arm}']['weighted_f1'] - g['blends']['HP6+A']['weighted_f1'])
    promo = {}
    if 'pooled_1234' in res:
        bl = res['pooled_1234']['blends']
        for arm in arms:
            if arm in RUN and arm != 'A':
                e = bl[f'HP6+{arm}']; t3 = max([f'HP6_50+A_25+{arm}_25', f'HP6_60+A_20+{arm}_20', f'HP6_60+{arm}_20+mild_20'], key=lambda n: bl[n]['weighted_f1'])
                ok_eq = e['weighted_f1'] >= PROT['heterogeneous_evaluation']['references']['HP6+X58_original_equal'] + .003 and e['per_class_f1'][0] >= bl['HP6+A']['per_class_f1'][0] - .03 and e['macro_f1'] >= bl['HP6+A']['macro_f1'] - .005
                r3 = bl[bl[t3]['reference']]; ok3 = bl[t3]['weighted_f1'] >= .825146 + .003 and bl[t3]['per_class_f1'][0] >= r3['per_class_f1'][0] - .03 and bl[t3]['macro_f1'] >= r3['macro_f1'] - .005
                promo[arm] = dict(equal_blend=e['weighted_f1'], best_fixed_3member=t3, best_fixed_3member_wf1=bl[t3]['weighted_f1'], promote=bool(ok_eq or ok3), equal_ok=bool(ok_eq), three_member_ok=bool(ok3),
                                  note='best 3-member chosen post hoc among 3 predeclared fixed blends; treat as exploratory')
    traj = {arm: {str(f): trajectories(arm, f) for f in folds_all if arm in RUN and trajectories(arm, f)} for arm in arms if arm in RUN}
    dump(out / 'analysis.json', dict(mode=mode, tag=tag, n_star=NSTAR, reproduction_accepted=REPRO_OK, results=res, gates=gates, promotion=promo, trajectories=traj,
                                     protocol_sha256=sha(O / 'configs/protocol.json'), scope='paired safety-group bootstrap conditional on fitted models; one training seed', utc=now()))
    rows = []
    for key, r in res.items():
        for arm, v in r['arms'].items():
            i = v['identity']; rows.append(dict(set=key, arm=arm, clean=i['weighted_f1'], macro=i['macro_f1'], c0_f1=i['per_class_f1'][0], c0_recall=i['recall'][0], auroc0v7=i['auroc_0v7'], ap0v7=i['ap_0v7'],
                                               nll=i['nll'], ece=i['ece15'], brier=i['brier'], **{c: v[c]['weighted_f1'] for c in ('blur_0.7', 'blur_1.0', 'blur_1.5', 'skyblur_0.7', 'galblur_0.7', 'mixture_A', 'noise_8') if c in v},
                                               perm_mean=v.get('perm_mean'), hp6_blend=r['blends'].get(f'HP6+{arm}', r['blends']['HP6+A'] if arm == 'A' else {}).get('weighted_f1'),
                                               err_corr_hp6=r['complementarity'][arm]['vs_HP6']['error_correlation']))
    pd.DataFrame(rows).to_csv(out / 'summary.csv', index=False)
    print('GATES', json.dumps(gates, indent=0, default=str)); print('PROMOTION', json.dumps(promo, default=str)); print(pd.DataFrame(rows).round(4).to_string())
    return gates


if __name__ == '__main__':
    main(*sys.argv[1:])
