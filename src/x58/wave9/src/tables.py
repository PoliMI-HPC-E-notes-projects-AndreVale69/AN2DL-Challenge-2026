"""Markdown tables + results.json + compute report from saved artifacts (no models, no recomputation of metrics)."""
import sys, json, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from w8_common import O, j, dump, now, np, pd
CONDS = ['identity', 'blur_0.7', 'blur_1.0', 'blur_1.5', 'skyblur_0.7', 'galblur_0.7', 'mixture_A', 'noise_8']


def f(x, d=4):
    return '—' if x is None or (isinstance(x, float) and np.isnan(x)) else (f'{x:+.{d}f}' if isinstance(x, float) and abs(x) < 1 and d < 0 else f'{x:.{d}f}' if isinstance(x, float) else str(x))


def arm_table(res, arms):
    L = ['| Arm | Clean | Macro | C0 F1 | C0 rec | AUROC 0v7 | AP 0v7 | ' + ' | '.join(CONDS[1:]) + ' | Perm mean | NLL | ECE | Brier |', '|' + '---|' * (13 + len(CONDS) - 1)]
    for a in arms:
        if a not in res['arms']:
            continue
        v = res['arms'][a]; i = v['identity']
        L.append(f"| {a} | {f(i['weighted_f1'])} | {f(i['macro_f1'])} | {f(i['per_class_f1'][0],3)} | {f(i['recall'][0],3)} | {f(i['auroc_0v7'],3)} | {f(i['ap_0v7'],3)} | " +
                 ' | '.join(f(v[c]['weighted_f1']) if c in v else '—' for c in CONDS[1:]) + f" | {f(v.get('perm_mean'))} | {f(i['nll'],3)} | {f(i['ece15'],3)} | {f(i['brier'],3)} |")
    return '\n'.join(L)


def delta_table(res, arms):
    L = ['| Arm | Δ clean [95% CI] | Δ blur 0.7 [CI] | Δ skyblur 0.7 [CI] | Δ class-0 F1 [CI] | err-corr vs HP6 | rescued/harmed vs HP6 |', '|---|---|---|---|---|---|---|']
    for a in arms:
        if a not in res['arms'] or a == 'A':
            continue
        v = res['arms'][a]; c = res['complementarity'][a]['vs_HP6']
        ci = lambda k: f"{v[k]['weighted_f1'] - res['arms']['A'][k]['weighted_f1']:+.4f} [{v[k]['delta_vs_A_ci95'][0]:+.3f}, {v[k]['delta_vs_A_ci95'][1]:+.3f}]" if k in v and 'delta_vs_A_ci95' in v[k] else '—'
        c0 = f"{v['identity']['per_class_f1'][0] - res['arms']['A']['identity']['per_class_f1'][0]:+.3f} [{v['identity']['class0_delta_vs_A_ci95'][0]:+.3f}, {v['identity']['class0_delta_vs_A_ci95'][1]:+.3f}]"
        L.append(f"| {a} | {ci('identity')} | {ci('blur_0.7')} | {ci('skyblur_0.7')} | {c0} | {c['error_correlation']:.3f} | {c['rescued']}/{c['harmed']} |")
    a = res['complementarity']['A']['vs_HP6']; L.append(f"| A (reference) | — | — | — | — | {a['error_correlation']:.3f} | {a['rescued']}/{a['harmed']} |")
    return '\n'.join(L)


def blend_table(res):
    L = ['| Fixed blend | wF1 [95% CI] | Δ vs reference [CI] | Macro | C0 F1 |', '|---|---|---|---|---|']
    for n, b in res['blends'].items():
        d = f"{b['delta_vs_reference']:+.4f} [{b['delta_vs_reference_ci95'][0]:+.4f}, {b['delta_vs_reference_ci95'][1]:+.4f}] vs {b['reference']}" if 'reference' in b else '—'
        L.append(f"| {n} | {b['weighted_f1']:.6f} [{b['ci95'][0]:.4f}, {b['ci95'][1]:.4f}] | {d} | {b['macro_f1']:.4f} | {b['per_class_f1'][0]:.3f} |")
    return '\n'.join(L)


def gate_table(g):
    L = ['| Arm | Passed | Failed checks | Δ clean | Δ macro | Δ C0 F1 | Δ C0 recall | Δ blur0.7 | Δ skyblur0.7 | Δ HP6 blend | Δ NLL | Δ ECE |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for a, x in g.items():
        L.append(f"| {a} | {'**PASS**' if x['passed'] else 'FAIL'} | {', '.join(k for k, v in x['checks'].items() if not v) or '—'} | {x['clean_delta']:+.4f} | {x['macro_delta']:+.4f} | {x['class0_f1_delta']:+.3f} | {x['class0_recall_delta']:+.3f} | {x['blur07_delta']:+.4f} | {x['skyblur07_delta']:+.4f} | {x['hp6_blend_delta']:+.4f} | {x['nll_delta']:+.3f} | {x['ece_delta']:+.3f} |")
    return '\n'.join(L)


def traj_table(tr):
    L = ['| Arm/fold | Epoch | Clean | C0 F1 | C0 recall | pred 0 | true0→7 | AUROC 0v7 | log(p0/p7) true 0 | blur0.7 | skyblur0.7 |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for a, fs in tr.items():
        for fo, t in fs.items():
            for ep, s in t['snapshots'].items():
                i = s['identity']
                L.append(f"| {a}/f{fo} | {ep} | {i['weighted_f1']:.4f} | {i['class0_f1']:.3f} | {i['class0_recall']:.3f} | {i['predicted_class0']} | {i['class0_to7']} | {i['auroc_0v7']:.3f} | {i['logmargin_0m7_true0']:+.3f} | {s['blur_0.7']['weighted_f1']:.4f} | {s['skyblur_0.7']['weighted_f1']:.4f} |")
            d = t['drift']; L.append(f"| {a}/f{fo} drift | 40→80 | true0 0→7: {d['true0_0at40_7at80']} | reproduced: **{d['reproduced']}** | switches {json.dumps(t['switches'])} | | | | | | |")
    return '\n'.join(L)


def compute():
    rows = []
    for m in sorted(glob.glob(str(O / 'runs/*/metadata.json'))):
        md = j(m); h = j(Path(m).with_name('history.json')); t = [r['resource']['gpu_temp'] for r in h]
        rows.append(dict(run=Path(m).parent.name, parameters=md['parameters'], train_s=round(md['training_elapsed_s']), s_per_epoch=round(np.mean([r['train_s'] for r in h]), 2),
                         peak_alloc_mib=round(md['peak_allocated_mib']), gpu_temp_max=max(t), gpu_temp_median=float(np.median(t)), completed=md['completed_utc']))
    return rows


if __name__ == '__main__':
    out = []
    for tag in ['screen_fold4'] + sorted(Path(p).name for p in glob.glob(str(O / 'metrics/confirmation_folds123*'))):
        p = O / 'metrics' / tag / 'analysis.json'
        if not p.exists():
            continue
        A = j(p); out.append(f'## {tag}\n')
        for key, res in A['results'].items():
            arms = list(res['arms']); out += [f'### {key} (n={res["n"]}, groups={res["groups"]})\n', arm_table(res, arms), '', delta_table(res, arms), '', blend_table(res), '']
        out += ['### Gates\n', gate_table(A['gates']), '']
        if A.get('promotion'):
            out += ['### Promotion\n```json\n' + json.dumps(A['promotion'], indent=1) + '\n```\n']
        if A.get('trajectories'):
            out += ['### Trajectories\n', traj_table(A['trajectories']), '']
    cr = compute(); out += ['## Compute\n', ('| ' + ' | '.join(cr[0]) + ' |\n|' + '---|' * len(cr[0]) + '\n' + '\n'.join('| ' + ' | '.join(str(v) for v in r.values()) + ' |' for r in cr)) if cr else '']
    (O / 'reports').mkdir(exist_ok=True); (O / 'reports/tables.md').write_text('\n'.join(out)); dump(O / 'reports/compute.json', dict(runs=cr, utc=now())); print('\n'.join(out)[:3000])
