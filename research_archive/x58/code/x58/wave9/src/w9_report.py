"""Immutable milestone bundles and honest current scientific readiness report."""
from w9 import *
import tarfile,shutil
def render(status,result=None):
    lines=['# Wave 9 — ResGC4 fresh-seed confirmation','',
           'Strict development only. No external data, no test-driven tuning, no fold-0 evaluation, no final fit, no competition inference or upload. No Git write.',
           '',f'Updated UTC: {now()}',f'Execution state: **{status["phase"]}**','',
           '## Design and historical context',
           'Wave 8 D (ResGC4/N2) was not promoted: all original fold-4 screens failed; later H_D evidence was a post-screen hypothesis on folds 1–3. The new seeds are independent initialisations, not independent validation data. The exact Wave 8 trainer, architecture, normalisers, corruption rendering and benchmark implementations are preserved.',
           'A: Shared C4/N0, 584170 parameters; C: ResGC4/N0, D: ResGC4/N2, E: ResGC4/N2 with max pooling instead of anti-aliased pooling, each 602074 parameters.',
           'The primary fixed blend is 0.5 HP6 + 0.5 candidate. Fresh 42/44 probability mean is primary; historical seed 43 and three-seed mean are secondary. Both matched fresh A sets are required for readiness.',
           'Historical A43 fold4 had an earlier w8_common.py hash, so it is excluded from exact-source matched seed43 comparisons. Its original reported screen result remains historical evidence.',
           '', '## Execution',
           f'Completed fresh fold benchmarks: {len(status.get("completed_runs",[]))}; completed fold sets: {status.get("completed_sets",[])}.',
           f'GPU allocation consumed (fit/benchmark subprocess wall seconds including validation): {status.get("gpu_seconds",0):.1f} of {P9["budget"]["gpu_seconds"]}.',
           f'Active: {status.get("active")}. Skipped: {status.get("skipped",[])}. Errors: {status.get("errors",[])}.']
    if (O/'qualification/input_audit.json').exists():
        a=j(O/'qualification/input_audit.json');lines+=['',f'Input audit: {a["status"]}, {a["rows"]} strict rows, {a["families"]} families. Replayed archived HP6+Shared C4 = {a["hp6_reference"]:.9f}. Historical exact-source verified runs: {a["historical_runs_verified"]}.']
    if (O/'qualification/equivariance.json').exists():
        q=j(O/'qualification/equivariance.json');lines+=['','Equivariance qualification (FP64 feature/output, FP32 and GPU invariance, checkpoint round trip, finite gradients): see qualification/equivariance.json. The ordinary-max control retains C4 equivariance.']
    if result:
        met=result['metrics'];lines+=['','## Complete OOF sets (all four folds only)',
          '| Model | Clean F1 | Macro | Class-0 F1 | Class-0 recall | Blur σ0.7 | Sky blur | ECE |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for n,v in met.items():
            m=v['identity']['pooled'];blur=v.get('blur_0.7',{}).get('pooled',{}).get('weighted_f1');sky=v.get('skyblur_0.7',{}).get('pooled',{}).get('weighted_f1')
            vals=[m['weighted_f1'],m['macro_f1'],m['per_class_f1'][0],m['recall'][0],blur,sky,m['ece15']]
            lines.append('| '+n+' | '+' | '.join('—' if x is None else f'{x:.6f}' for x in vals)+' |')
        lines+=['','## Fold-specific clean results (including the historical screen fold)','| Model | F1 fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 4 class-0 F1 | Fold 4 recall | Fold 4 ECE |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for n,v in met.items():
            f=v['identity']['folds'];q=f['4'];vals=[f[str(i)]['weighted_f1'] for i in (1,2,3,4)]+[q['per_class_f1'][0],q['recall'][0],q['ece15']]
            lines.append('| '+n+' | '+' | '.join(f'{x:.6f}' for x in vals)+' |')
        lines+=['','## Matched contrasts and paired 95% family-bootstrap intervals',
                'These intervals condition on fitted models. They do not quantify training-seed or model-selection uncertainty. The folds 1–3 subset is reported separately, not as new independent data.',
                '| Contrast (candidate minus control) | Clean delta [CI] | Folds 1–3 delta [CI] | Blur delta [CI] | Sky blur delta [CI] |','|---|---|---|---|---|']
        def fmt(v,c,s):
            if c not in v:return '—'
            x=v[c][s]['weighted_f1'];return f'{x["delta"]:+.5f} [{x["ci95"][0]:+.5f}, {x["ci95"][1]:+.5f}]'
        for n,v in result['comparisons'].items():
            lines.append(f'| {n} | {fmt(v,"identity","pooled")} | {fmt(v,"identity","folds123")} | {fmt(v,"blur_0.7","pooled")} | {fmt(v,"skyblur_0.7","pooled")} |')
        lines+=['','## Between-seed variability','Two fresh initialisations are insufficient for a precise population variance estimate. Reported sample SDs are descriptive.']
        for arm,v in result['seed_variability'].items():
            lines.append(f'- {arm}: clean values {v["identity"]["weighted_f1"]["values"]}, SD {v["identity"]["weighted_f1"]["sample_sd"]:.6f}; HP6 blend values {v["HP6_equal_weighted_f1"]["values"]}, SD {v["HP6_equal_weighted_f1"]["sample_sd"]:.6f}.')
        lines+=['','## Frozen practical gates (not statistical equivalence)']
        for arm,g in result['gates'].items():lines+=['',f'### {arm}: {g["status"].upper()}',json.dumps(g,indent=2)]
        d=result['gates']['D'];c=result['gates']['C']
        lines+=['','## Readiness decision',
                ('D meets the frozen practical gates and may be considered for separate final-fit authorisation. No final fit is authorised here.' if d['ready_for_authorisation'] else 'D is NOT ready for separate final-fit authorisation under the frozen protocol.'),
                ('C meets the fresh-seed clean comparator gates; its robustness cost still matters.' if c.get('clean_comparator_supported') else 'C has not passed complete fresh-seed clean comparator gates; retain its verified historical evidence without claiming fresh confirmation.'),
                'The anti-aliasing contrast is descriptive and requires a complete E42 set matched to D42. No width, depth or augmentation search is run.']
    else:
        lines+=['','## Readiness decision','Pending complete fresh D and matched A sets. No promotion or final-fit authorisation.']
    lines+=['','## Artifacts and reproduction','Protocol, code, audit, equivariance qualification, per-run config/membership/history/checkpoint/snapshot, corruption probabilities, OOF probabilities, results.json, metrics/trajectories.json and SHA256SUMS. Reused cache files are excluded from transfer; the audit records their verified hashes. See reproduce.md.','']
    (O/'REPORT.md').write_text('\n'.join(lines))
def pack(tag,status):
    d=O/'transfer'/tag;d.mkdir(exist_ok=False)
    # Snapshot of only regular files, excluding reused cache, previous transfer, temporary files and the active controller log.
    entries=[]
    for p in O.rglob('*'):
        rel=p.relative_to(O)
        if rel.parts[0] in ('cache','transfer') or '__pycache__' in rel.parts or p.is_symlink() or not p.is_file():continue
        if p.name in ('SHA256SUMS','controller.lock','controller.log') or p.suffix=='.tmp':continue
        entries.append((p,str(rel)))
    entries.sort(key=lambda x:x[1]);manifest=''.join(f'{sha(p)}  {r}\n' for p,r in entries)
    (O/'SHA256SUMS').write_text(manifest);(d/'SHA256SUMS').write_text(manifest)
    tmp=d/'bundle.tar.gz.tmp'
    with tarfile.open(tmp,'w:gz',compresslevel=1) as t:
        for p,r in entries:t.add(p,arcname=r,recursive=False)
        t.add(d/'SHA256SUMS',arcname='SHA256SUMS',recursive=False)
    tmp.replace(d/'bundle.tar.gz')
    h=sha(d/'bundle.tar.gz');(d/'bundle.sha256').write_text(f'{h}  bundle.tar.gz\n')
    write(d/'ready.json',dict(tag=tag,files=len(entries),bundle_sha256=h,manifest_sha256=sha(d/'SHA256SUMS'),status=status['phase'],utc=now()))
    print('MILESTONE READY',tag,len(entries),h,flush=True)
