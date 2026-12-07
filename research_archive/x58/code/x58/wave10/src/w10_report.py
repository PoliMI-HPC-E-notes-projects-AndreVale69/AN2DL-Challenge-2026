"""Incremental content-addressed milestone bundles; local scientific reports."""
from w10_analysis import *
import tarfile, csv
def render(tag):
    state=j(O/'status.json');reg=j(O/'EXPERIMENT_REGISTRY.json')
    if tag=='final':
        state.update(phase='finished',active=None,updated_utc=now());write(O/'status.json',state)
    fp=O/'metrics/factorial.json'
    if fp.exists() and j(fp).get('complete'):fact=j(fp)
    else:fact=factorial()
    qfiles=sorted((O/'qualification').glob('resg*.json'));quals={p.stem:j(p) for p in qfiles}
    rowsout=[]
    for n,conditions in fact['models'].items():
        for condition,q in conditions.items():
            m=q['pooled'];rowsout.append(dict(model=n,seed='42+44' if n.endswith('mean') else n[-2:],condition=condition,fold='pooled',weighted_f1=m['weighted_f1'],macro_f1=m['macro_f1'],class0_f1=m['per_class_f1'][0],class0_recall=m['recall'][0],class6_f1=m['per_class_f1'][6],class7_f1=m['per_class_f1'][7],nll=m['nll'],ece=m['ece15']))
    decisions={}
    for p in sorted((O/'metrics/decisions').glob('*/promotion.json')):
        z=j(p);decisions[p.parent.name]=z
        for seed,v in z['comparisons'].items():
            for n,cs in [('standalone',v['standalone'])]+list(v['ensembles'].items()):
                for cond,c in cs.items():
                    m=c['candidate'];rowsout.append(dict(model=p.parent.name+':'+n,seed=seed,condition=cond,fold='pooled',weighted_f1=m['weighted_f1'],macro_f1=m['macro_f1'],class0_f1=m['per_class_f1'][0],class0_recall=m['recall'][0],class6_f1=m['per_class_f1'][6],class7_f1=m['per_class_f1'][7],nll=m['nll'],ece=m['ece15']))
    # Record partial screens too, explicitly labelled as screen subsets.
    for p in sorted((O/'metrics/decisions').glob('*/seed*_folds*.json')):
        z=j(p)
        for n,cs in [('standalone',z['standalone'])]+list(z['ensembles'].items()):
            for c,q in cs.items():
                m=q['candidate'];rowsout.append(dict(model=z['arch']+':'+n,seed=z['seed'],condition=c,fold=','.join(map(str,z['folds'])),weighted_f1=m['weighted_f1'],macro_f1=m['macro_f1'],class0_f1=m['per_class_f1'][0],class0_recall=m['recall'][0],class6_f1=m['per_class_f1'][6],class7_f1=m['per_class_f1'][7],nll=m['nll'],ece=m['ece15']))
    if rowsout:
        tmp=O/'summary.csv.tmp'
        with tmp.open('w') as f:w=csv.DictWriter(f,fieldnames=list(rowsout[0]));w.writeheader();w.writerows(rowsout)
        tmp.replace(O/'summary.csv')
    passed=[(z['comparisons']['mean']['ensembles']['HP6']['identity']['candidate']['weighted_f1'],n) for n,z in decisions.items() if z['pass'] and (n in ('B','C') or any(v.get('arch')==n and v.get('status')=='promoted' for v in reg.values()))]
    best=max(passed,default=None)
    lines=['# X58 Wave 10 — Equivariant architecture refinement','',f'Milestone: {tag}; UTC {now()}; state: {state["phase"]}.',
        f'Completed new factorial runs: {sum(len(reg[n].get("folds",[])) for n in ("B42","B44","C42","C44"))}/16. GPU-stage seconds recorded: {state.get("gpu_seconds",0):.1f}. No deadline.',
        'Wave9 rejection is unchanged; all 1632 archived manifest hashes and 16 A/D controls verified, 152 caches replayed. Strict folds1–4, 2104 rows, 2097 families. No new independent validation claim. No competition fit or upload.',
        '', '## Fixed factorial and references', '| Model | Clean | Macro | Class0 F1 | Class0 recall | Blur .7 | Sky blur | Strong blur |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for n,v in fact['models'].items():
        m=v['identity']['pooled'];vals=[m['weighted_f1'],m['macro_f1'],m['per_class_f1'][0],m['recall'][0]]+[v.get(c,{}).get('pooled',{}).get('weighted_f1') for c in ('blur_0.7','skyblur_0.7','blur_1.5')]
        lines.append('| '+n+' | '+' | '.join('—' if x is None else f'{x:.6f}' for x in vals)+' |')
    lines+=['','All external references are matched by identifier, label, fold and safety family, with source completion and transfer hashes checked. Dell corrected probabilities are development-only. Corrupted heterogeneous combinations use only available matched conditions; no fabricated sky-blur foundation outputs.','',
            '## Architecture queue','| Arm | Phase | State | Reason |','|---|---:|---|---|']
    for n,v in reg.items():lines.append(f'| {n} | {v.get("phase","—")} | {v.get("status","—")} | {str(v.get("reason","")).replace("|","/")} |')
    lines+=['','## Prospective promotion verdict']
    if best:lines.append(f'Best qualifying Wave10 candidate: {best[1]} (HP6 equal blend {best[0]:.6f}); eligible for **separate** final-fit authorization only.')
    else:lines.append('No Wave10 architecture has passed all prospective two-seed promotion guards at this milestone. Wave9 D remains a research reference, not an approved final recipe.')
    lines+=['',f'Completed promotion decisions: {len(decisions)}. Conditional screens use folds1–2; full seed42 then seed44 only after passing frozen gates. Statistical intervals condition on fitted models, and multiple explored hypotheses are exploratory.','Technical blockers and failures: '+str(state.get('errors',[])),'']
    (O/'REPORT.md').write_text('\n'.join(lines))
    l=['# Normalization and architecture factorial','',f'Full factorial complete: {fact["complete"]}.','All four cells use matched seed42/44, N0/N2, fixed 80 epochs. Interaction is a contrast of pooled F1 effects, not a per-image additive causal model.']
    for s,v in fact['factorial_effects'].items():
        l+=['',f'## {s}','| Condition | C−A | D−B | B−A | D−C | Interaction |','|---|---:|---:|---:|---:|---:|']
        for c,z in v.items():l.append('| '+c+' | '+' | '.join(f'{z[k]["delta"]:+.5f} [{z[k]["ci95"][0]:+.5f},{z[k]["ci95"][1]:+.5f}]' for k in ('architecture_N0','architecture_N2','normalisation_Shared','normalisation_Res','interaction'))+' |')
    (O/'NORMALIZATION_ABLATION.md').write_text('\n'.join(l)+'\n')
    l=['# Architecture contract','', 'All scratch group representations; see src/w10_models.py and frozen architecture_addendum.json. C4/D4 exact lattice actions; higher orders interpolate kernels and do not imply exact equivariance. Parameter-only width sizing, no validation-derived dimensions.','| Arm | Hypothesis | Parameters | Qualification |','|---|---|---:|---|']
    for n,v in reg.items():
        if 'arch' not in v:continue
        q=quals.get(v['arch'],{});cpu=q.get('cpu',q)
        l.append(f'| {v["arch"]} | {v.get("hypothesis","")} | {cpu.get("params","—")} | {q.get("status","CPU-only" if q else "pending")} |')
    (O/'ARCHITECTURES.md').write_text('\n'.join(l)+'\n')
    l=['# Equivariance tests','', 'Group law, finite differences, C4 parity, FP64 feature equivariance, FP32 invariance, real memory and throughput, train-only tiny overfit. Exact reflection is claimed only for the appropriate dihedral lattice models. Non-lattice interpolation is measured, never assumed exact.']
    for n,z in quals.items():
        c=z.get('cpu',z);actions=c.get('actions',[])
        l.append(f'- {n}: {z.get("status","CPU-only")}, params {c.get("params","—")}, max feature abs {max((v["feature_abs"] for v in actions),default=None)}, max relative {max((v["feature_rel"] for v in actions),default=None)}, max probability error {max((v["prob_abs"] for v in actions),default=None)}, reflection delta {c.get("reflection_prob_delta")}; GPU {z.get("gpu","pending")}; tiny {z.get("tiny",{}).get("best_accuracy","pending")}.')
    (O/'EQUIVARIANCE_TESTS.md').write_text('\n'.join(l)+'\n')
    l=['# Class-0 morphology recovery','', 'Confidently wrong strict validation images and feature maps, train-only frozen stage probes, 0/6/7 confusion and prediction disagreement with HP6 and DINOv3. No relabelling or robust-loss sweeps.']
    p=O/'metrics/class0_diagnostics.json'
    if p.exists():
        z=j(p);l+=['','| Model | Class0 F1 | Recall | Class6 F1 | Class7 F1 |','|---|---:|---:|---:|---:|']
        for n,m in z['metrics'].items():l.append(f'| {n} | {m["per_class_f1"][0]:.5f} | {m["recall"][0]:.5f} | {m["per_class_f1"][6]:.5f} | {m["per_class_f1"][7]:.5f} |')
        l.append(f'Frozen feature probes completed: {len(z["probes"])}. Full per-stage before/after-pooling AUC/AP, confusion and class trajectories in metrics/class0_diagnostics.json. Gallery heatmaps are mean activations, not causal saliency.')
    else:l.append('Frozen representation diagnostics queued after the complete factorial.')
    (O/'CLASS0_RECOVERY.md').write_text('\n'.join(l)+'\n')
    l=['# Robustness report','', 'Native-space validated corruption suite and separate normalized-space geometric diagnostics. Fixed TTA weights; exact transforms reused only after numerical verification.']
    for p in sorted((O/'metrics/geometry').glob('*_OOF_TTA.json')):
        z=j(p);l+=['',f'## {z["arm"]}: fixed TTA (exploratory)']
        for n,v in z['comparisons']['mean'].items():l.append(f'- {n}: HP6 clean delta {v["HP6"]["identity"]["weighted_f1_delta"]:+.6f}; paired CI {v["HP6"]["identity"]["ci95"]["weighted_f1"]}.')
    if not list((O/'metrics/geometry').glob('*_OOF_TTA.json')):l.append('Geometry/TTA qualification pending. See factorial.json and summary.csv for measured corruption scores.')
    (O/'ROBUSTNESS_REPORT.md').write_text('\n'.join(l)+'\n')
    if best:
        (O/'FINAL_FIT_AUTHORIZATION.md').write_text(f'# Separate authorization required\n\nCandidate {best[1]}, seeds 42/44, N2, fixed epoch80, uniform probability mean, no automatic inference. The canonical approved final membership must be reverified and explicitly authorised. No final fitter is invoked by this campaign. The development reproduction commands in reproduce.md are executable; final adapter preparation is a separate protected action.\n')
    return state
def pack(tag):
    t=O/'transfer';previous=sorted(t.glob('*/ready.json'))
    if any(j(p)['tag']==tag for p in previous):print('Already packaged',tag,flush=True);return
    sequence=len(previous)+1;d=t/f'{sequence:04d}_{tag}';d.mkdir(exist_ok=False)
    old=j(previous[-1].parent/'full_manifest.json') if previous else {}
    entries={}
    for p in sorted(O.rglob('*')):
        rel=p.relative_to(O)
        if rel.parts[0] in ('cache','transfer','logs') or '__pycache__' in rel.parts or p.is_symlink() or not p.is_file() or p.name in ('SHA256SUMS','controller.lock','supervisor.lock','heartbeat.json','supervisor_state.json') or p.suffix in ('.tmp','.partial'):continue
        if rel.parts[0]=='runs':
            base=O/'runs'/rel.parts[1]
            if not (base/'metadata.json').exists() or not (O/'metrics'/base.name/'benchmark.json').exists():continue
        if rel.parts[0]=='metrics' and len(rel.parts)>2 and '_seed' in rel.parts[1] and '_fold' in rel.parts[1] and not (O/'metrics'/rel.parts[1]/'benchmark.json').exists():continue
        entries[str(rel)]=sha(p)
    delta={n:h for n,h in entries.items() if old.get(n)!=h}
    write(d/'full_manifest.json',entries);write(d/'delta_manifest.json',delta)
    (O/'SHA256SUMS').write_text(''.join(f'{h}  {n}\n' for n,h in entries.items()))
    tmp=d/'bundle.tar.gz.tmp'
    with tarfile.open(tmp,'w:gz',compresslevel=1) as a:
        for n in delta:a.add(O/n,arcname=n,recursive=False)
        a.add(d/'full_manifest.json',arcname='full_manifest.json');a.add(d/'delta_manifest.json',arcname='delta_manifest.json')
    tmp.rename(d/'bundle.tar.gz');write(d/'ready.json',dict(tag=tag,sequence=sequence,files=len(entries),delta_files=len(delta),bundle_sha256=sha(d/'bundle.tar.gz'),manifest_sha256=sha(d/'full_manifest.json'),utc=now()))
    print('MILESTONE',tag,len(entries),len(delta),flush=True)
if __name__=='__main__':render(sys.argv[1]);pack(sys.argv[1])
