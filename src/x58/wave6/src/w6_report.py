"""Unambiguous reporting module; evidence-only milestones, immutable transfer bundles."""
from w6_common import *
import tarfile
def report(stage):
 a=j(O/'diagnostics/audit.json');m=j(O/'metrics/dual_analysis.json');h=j(O/'metrics/hp6_baseline_oof.json');r=m['results'];lines=['# X58 Wave 6 — Morphological failure and complementary recovery','',f'Milestone {stage} · {now()}','',
 '## Executive summary and prior evidence','Wave5 corruption policies strongly improved robustness but collapsed class0. Wave3 KD and Wave4 logpolar remain rejected. All four Wave5 checkpoints and all frozen benchmark conditions verified, strict 2104 images / 2097 groups, fold0 locked. The primary 50/50 original/mild dual CNN passes exploratory fold4 recovery screening. This is not promotion of the mild model as a standalone classifier.','',
 '## Baseline audit and output failure','Matched architecture 584170 parameters, seed43, 80 epochs, 2000 optimizer updates, 126320 fold4 exposures. Native 256px blur then permutation/noise normalization/asinh/box resize; cached permutation shortcut qualified in Wave5. Original training histories retain only aggregate metrics and final checkpoints, so onset of collapse not established.','| Arm | Clean F1 | Class0 F1 | Class0 predicted n | Recall | Mean p0 | Rank | Top3 | Absorbed by class7 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for n,z in a['runs'].items():
  v=z['metrics'];lines.append(f'| {n} | {v["weighted_f1"]:.6f} | {v["per_class_f1"][0]:.6f} | {v["predicted_class0"]} | {v["recall"][0]:.5f} | {v["class0_mean_probability"]:.5f} | {v["class0_mean_rank"]:.3f} | {v["class0_top3"]} | {v["class0_absorbed"][7]} |')
 lines+=['','## Fixed clean/robust mixtures','| Candidate | Clean | Macro | Class0 | Perm mean | Strong blur | Mixed | ECE |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for n,v in r.items():
  if 'mixture_A' in v:
   b=v['identity'];lines.append(f'| {n} | {b["weighted_f1"]:.6f} | {b["macro_f1"]:.6f} | {b["per_class_f1"][0]:.6f} | {v["perm_mean"]:.6f} | {v["blur_1.5"]["weighted_f1"]:.6f} | {v["mixture_A"]["weighted_f1"]:.6f} | {b["ece15"]:.6f} |')
 lines+=['','Only predeclared primary equal dual candidate is promoted to confirmation, all other weights descriptive. Both backbones use 584170 parameters; dual doubles encoder compute/storage, not an efficiency improvement. Paired CI conditional on fitted models; no equivalence inference.','## HP6 complementarity','HP6 strict OOF %.6f; original X58 %.6f; fixed HP6/original equal OOF %.6f. HP6 final public .8250 team-reported, not used for decisions.'%(h['hp6']['weighted_f1'],h['baseline']['weighted_f1'],h['hp6_original']['weighted_f1']),'Astra independently reports 60/20/20 HP6/original X58/Dell perm OOF .823290. Astra found p0 suppression on blue disturbed examples and partial ranking degradation; legitimate astrophysical versus acquisition colour dependence unresolved. Dell Wave9 permutation benefited pretrained model; architecture/initialization/capacity confounded, no causal conclusion.']
 for n,v in r.items():
  if n.startswith('hp6'):lines.append(f'- {n} fold4: {v["identity"]["weighted_f1"]:.6f}')
 p=O/'diagnostics/representation.json'
 if p.exists():
  lines+=['','## Frozen representations and classification head','Matched training-side fitted standardizer + unweighted multinomial LR; binary 0/7 probe restricted to those two classes (diagnostic, not deployable correction). Training features in-sample; fold4 exploratory.']
  for n,v in j(p).items():
   lines.append(f'- {n}: '+str({k:{'pair_auc':round(z['pair_auc'],5),'weighted_f1':round(z['weighted_f1'],5),'class0_f1':round(z['per_class_f1'][0],5)} for k,z in v['layers'].items()}))
 p=O/'diagnostics/colour_summary.json'
 if p.exists():lines+=['','## Colour and structural proxies',str(j(p)),'No physical flux/PSF calibration; proxies do not establish causality.']
 p=O/'diagnostics/signal_audit.json'
 if p.exists():
  q=j(p);lines+=['','## Independent raw signal and optimization audit',str(q['output_corruption']),'Training raw medians (class-wise): '+str(q['training_raw_medians']),'Training histories preserve aggregate loss/F1, not historical per-class trajectories; no claim of exact collapse onset. Raw high-pass retention separates image-space loss from noise normalization rescaling.']
 p=O/'diagnostics/dell_dual_analysis.json'
 if p.exists():
  q=j(p);lines+=['','## Dell fixed corruption complementarity','| Condition | Dell + original | Dell + dual | Δ | paired CI |','|---|---:|---:|---:|---|']
  for c,v in q['results'].items():lines.append(f'| {c} | {v["dell_original"]["weighted_f1"]:.6f} | {v["dell_dual"]["weighted_f1"]:.6f} | {v["delta"]:+.6f} | {v["ci95"]} |')
 p=O/'diagnostics/dual_complementarity.json'
 if p.exists():lines+=['','## Per-image complementarity',str(j(p))]
 p=O/'metrics/head_gate.json'
 if p.exists():lines+=['','## Matched head refit screening',str(j(p))]
 for p in sorted((O/'metrics').glob('*/analysis.json')):
  v=j(p);lines+=['',f'## {p.parent.name} · folds {v["folds"]} · {v["n"]} images','| Candidate | Clean | Macro | Class0 | Strong blur | Mixed |','|---|---:|---:|---:|---:|---:|']
  for n,z in v['results'].items():
   q=z['identity'];lines.append(f'| {n} | {q["weighted_f1"]:.6f} | {q["macro_f1"]:.6f} | {q["per_class_f1"][0]:.6f} | {z.get("blur_1.5",{}).get("weighted_f1",0):.6f} | {z.get("mixture_A",{}).get("weighted_f1",0):.6f} |')
  lines+=['Gate: '+str(v['gate']),'Full per-condition matrices, class supports, fold metrics and bootstrap intervals in corresponding analysis JSON.']
 lines+=['','## Technical issues and independent evidence','Wave5 supplemental process imported the historical Wave3 report.py because of sys.path precedence. Historical files untouched. Wave6 uses explicit unique w6_report.py and generates independent report from saved artifacts; no training rerun to fix reporting. Initial Wave6 NumPy bool JSON error fixed by converting gate booleans to Python bool. Initial packaging mistakenly filtered the absolute outputs/runs prefix; preserved but not delivered, corrected relative-path filter in initial_verified bundle. Astra report and selected source hashes preserved in cross_machine/.','## Reproduction and limitations','Use existing pinned uv environment: export PATH=/home/andre/.local/bin:$PATH UV_PROJECT_ENVIRONMENT=/home/andre/AN2DL-Challenge-2026/.venv; uv run --locked --no-sync python <wave6>/src/w6_audit.py; w6_hp.py; w6_features.py; w6_colour.py; w6_confirm.py fit <fold> <stop_epoch_seconds>; w6_confirm.py <tag> <folds>; w6_report.py <stage>. Wrapper redirects original Wave5 output and cutoff only; copied recipe, sources and qualification preserved. No competition fit/inference, external data, label edits, fold0, upload, commit or push. Strict clean HP corruption matrices not available; only clean HP ensembles. No new class weighting or broad augmentation search.','## Status']
 p=O/'status.json'
 if p.exists():lines.append(str(j(p)))
 text='\n'.join(lines)+'\n';(O/'reports'/f'{stage}.md').write_text(text);tmp=O/'REPORT.md.tmp';tmp.write_text(text);tmp.rename(O/'REPORT.md');(O/'DASHBOARD.md').write_text(text)
def pack(stage):
 d=O/'transfer'/stage;d.mkdir(exist_ok=True)
 if (d/'bundle.sha256').exists():return
 fs={}
 for root in ('src','configs','diagnostics','metrics','reports','cross_machine','replication','reviews'):
  for p in sorted((O/root).rglob('*')):
   if not p.is_file() or '__pycache__' in p.parts or p.suffix=='.pyc' or any('.partial' in n for n in p.parts):continue
   if 'runs' in p.relative_to(O).parts and not (p.parent/'metadata.json').exists():continue
   if stage in ('initial_verified','signals_verified') and (p.name.endswith('_features.npz') or p.name.endswith('_head.npz') or '_refit_' in p.name or p.name in ('representation.json','colour_structure.csv','colour_summary.json')):continue
   fs[str(p.relative_to(O))]=p
 for n in ('REPORT.md','DASHBOARD.md','status.json','experiment_registry.json','decision_log.jsonl'):
  p=O/n
  if p.is_file():fs[n]=p
 # Only run at serialized milestones; other diagnostics may be active during first bundle.
 # Snapshot files in memory-independent temporary staging to avoid hashes racing diagnostics.
 import shutil
 st=d/'snapshot';st.mkdir(exist_ok=True)
 for n,p in fs.items():
  t=st/n;t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,t)
 m={n:sha(st/n) for n in fs};dump(d/'transfer_manifest.json',m)
 tmp=d/'bundle.partial'
 with tarfile.open(tmp,'w:gz',compresslevel=3) as t:
  for n in fs:t.add(st/n,arcname=n)
  t.add(d/'transfer_manifest.json',arcname='transfer_manifest.json')
 tmp.rename(d/'bundle.tar.gz');p=d/'bundle.sha256.tmp';p.write_text(sha(d/'bundle.tar.gz')+'  bundle.tar.gz\n');p.rename(d/'bundle.sha256');shutil.rmtree(st);print('PACKED',stage,len(m),flush=True)
if __name__=='__main__':report(sys.argv[1]);pack(sys.argv[1])
