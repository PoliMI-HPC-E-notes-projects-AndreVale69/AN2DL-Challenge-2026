"""Evidence-only milestone report, dashboard, and archive. Never package the raw cache."""
from common import *
import tarfile,shutil
def report(stage):
 out=O/'reports';out.mkdir(exist_ok=True);r=j(O/'status.json') if (O/'status.json').exists() else {};reg=j(O/'experiment_registry.json') if (O/'experiment_registry.json').exists() else {};cpu=j(O/'qualification/cpu.json');q=O/'qualification/gpu.json';lines=['# X58 Wave 5 — Corruption-resistant Shared C4','',f'Stage: {stage}; generated {now()}; deadline {P["deadline_utc"]}.','',
 '## Executive summary and competition context','Team-reported historical public F1 .8274 (HP4/X58-42), .8282 (HP4/X58-42+43); never used for policy selection. Wave4 logpolar failed strict fold4 (.603532 vs .739037 baseline; paired delta −.135505, CI [−.173610,−.097222]); no additional geometry branch fits. Strict historical Wave4 baseline stress: strong native blur .35411, BGR .53814, clean .73904.','',
 '## Dataset and common protocol','Astra found 2985 clean training images representing 2982 inferred clean source families; zero verified additional independent labelled sources. Revised strict development 2104 rows / 2097 safety groups, fold sizes 515,531,533,525; 278 embargoed including 130 locked-related. Common HP strict manifest semantic alignment verified against SHA256 2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8. No locked pixels, competition data, unapproved corrupted labels, final fit, upload, commits/push.','',
 '## Opus training-side evidence and eligibility','Eight source files verified against Dell SHA256SUMS. Dell EfficientNetV2-S historical clean-fold experiments: permutation improved mixture robustness across four runs/two folds; fold3 +.043 CI [.014,.070]. Native blur before resize sigma .5–1.5. Permutation+blur showed potential minority harm. Training transformations selected from prespecified training-side evidence, no test-derived parameter fitting, no channel canonicalizer or adaptation. Official locally archived rules allow competition-only training data and generic pretrained models; no new external data. No claim of new instructor clarification.','',
 '## Baseline and exact augmentation','584170 parameters; existing Shared C4, 128px, noise normalization/asinh and 2×2 box mean, random D4 and ±8 cyclic translation; AdamW .002, WD .0001, smoothing .1, effective64/micro16, warmup3 cosine, FP32, fixed 80 epochs. Reuse verified strict Wave4 seed43 control. Each photometric exposure replaces original, independent ID/epoch/seed PCG64 stream, shared permutation choices between arms. Native 256px uint8 Gaussian filter exactly reused from Opus. Permutation-only normalized-cache shortcut proved exact on qualification sample.','',
 '## Qualification','CPU PASS: permutation %.5f, blur %.5f; exact cache shortcut max delta %.3g, native rotation/blur rounding discrepancy %.3g. Exact Dell mixture/noise replay. High-pass energy retention at σ=.5,1,1.5 approximately .765,.474,.371; this is not physical label validation. Gallery and per-class proxy saved. GPU qualification: %s.'%(cpu['permutation_probability'],cpu['blur_probability'],cpu['permutation_preprocessed_equivalence_max_abs'],cpu['blur_rotation_uint8_max_abs'],j(q)['status'] if q.exists() else 'pending'),'',
 '## Execution and resources',f'Controller status: {r}.','| Run | status | epoch | clean F1 | macro | train seconds | allocated / reserved MiB |','|---|---|---:|---:|---:|---:|---:|']
 for f in (1,2,3,4):
  try:d,m=verify_baseline(f);lines.append(f'| baseline Wave4 seed43 fold{f} | verified reused | 80 | {m["metrics"]["weighted_f1"]:.6f} | {m["metrics"]["macro_f1"]:.6f} | {m["training_elapsed_s"]:.1f} | {m["peak_allocated_mib"]:.1f}/{m["peak_reserved_mib"]:.1f} |')
  except Exception as e:lines.append(f'| baseline Wave4 seed43 fold{f} | pending/unverified | — | — | — | — | — |')
 for d in sorted((O/'runs').iterdir()):
  if not d.is_dir():continue
  if (d/'metadata.json').exists():
   m=j(d/'metadata.json');lines.append(f'| {d.name} | completed | 80 | {m["metrics"]["weighted_f1"]:.6f} | {m["metrics"]["macro_f1"]:.6f} | {m["training_elapsed_s"]:.1f} | {m["peak_allocated_mib"]:.1f}/{m["peak_reserved_mib"]:.1f} |')
  else:lines.append(f'| {d.name} | incomplete | {len(j(d/"history.json")) if (d/"history.json").exists() else 0} | — | — | — | — |')
 lines+=['','## Clean and corruption results / cross-fold confirmation','All results below use completed checkpoints and exact source-family alignment. Mean permutation F1 is mean of five conditions, not pooled corrupted examples. 2000 paired safety-group bootstrap replicates (seed 20261127, fold-stratified), conditional on fitted models, not training-seed uncertainty.']
 for f in sorted((O/'metrics').glob('*/analysis.json')):
  m=j(f);lines+=['',f'### {f.parent.name} · {m["n"]} rows, {m["groups"]} groups, folds {m["folds"]}, seed {m["seed"]}','| Policy | Clean | Macro | Mean perm | Worst perm | Mild blur | Strong blur | Mixture | NLL | Brier | ECE |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
  for n,v in m['policies'].items():
   s=v['summary'];lines.append('| '+n+' | '+' | '.join(f'{s[k]:.6f}' for k in ('clean','macro','perm_mean','perm_worst','mild_blur','strong_blur','mix','nll','brier','ece'))+' |')
  lines+=['','| Policy | Class support and F1 (official 0–9) | Confusions 0↔7 / 6↔7 | Fold scores |','|---|---|---|---|']
  for n,v in m['policies'].items():
   s=v['summary'];z=v['conditions']['identity'];lines.append(f'| {n} | '+', '.join(f'{i}: {x:.3f} (n={k})' for i,(x,k) in enumerate(zip(s['per_class_f1'],s['support'])))+f' | {z["confusion_0_7"]}/{z["confusion_6_7"]} | '+', '.join(f'{f}={v["clean"]:.5f}' for f,v in v['per_fold'].items())+' |')
  lines+=['','| Paired contrast | Clean delta [CI] | Mean perm delta [CI] | Strong blur delta [CI] | Mix delta [CI] |','|---|---|---|---|---|']
  for n,v in m['paired'].items():
   def s(c):z=v['conditions'][c];return f'{z["delta"]:+.5f} [{z["ci95"][0]:+.5f},{z["ci95"][1]:+.5f}]'
   lines.append(f'| {n} | {s("identity")} | {v["perm_mean_delta"]:+.5f} {v["perm_mean_ci95"]} | {s("blur_1.5")} | {s("mixture_A")} |')
 lines+=['','## Heterogeneous ensemble and dependencies','Only exact strict training/evaluation memberships, class order and four-view replay qualify. Fixed 50/50 combinations; no historical HP predictions as substitutes. Corrupted HP/Dell matrices require exact same per-ID benchmark; missing means deferred.']
 for f in sorted((O/'metrics').glob('*/heterogeneous.json')):
  m=j(f);lines+=['',f'### {f.parent.name}']
  for n,v in m.items():
   if v['status']=='verified':lines.append(f'- {n}: '+', '.join(f'{k}={a["weighted_f1"]:.6f}' for k,a in v['metrics'].items())+'; paired comparisons '+str(v['pairs']))
   else:lines.append(f'- {n}: {v}')
 lines+=['','## Promotion and stopping decisions']
 for f in sorted((O/'configs').glob('*decision*.json'))+sorted((O/'metrics').glob('*gate*.json')):
  lines+=['',f'### {f.name}','```json',f.read_text(),'```']
 lines+=['','## Independent AI review and technical failures','Reviews are bounded read-only; availability is noncritical. Exact prompts, CLI, exits and output in reviews/. Technical failures/retry/skip records in decision_log.jsonl and experiment_registry.json. Source and epoch checkpoint integrity is rechecked before reporting completion.','',
 '## Recommendations, limitations and final-training recipe','Only a complete strict OOF policy passing frozen confirmation and compatible ensemble safeguards can be recommended for separate final-fit authorization. If dependencies missing, standalone conclusions remain valid but heterogeneous readiness pending. No final training or competition inference. If a policy fails, keep its negative evidence; no broad grid or logpolar revisit. No claims that robustness benchmarks reproduce real competition distribution. Single seed42 exploratory comparison does not establish seed variance reduction. Morphology and calibration checks are descriptive; class support matters.','',
 '## Reproduction','From X58 project root, use PATH=/home/andre/.local/bin:$PATH and UV_PROJECT_ENVIRONMENT=/home/andre/AN2DL-Challenge-2026/.venv; uv run --locked --no-sync python <wave5>/src/qualify.py; robust_fit.py qualify; robust_fit.py <policy> <fold> <seed>; bench.py bench <fold> <seed> <policies>; bench.py analyze <tag> <comma folds> <seed> <policies>; ensemble.py <tag> <comma folds> <seed> <policies>; controller.py. Outputs immutable once complete; resume from last atomic epoch only; existing Wave4 paths verified, no modification.','',
 '## Artifacts and review record',str(O), 'Full per-condition metrics, probability CSVs, training membership, checkpoint hashes and provenance under runs/ and metrics/. Exact protocol in configs/protocol.json; source hashes in transfer manifests. Model assistance GPT-6.2; actual independent CLI reviewer identity recorded only if available.']
 text='\n'.join(lines)+'\n';p=out/f'{stage}.md';p.write_text(text);tmp=O/'REPORT.md.tmp';tmp.write_text(text);tmp.rename(O/'REPORT.md')
 dash=['# Wave 5 morning dashboard','',f'Generated {now()} · {stage}',f'Controller phase: {r.get("phase","not started")} · elapsed {r.get("elapsed_s",0)/3600:.2f}h',f'GPU: {r.get("resources",{})}', '', '## Completed runs']
 gpu_s=0.;n=0
 for d in sorted((O/'runs').iterdir()):
  if (d/'metadata.json').exists():
   m=j(d/'metadata.json');gpu_s+=m['training_elapsed_s'];n+=1;dash.append(f'- {d.name}: clean F1 {m["metrics"]["weighted_f1"]:.5f}, macro {m["metrics"]["macro_f1"]:.5f}, {m["training_elapsed_s"]/60:.1f} min, final loss {m["final_loss"]:.5f}')
 dash += [f'New completed fits: {n}; total completed fit wall time {gpu_s/3600:.2f}h (includes validation/CPU preprocessing; not GPU kernel occupancy).',f'Registry completed/failed/skipped: '+str({k:sum(v.get("status")==k for v in reg.values()) for k in ("complete","failed","skipped")}), '', '## Primary results and confirmation']
 for f in sorted((O/'metrics').glob('*/analysis.json')):
  m=j(f);dash += [f'### {f.parent.name} — {m["n"]} rows, folds {m["folds"]}', '| Policy | Clean | Macro | Perm mean | Strong blur | Mixture | ECE |','|---|---:|---:|---:|---:|---:|---:|']
  for n,v in m['policies'].items():
   q=v['summary'];dash.append('| '+n+' | '+' | '.join(f'{q[k]:.5f}' for k in ('clean','macro','perm_mean','strong_blur','mix','ece'))+' |')
  for k,v in m['paired'].items():
   if k.endswith('_minus_baseline'):dash.append(f'- {k}: mix delta {v["conditions"]["mixture_A"]["delta"]:+.5f}, paired CI {v["conditions"]["mixture_A"]["ci95"]}.')
 dash+=['','## Decisions and compatible ensembles']
 for f in sorted((O/'metrics').glob('*gate*.json')):
  m=j(f);dash.append(f'- {f.name}: '+str({k:m[k] for k in ("selected","policy","promote","checks","mild_trigger") if k in m}))
 for f in sorted((O/'metrics').glob('*/heterogeneous.json')):
  for n,v in j(f).items():
   dash.append(f'- {f.parent.name}/{n}: '+(', '.join(f'{k}={q["weighted_f1"]:.5f}' for k,q in v['metrics'].items()) if v['status']=='verified' else str(v)))
 dash+=['','## Delivery and recommendations','All complete artifacts are staged for private SHA-256-verified Dell delivery; receipt files distinguish delivered from pending. No competition fit or inference authorized. A complete passing confirmation gate is required for recommending a new final-fit recipe. See REPORT.md for detailed class support, calibration, uncertainty, negative results, and dependencies.']
 (O/'MORNING_DASHBOARD.md').write_text('\n'.join(dash)+'\n')
 if stage in ('qualified','final'):
  # Only after Wave4 GPU handoff; append, never replace historical research.
  log=ROOT/'src/RESEARCH_LOG_X58.md';marker=f'### Wave 5 overnight — {stage} (2026-11-27)'
  if marker not in log.read_text():
   with log.open('a') as f:f.write('\n\n'+marker+'\n\n'+text+'\n')
 return p
def pack(stage):
 # Each new immutable archive includes completed results, excluding intermediate/activation caches.
 d=O/'transfer'/stage;d.mkdir(exist_ok=True);dest=d/'bundle.tar.gz'
 if dest.exists() and (d/'bundle.sha256').exists():return
 fs={}
 def add(p,n=None):
  if p.is_file():fs[n or str(p.relative_to(O))]=p
 for root in ['configs','src','qualification','metrics','reports','reviews','external','opus']:
  for p in sorted((O/root).rglob('*')):
   if p.is_file() and not any(x.endswith('.partial') for x in p.parts) and '__pycache__' not in p.parts and p.suffix not in ('.pyc',) and (root!='reviews' or (p.parent/'exit.json').exists()):add(p)
 for n in ('status.json','experiment_registry.json','decision_log.jsonl','REPORT.md','MORNING_DASHBOARD.md','reproduce.md'):add(O/n)
 for d0 in sorted((O/'runs').iterdir()):
  if (d0/'metadata.json').exists():
   for p in d0.iterdir():add(p)
 for f in (1,2,3,4):
  try:b,m=verify_baseline(f)
  except Exception:continue
  for n in ('metadata.json','config.json','history.json','ordinary.csv','training_membership.csv','evaluation_membership.csv'):add(b/n,'wave4_baseline/'+b.name+'/'+n)
 for p in sorted((O/'transfer').glob('*/dell_received.json')):add(p,'receipts/'+p.parent.name+'.json')
 # Snapshot mutable files before hashing; writer and report run serially in controller.
 # Receiver may publish new external files atomically; fs lists only completed files.
 manifest={n:sha(p) for n,p in fs.items()};dump(d/'transfer_manifest.json',manifest);tmp=dest.with_suffix('.partial')
 with tarfile.open(tmp,'w:gz',compresslevel=3) as tar:
  for n,p in fs.items():tar.add(p,arcname=n)
  tar.add(d/'transfer_manifest.json',arcname='transfer_manifest.json')
 tmp.rename(dest);s=d/'bundle.sha256.tmp';s.write_text(sha(dest)+'  bundle.tar.gz\n');s.rename(d/'bundle.sha256');print('PACKED',stage,len(fs),sha(dest),flush=True)
if __name__=='__main__':report(sys.argv[1]);pack(sys.argv[1])
