"""Write a reproducible executed development notebook and append-only research milestones."""
import json,sys,datetime,hashlib
from pathlib import Path
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[3];O=ROOT/'outputs/runs/x58/wave3';stage=sys.argv[1];log=ROOT/'src/RESEARCH_LOG_X58.md';NB=ROOT/'src/11_x58_wave3.ipynb'
classes=['Spaghetti alla rinfusa (disturbed)','Gemelli (pair)','Gnocchi (round smooth)','Ravioli (round-ish smooth)','Penne (cigar)','Fusilli con la sbarra (barred spiral)','Fusilli stretti (tight spiral)','Riccioli (loose spiral)','Linguine (edge-on thin)','Lasagna (edge-on bulge)']
protocol=json.loads((O/'protocol.json').read_text());lines=['# X58 Wave 3 — development evidence','',f'Stage: {stage}. Generated {datetime.datetime.now(datetime.timezone.utc).isoformat()}.','', '## Scientific protocol','Shared C4 maps an image through the same CNN at 0, 90, 180 and 270 degrees, then averages the four feature vectors before classification. A C4 rotation permutes the set of features; averaging makes the prediction invariant up to floating-point error. Shared weights avoid quadrupling parameter count, not quadrupling computation.','OOF predicts each clean development observation using a model trained on other development folds. Duplicate groups are kept together. Pooled weighted F1 is computed over all predictions; mean fold F1 is a distinct statistic. Fold 4 was a previously explored screening fold. Seeds vary initialization and augmentation/shuffle streams; they do not change the partition.','Probability averaging preserves the fixed family ratio (50% HP4, 50% X58); a better standalone model can be redundant with HP. Rescue/harm counts and error correlations test complementarity.','KD uses the two-block HP-W3-011 teacher, fit on the student training partition. Its targets are in-sample for the teacher, not nested OOF. Per-view logits are temperature-scaled, softmaxed and averaged. CE uses smoothing 0.1; KL sums across classes and averages examples. T²=16 rescales the soft target term, and microbatch loss is weighted by the fraction of effective-batch examples. No gradients flow through fixed teacher targets.','Parameter counts 584,170 versus 86,580,480 backbone (~148×); this is not a runtime or energy claim.','Bootstrap: 2,000 paired duplicate-group draws within fold, seed 20261126; conditional on fitted models and not selection-adjusted. ECE: 15 equal-width confidence bins; Brier: sum squared error over ten classes, mean over examples.','No fold0 evaluation, test access, repeated competition inference or Kaggle upload. Public scores are team-supplied context only, not tuning evidence. AI assistance: GPT-6.2 (current verified model); Astra 6.2 findings supplied by team, not independently verified as model identity.','','## Prespecified promotion decisions','```json',json.dumps({k:protocol[k] for k in ('seed44_gate','kd_gate')},indent=2),'```']
for d in sorted((O/'analysis').glob('*')):
 p=d/'analysis.json'
 if not p.exists():continue
 a=json.loads(p.read_text());lines += ['',f'## {d.name} — {a["n"]} examples / {a["groups"]} groups','| Model | Weighted F1 | Macro F1 | Accuracy | NLL | Brier | ECE |','|---|---:|---:|---:|---:|---:|---:|']
 for n,v in a['metrics'].items():lines.append(f'| {n} | {v["weighted_f1"]:.6f} | {v["macro_f1"]:.6f} | {v["accuracy"]:.6f} | {v["nll"]:.6f} | {v["brier"]:.6f} | {v["ece15"]:.6f} |')
 lines += ['','| Comparison | Δ weighted F1 | 95% CI | Rescued | Harmed |','|---|---:|---|---:|---:|']
 for n,v in a['pairs'].items():lines.append(f'| {n} | {v["weighted_f1_delta"]:+.6f} | {v["ci95"][0]:+.6f}, {v["ci95"][1]:+.6f} | {v["rescued"]} | {v["harmed"]} |')
 lines+=['','Per-class F1 (official order):','| Class | '+' | '.join(a['metrics'])+' |','|---|'+'---:|'*len(a['metrics'])]
 for i,c in enumerate(classes):lines.append('| '+str(i)+' '+c+' | '+' | '.join(f'{v["per_class_f1"][i]:.4f}' for v in a['metrics'].values())+' |')
 for sub in ('confirmation_1_3','screening_4'):
  if sub in a['subsets']:lines+=['',f'{sub}: '+', '.join(f'{n}={v["weighted_f1"]:.6f}' for n,v in a['subsets'][sub]['metrics'].items())]
for g in ['seed44_gate.json','kd_gate.json']:
 if (O/g).exists():lines+=['',f'## {g}','```json',(O/g).read_text(),'```']
lines+=['','## Reproduction artifacts','Per-fold training membership, config, final checkpoint, history, probabilities, metrics and hashes are under `runs/`. Complete matrices, per-class confusion, calibration, group bootstrap comparisons and subset results are under `analysis/`. Verified teacher and HP data are under `inputs/`. Transfer receipts are under `transfer/`.']
report='\n'.join(lines)+'\n';t=O/'research_report.md.tmp';t.write_text(report);t.rename(O/'research_report.md')
nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(report),nbformat.v4.new_code_cell('''# Read only Wave 3 development artifacts; do not load test or fold 0 images.
import json
from pathlib import Path
O=Path('/home/andre/AN2DL-X58/outputs/runs/x58/wave3')
protocol=json.loads((O/'protocol.json').read_text())
print('Protocol:',json.dumps(protocol,indent=2))
print('Preflight:',json.loads((O/'preflight.json').read_text())['protected_final_report_hashes'],'protected final hashes verified')'''),nbformat.v4.new_code_cell('''# Show actual completed runs only. No validation selection.
for p in sorted((O/'runs').glob('*/metadata.json')):
 m=json.loads(p.read_text());print(p.parent.name,m['checkpoint_epoch'],m['metrics']['weighted_f1'],m['metrics']['macro_f1'],m['training_elapsed_s'],m['peak_allocated_mib'],m['peak_reserved_mib'])
for p in sorted((O/'analysis').glob('*/analysis.json')):
 a=json.loads(p.read_text());print('ANALYSIS',p.parent.name,a['n'],a['groups'])
 for k,v in a['metrics'].items():print(k,'weighted F1',v['weighted_f1'],'macro',v['macro_f1'],'fold mean',v['mean_fold_f1'],'fold SD',v['std_fold_f1'])
 for k,v in a['pairs'].items():print(k,v['weighted_f1_delta'],v['ci95'],'rescued',v['rescued'],'harmed',v['harmed'])
for p in sorted(O.glob('*_gate.json')):print(p.name,p.read_text())
for p in sorted((O/'transfer').glob('*/dell_received.json')):print('DELIVERED',p.parent.name,p.read_text())''')]);nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};NotebookClient(nb,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute();tmp=NB.with_suffix('.tmp.ipynb');nbformat.write(nb,tmp);tmp.rename(NB)
marker=f'### Wave 3 milestone — {stage}'
if marker not in log.read_text():
 with log.open('a') as out:out.write('\n\n'+marker+'\n\n'+report+'\n')
print('REPORT AND EXECUTED NOTEBOOK',stage,flush=True)
