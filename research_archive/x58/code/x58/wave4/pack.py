"""Immutable stage bundle, explicit SHA256 manifest; no caches/test files."""
import json,sys,hashlib,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];O=ROOT/'outputs/runs/x58/wave4';stage=sys.argv[1];files={}
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def add(p,n):
 assert p.is_file() and n not in files;files[n]=p
def tree(p,n):
 for f in sorted(p.rglob('*')):
  if f.is_file():add(f,n+'/'+str(f.relative_to(p)))
for p in sorted((ROOT/'src/x58/wave4').glob('*.py')):add(p,'sources/'+p.name)
for n in ['protocol.json','selection_policy.json','baseline_confirmation_policy.json','audit.json','strict_manifest.csv','excluded_clean_development.csv','identity_spotcheck.csv','historical_replay.json','hp_strict_alignment.json','diagnostics.json','training_diagnostics_features.csv','class_conditional_descriptors.csv','diagnostic_robustness.csv','transform_qualification.json','resolution_rotation_diagnostic.csv','morphology_gallery.png']:
 add(O/n,n)
for n in ['pipeline.sh']:
 if (O/n).is_file():add(O/n,n)
for n in [stage+'.md',stage+'.ipynb']:add(O/'reports'/n,'report/'+n)
if stage=='diagnostics':tree(O/'astra','astra');tree(O/'hp_strict_protocol','hp_strict_protocol')
if stage!='diagnostics':
 for n in ['diagnostic_replay.json','spatial_probe.json','cuda_model_qualification.json','stress_results.json','screen_gate.json','confirmation_gate.json','decision.json','probe_failure.json']:
  if (O/n).exists():add(O/n,n)
 for n in ['diagnostic_predictions','probes','stress','analysis']:
  if (O/n).exists():tree(O/n,n)
 for d in sorted((O/'runs').glob('*')):
  if (d/'metadata.json').exists():tree(d,'runs/'+d.name)
 for p in sorted((O/'transfer').glob('*/dell_received.json')):add(p,'receipts/'+p.parent.name+'.json')
T=O/'transfer';T.mkdir(exist_ok=True);d=T/stage;d.mkdir(exist_ok=False);m={n:sha(p) for n,p in files.items()};mp=d/'transfer_manifest.json';mp.write_text(json.dumps(m,indent=2));tmp=d/'bundle.tar.gz.partial';dest=d/'bundle.tar.gz'
with tarfile.open(tmp,'w:gz') as t:
 for n,p in files.items():t.add(p,arcname=n)
 t.add(mp,arcname='transfer_manifest.json')
tmp.rename(dest);p=d/'bundle.sha256.tmp';p.write_text(sha(dest)+'  bundle.tar.gz\n');p.rename(d/'bundle.sha256');print('BUNDLE READY',stage,len(m),sha(dest),flush=True)
