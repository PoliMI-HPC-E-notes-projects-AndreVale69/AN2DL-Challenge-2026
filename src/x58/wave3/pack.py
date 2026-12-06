"""Create immutable archives with explicit relative file manifest. No caches/test data."""
import sys,json,hashlib,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];O=ROOT/'outputs/runs/x58/wave3'; W=ROOT/'outputs/runs/x58/wave2';mode=sys.argv[1]
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
files={}
def add(p,n):
 assert p.is_file() and n not in files;files[n]=p
def tree(p,n):
 for f in sorted(p.rglob('*')):
  if f.is_file():add(f,n+'/'+str(f.relative_to(p)))
for n in ['protocol.json','preflight.json']:add(O/n,n)
for p in sorted((ROOT/'src/x58/wave3').glob('*.py')):add(p,'sources/'+p.name)
if mode=='final_report':
 for p in [O/'research_report.md',ROOT/'src/11_x58_wave3.ipynb',O/'seed44_gate.json',O/'kd_gate.json',O/'qualification.json']:add(p,'report/'+p.name)
 for p in sorted((O/'transfer').glob('*/dell_received.json')):add(p,'receipts/'+p.parent.name+'.json')
elif mode in ('seed43','seed44'):
 n=int(mode[-2:]);tree(O/'analysis'/mode,'analysis/'+mode);add(O/'seed44_gate.json','seed44_gate.json')
 for f in (1,2,3):tree(O/'runs'/f'supervised_seed{n}_fold{f}',f'runs/supervised_seed{n}_fold{f}')
 d=W/'fixed'/f'shared_fold4_seed{n}';tree(d,f'prior_fold4/seed{n}/fixed');r=W/'raw'/f'shared_fold4_seed{n}'
 for k in ('config.json','history.json','last.pt','architecture_source.json','wave2_source.json'):add(r/k,f'prior_fold4/seed{n}/{k}')
else:
 assert mode in ('kd_screening','kd_oof');tree(O/'analysis'/mode,'analysis/'+mode);add(O/'kd_gate.json','kd_gate.json');add(O/'qualification.json','qualification.json')
 for f in ([4] if mode=='kd_screening' else [1,2,3]):
  tree(O/'runs'/f'kd_seed42_fold{f}',f'runs/kd_seed42_fold{f}');
  if mode=='kd_oof':tree(O/'runs'/f'supervised_seed42_fold{f}',f'runs/supervised_seed42_fold{f}')
  tree(O/'inputs'/f'teacher_fold{f}',f'teacher_provenance/fold{f}')
 if mode=='kd_screening':
  for n in ('supervised_seed42_fold4','supervised_seed42_fold4_qualification','kd_seed42_fold4_qualification'):tree(O/'runs'/n,'runs/'+n)
T=O/'transfer';T.mkdir(exist_ok=True);d=T/mode;assert not d.exists();d.mkdir();m={n:sha(p) for n,p in files.items()};mp=d/'transfer_manifest.json';mp.write_text(json.dumps(m,indent=2));tmp=d/'bundle.tar.gz.partial';dest=d/'bundle.tar.gz'
with tarfile.open(tmp,'w:gz') as t:
 for n,p in files.items():t.add(p,arcname=n)
 t.add(mp,arcname='transfer_manifest.json')
tmp.rename(dest);h=d/'bundle.sha256.tmp';h.write_text(sha(dest)+'  bundle.tar.gz\n');h.rename(d/'bundle.sha256');print('BUNDLE READY',mode,len(files),sha(dest),flush=True)
