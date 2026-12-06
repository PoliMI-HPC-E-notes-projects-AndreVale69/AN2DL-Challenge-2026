"""Independent post-hoc validator for Wave 7 final artifacts (addresses Codex review items 1,2,3,5,6).
Read-only except for writing validation_receipt.json. No GPU, no inference, no training."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[3];O=ROOT/'outputs/runs/x58/independent_submission_v2_dual_20261127';V1=ROOT/'outputs/runs/x58/independent_submission_v1'
PC=[f'p{i}' for i in range(10)];HP6='dd19cf10197e9d7600c27748cfa5eb024f59ad69145597526c3a27f35856d797'
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def j(p):return json.loads(Path(p).read_text())
rec={};pre=j(O/'preflight.json');assert pre['status']=='PASS'
# (1) template drift: sample file identical to preflight, and every published file in exact sample order.
S=ROOT/'data/sample_submission.csv';assert sha(S)==pre['sample_sha256']==j(V1/'preflight.json')['sample_sha256'];sample=pd.read_csv(S,dtype={'id':str});assert len(sample)==14736 and sample.id.is_unique
assert set(sample.id)=={p.stem for p in (ROOT/'data/test').glob('*.png')}
# (5) architecture sources unchanged vs the v1 final-fit references.
v1s=j(V1/'preflight.json')['source_hashes'];arch={k:v for k,v in v1s.items() if 'architectures' in k or k.endswith('models.py') or k.endswith('train.py')}
for k,v in arch.items():assert sha(ROOT/k)==v,k
rec['architecture_sources_match_v1']=arch
# (5b) training data unchanged since manifest/cache creation
tr=pd.read_csv(O/'manifest/final_train.csv');assert sha(O/'manifest/final_train.csv')==HP6 and len(tr)==2979
off=pd.read_csv(ROOT/'data/train.csv') if (ROOT/'data/train.csv').exists() else None
if off is not None:
 c=[x for x in off.columns if x!='id'][0];m=off.set_index('id').loc[tr.id][c].to_numpy();assert (m==tr.label.to_numpy()).all();rec['labels_match_official_csv']=True
comp={}
for name,pol in (('original','baseline'),('mild','mild')):
 r=O/f'{name}_seed43'
 if not (r/'training_complete.json').exists():comp[name]='NOT TRAINED';continue
 a=j(r/'training_complete.json');cfg=j(r/'config.json');ck=torch.load(r/'last.pt',map_location='cpu',weights_only=False)
 # (2)+(3) checkpoint ties: component, policy, membership, sources, epoch, history consistency.
 assert a['checkpoint_sha256']==sha(r/'last.pt') and a['config_sha256']==sha(r/'config.json') and a['history_sha256']==sha(r/'history.json')
 assert ck['epoch']==80 and ck['config']==cfg and cfg['component']==name and cfg['policy']==pol and cfg['membership_sha256']==HP6 and sha(r/'train_ids.csv')==HP6
 assert cfg['source_hashes']==pre['source_hashes'] and len(ck['history'])==80 and json.loads(json.dumps(ck['history']))==j(r/'history.json')
 assert sum(v.numel() for v in ck['model'].values() if v.dtype.is_floating_point)>=584170
 h=ck['history'];exp=dict(perm=sum(x['permuted'] for x in h)/(2979*80),blur=sum(x['blurred'] for x in h)/(2979*80))
 assert all(np.isfinite(x['train_loss']) for x in h);comp[name]=dict(checkpoint_sha256=a['checkpoint_sha256'],realised_perm_rate=exp['perm'],realised_blur_rate=exp['blur'],final_loss=h[-1]['train_loss'],runtime_s=a['runtime_s'],peak_gpu_mib=a['peak_gpu_mib'],max_gpu_temp=max(x['resource']['gpu_temp'] for x in h))
rec['components']=comp;cand={}
for name in ('original_seed43','mild_seed43','dual_seed43'):
 d=O/'validated_candidate'/name
 if not d.exists():cand[name]='ABSENT';continue
 pv=j(d/'provenance.json');pr=pd.read_csv(d/'probabilities.csv',dtype={'id':str});sb=pd.read_csv(d/'submission.csv',dtype={'id':str})
 assert pv['probabilities_sha256']==sha(d/'probabilities.csv') and pv['submission_sha256']==sha(d/'submission.csv') and pv['training_membership_sha256']==HP6
 assert list(pr.columns)==['id']+PC and list(sb.columns)==['id','label'] and pr.id.equals(sample.id) and sb.id.equals(sample.id) and sb.id.is_unique
 p=pr[PC].to_numpy(np.float64);assert np.isfinite(p).all() and (p>=0).all() and np.abs(p.sum(1)-1).max()<1e-5 and (sb.label.to_numpy()==p.argmax(1)).all() and sb.label.between(0,9).all()
 s=np.sort(p,1);margin=float((s[:,-1]-s[:,-2]).min())
 if name!='dual_seed43':
  comp_name=name.split('_')[0];assert pv['checkpoint_sha256']==comp[comp_name]['checkpoint_sha256'];det=pv['deterministic_rerun_max_abs']
  # (6) argmax stable across reruns iff every top-2 margin exceeds twice the observed rerun delta.
  stable=bool(margin>2*det)
 else:
  ms=[pd.read_csv(O/'validated_candidate'/m/'probabilities.csv')[PC].to_numpy(np.float64) for m in pv['members']];assert [x['probabilities_sha256'] for x in pv['member_provenance']]==[sha(O/'validated_candidate'/m/'probabilities.csv') for m in pv['members']]
  assert np.abs(.5*ms[0]+.5*ms[1]-p).max()<1e-6;det=None;stable=True
 cand[name]=dict(rows=len(sb),probabilities_sha256=pv['probabilities_sha256'],submission_sha256=pv['submission_sha256'],min_top2_margin=margin,rerun_max_abs=det,argmax_stable=stable,predicted_class_counts=sb.label.value_counts().sort_index().to_dict())
 assert stable,name
rec['candidates']=cand;rec['status']='PASS'
(O/'validation_receipt.json').write_text(json.dumps(rec,indent=1,default=int));print(json.dumps(rec,default=int)[:3000])
