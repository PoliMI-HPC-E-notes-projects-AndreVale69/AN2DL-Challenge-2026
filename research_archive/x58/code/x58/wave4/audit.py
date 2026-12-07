"""Rebuild strict development membership from Astra's verified administrative ledger. Never decode fold 0."""
import sys,json,hashlib,subprocess,platform
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src/x58/wave3'));sys.path.insert(0,str(ROOT/'src/x58/wave2'));sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd,torch
from scipy import ndimage as nd
from PIL import Image
from fit import train,metrics,align,config as reference_config
O=ROOT/'outputs/runs/x58/wave4'; A=O/'astra'; COL=['id','label','fold','group']; PC=[f'p{i}' for i in range(10)]
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def j(p):return json.loads(Path(p).read_text())
def dump(p,m):train.dump(p,m)
def manifest():
 m=pd.read_csv(ROOT/list(train.HASHES)[1]);s=pd.read_csv(ROOT/list(train.HASHES)[0]);assert all(sha(ROOT/n)==h for n,h in train.HASHES.items());assert m.id.is_unique and s.id.is_unique;d=m.loc[m.fold.between(1,4)&~m.grey&~m.blank&m.overlay_decision.eq('clean'),COL].copy();assert len(d)==2382
 led=pd.read_csv(A/'manifests/duplicate_veto_dev.csv',dtype={'guard_folds':str});assert led.id.is_unique;d=d.merge(led,on='id',validate='one_to_one');assert len(d)==2382;d['eligible_family']=d.guard_folds.eq(d.fold.astype(str));strict=d[d.eligible_family].copy();conflicts=strict.groupby('safety_guard').label.transform('nunique')>1;strict=strict[~conflicts].copy();assert len(strict)==2104 and strict.safety_guard.nunique()==2097 and strict.groupby('safety_guard').fold.nunique().max()==1
 # Astra's original roles and labels, and all four exact memberships must match independently.
 strict=strict.sort_values('id').reset_index(drop=True);assert strict.groupby('fold').size().tolist()==[515,531,533,525]
 for f in range(1,5):
  a=pd.read_csv(A/'manifests'/f'pilot_fold{f}.csv').sort_values('id').reset_index(drop=True);assert a[COL].equals(strict[COL]) and np.array_equal(a.guard,strict.safety_guard) and np.array_equal(a.role_in_pilot,np.where(strict.fold.eq(f),'evaluation','training'))
 return d,strict

def pair_checks():
 # Independently spot-check original native-resolution texture identity on development links only.
 # Unmasked verification is supportive, not a replacement for Astra's masked firewall.
 l=pd.read_csv(A/'tables/duplicate_signal_train123.csv');m=pd.read_csv(ROOT/list(train.HASHES)[1],usecols=['id','fold']).set_index('id');l=l[l.strong & l.d4.eq(0)];l=l[l.a.map(m.fold).isin([1,2,3])&l.b.map(m.fold).isin([1,2,3])].head(24);out=[]
 def signal(id):
  assert m.loc[id,'fold'] in (1,2,3);x=np.asarray(Image.open(ROOT/'data/train'/f'{id}.png').convert('RGB'),dtype=np.float32).mean(-1);return x-nd.gaussian_filter(x,1.5)
 for r in l.itertuples():
  a,b=signal(r.a),signal(r.b);rr=[]
  for y in (32,96,160,224):
   for x in (32,96,160,224):
    u=a[y-16:y+16,x-16:x+16].ravel();v=b[y-16:y+16,x-16:x+16].ravel();u=u-u.mean();v=v-v.mean();rr.append(float(u@v/(np.linalg.norm(u)*np.linalg.norm(v)+1e-9)))
  out.append(dict(a=r.a,b=r.b,tiles_ge_065=sum(v>=.65 for v in rr),max_r=max(rr),astra_native_tiles=int(r.native_tiles)))
 pd.DataFrame(out).to_csv(O/'identity_spotcheck.csv',index=False);return {'pairs':len(out),'at_least_3_native_tiles_ge_065':sum(r['tiles_ge_065']>=3 for r in out),'scope':'identity-only dev folds 1–3; unmasked independent spot-check, no threshold retuning; no locked images decoded'}

def historical(d,strict):
 W=ROOT/'outputs/runs/x58/wave3/analysis/seed43';res={}
 for n in ['hp4','seed42','seed43','hp4_x58_42','hp4_x58_42_43']:
  a=pd.read_csv(W/f'{n}.csv');assert a.id.is_unique and len(a)==2382;v=a.set_index('id').loc[d.id].reset_index();assert v[COL].equals(d[COL].reset_index(drop=True));res[n]={}
  for k,rows in [('historical',d),('strict_subset',strict)]:
   v=a.set_index('id').loc[rows.id].reset_index();p=v[PC].to_numpy();y=rows.label.to_numpy();pr=p.argmax(1);f=metrics(y,p);f.update(errors=int((y!=pr).sum()),confusion_0_7=int(((y==0)&(pr==7)|((y==7)&(pr==0))).sum()),confusion_6_7=int(((y==6)&(pr==7)|((y==7)&(pr==6))).sum()));res[n][k]=f
 dump(O/'historical_replay.json',res);return res
if __name__=='__main__':
 assert all(sha(A/n)==h for n,h in j(A/'selected_manifest.json').items());c=reference_config();d,s=manifest();s.to_csv(O/'strict_manifest.csv',index=False);d[~d.id.isin(s.id)].to_csv(O/'excluded_clean_development.csv',index=False);checks=pair_checks();res=historical(d,s)
 x=ROOT/'outputs/runs/x58/independent_submission_v1';m=j(x/'completion_report.json');assert all(sha(x/n)==h for n,h in m['hashes'].items());w=ROOT/'outputs/runs/x58/wave2';assert all(sha(ROOT/n)==h for n,h in j(w/'source_manifest.json').items());p=ROOT/'outputs/runs/x58/wave3/transfer';protected={}
 for name in ['seed43','kd_screening','final_report']:
  r=j(p/name/'dell_received.json');assert sha(p/name/'bundle.tar.gz')==r['archive_sha256'];protected[name]=r['archive_sha256']
 audit=dict(status='PASS',revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip(),python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,manifest_hashes=train.HASHES,strict_manifest_sha256=sha(O/'strict_manifest.csv'),n=len(s),groups=int(s.safety_guard.nunique()),fold_counts={int(k):int(v) for k,v in s.fold.value_counts().items()},excluded=len(d)-len(s),excluded_locked_related=int(d.guard_folds.str.contains('0').sum()),astra_files=len(j(A/'selected_manifest.json')),protected_submission_files=len(m['hashes']),protected_wave3_archives=protected,identity_spotcheck=checks,baseline_config=c,historical_reference_caveat='Historical predictions restricted to strict IDs, not retrained on strict protocol. Retained families are isolated but HP and old CNN used additional embargoed training rows; not a matched architecture comparison.')
 dump(O/'audit.json',audit);print('AUDIT',json.dumps({k:audit[k] for k in ['n','groups','fold_counts','excluded','excluded_locked_related','identity_spotcheck']}));print('REPLAY',[(n,[(k,round(v['weighted_f1'],6),v['errors'],v['confusion_0_7'],v['confusion_6_7']) for k,v in a.items()]) for n,a in res.items()])
