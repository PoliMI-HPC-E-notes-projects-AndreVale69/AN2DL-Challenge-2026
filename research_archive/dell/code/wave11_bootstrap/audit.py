"""Read-only provenance audit. No inference or training."""
from pathlib import Path
import json,hashlib,os,time
R=Path.cwd()
D=R/'outputs/runs/dell'
W=D/'wave10_autonomous_campaign_20261128'
O=D/'wave11_foundation_optimization_20261128'
M=R.parent/'AN2DL-Challenge-2026/outputs/runs'
def sha(f):
    with f.open('rb') as x:return hashlib.file_digest(x,'sha256').hexdigest()
def check(p,files):
    out=dict(total=len(files),verified=0,errors=[])
    for name,digest in files.items():
        f=p/name
        try:
            if not f.is_file() or sha(f)!=digest:out['errors'].append(name)
            else:out['verified']+=1
        except OSError as e:out['errors'].append(f'{name}: {e}')
    return out
def shalist(p):
    return {n.removeprefix('./'):d for d,n in (l.split(maxsplit=1) for l in p.read_text().splitlines() if l)}
def jsonload(p):return json.loads(p.read_text())
def put(p,data):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');os.replace(tmp,p)
audit={'protocol_sha256':sha(O/'PROTOCOL.md'),'timestamp':time.time(),'wave10':{},'hp':{},'x58':{}}
assert audit['protocol_sha256']=='84018b4b892909cf9719671e41f14f97e9754a0ab830bf5097220b9c7dc9eac0'
d=jsonload(W/'EXPERIMENT_REGISTRY.json')
for candidate,v in d.items():
    if not isinstance(v,dict):continue
    for scope,r in v.get('runs',{}).items():
        if r.get('state')!='complete':continue
        p=Path(r['out']) if r.get('out') else W/'continuation/runs'/candidate/scope
        cm=p/'completion.json'
        if cm.exists():
            rec=jsonload(cm)
            ck=check(p,rec.get('files',{}));ck['completion_sha256']=sha(cm)
            ck['registry_completion_matches']=ck['completion_sha256']==r.get('completion_sha256',ck['completion_sha256'])
            audit['wave10'][candidate+':'+scope]=ck
        else:
            audit['wave10'][candidate+':'+scope]={'unverified_completion':str(cm)}
# Pin the exact archived code release and existing submissions.
s=W/'continuation/source/009f1c2b5151db0f'
audit['wave10_source']={x.name:sha(x) for x in s.iterdir() if x.is_file()}
audit['wave10_submissions']={str(f.relative_to(W)):sha(f) for f in W.rglob('submission.csv')}
for machine,dirname in [('hp','received_wave11_data_centric_20261128'),('x58','received_wave9_resgc4_confirmation_20261128')]:
    p=M/machine/dirname
    for f in sorted(p.glob('*/receipt.json')):
        q=f.parent; receipt=jsonload(f)
        if (q/'transfer_manifest.json').is_file(): mf=jsonload(q/'transfer_manifest.json')
        elif (q/'SHA256SUMS').is_file():mf=shalist(q/'SHA256SUMS')
        else: continue
        # Partial milestone receipts and final archive remain distinct.
        a=check(q,mf);a['receipt']=receipt;a['milestone']=q.name
        audit[machine][q.name]=a
        print(machine,q.name,a['verified'],a['total'],'errors',len(a['errors']),flush=True)
        put(O/'AUDIT.json',audit)
for key,x in audit['wave10'].items():
    if 'errors' in x and x['errors']:print('W10 HASH FAILURE',key,x['errors'],flush=True)
audit['wave10_complete_verified_runs']=sum(1 for x in audit['wave10'].values() if x.get('verified',0)>0 and not x['errors'] and x['registry_completion_matches'])
audit['archived_competition_rules_sha256']=sha(D/'wave12_adaptation_integration_20261128/provenance/kaggle_rules.json')
audit['archived_logbook_sha256']=sha(D/'wave12_adaptation_integration_20261128/provenance/logbook_check.md')
put(O/'AUDIT.json',audit)
print('AUDIT COMPLETE',audit['wave10_complete_verified_runs'],flush=True)
