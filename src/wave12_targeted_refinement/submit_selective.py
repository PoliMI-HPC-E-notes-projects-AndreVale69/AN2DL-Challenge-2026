"""Prepare exactly one authorized S-next-6 submission. Preserve existing jobs."""
import os,sys,time,fcntl,subprocess,json
from pathlib import Path
ROOT=Path(os.environ['WAVE10_ROOT']).resolve()
RUN=ROOT/'outputs/runs/dell/wave11_foundation_optimization_20261128'
OUT=RUN/'final_selective_rgb_20261129'
REF=RUN/'next_refinement_20261129'
FINAL=RUN/'final_s_next'
sys.path[:0]=[str(RUN/'source'),str(ROOT/'src'),str(ROOT/'src/wave11_s_next')]
import numpy as np,pandas as pd,torch
import core as C,worker as W,robust as R,final_recipe as F,ensemble as E,scoring as S
import run as prior
from dell_wave4_contract import checked_probs
from submission_validation import validate
DESCRIPTION='S-next-6 | HP6 + full DINOv3 seed42, 50/50 arithmetic; selective soft RGB marginalization (p>=0.80), confidence-weighted D4 TTA.'
def status(stage,**v):
    p=OUT/'status.json';d=C.read(p);d.update(stage=stage,updated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**v);C.write(p,d);print(stage,json.dumps(v),flush=True)
def start_token(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
    except (OSError,IndexError):return None
def live(pid,token):
    try:
        a=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return token is not None and a[0]!='Z' and a[19]==token
    except (OSError,IndexError):return False
def preflight():
    C.check(C.read(REF/'status.json')['stage']=='queue_processed','refinement unfinished')
    c=C.read(REF/'contract.json');C.verify(REF/'PROTOCOL.md',c['protocol'])
    C.verify(ROOT/'src/wave12_targeted_refinement/run.py',c['source'])
    d=C.read(REF/'results.json')['results']['selective_rgb__arithmetic']
    C.check(d['promoted']==['robustness'] and all(d[k]['delta']>=-.002 and d[k]['standalone_delta']>=-.005 and d[k]['robustness']>=.015 and d[k]['ensemble_robustness']>0 for k in ('pooled','confirmation')),'selective policy not promoted')
    m,train,template,hp,config=prior.preflight()
    ck=FINAL/'training/final.pt';rec=C.read(FINAL/'training/training_complete.json')
    C.verify(ck,rec['sha256']);C.verify(FINAL/'training/config.json',rec['config_sha256'])
    C.check(C.read(FINAL/'training/config.json')==config and rec['exposure']==35748 and rec['updates']==1128,'final training mismatch')
    C.verify(FINAL/'training/final_train.csv',F.TRAIN);C.verify(FINAL/'training/final_membership_with_families.csv',F.FAMILY)
    s=FINAL/'S-next-1';prov=C.read(s/'provenance.json')
    C.check(prov['full_checkpoint_sha256']==rec['sha256'] and prov['training_manifest_sha256']==F.TRAIN and prov['template_sha256']==F.TEMPLATE,'ordinary inference provenance')
    C.verify(s/'probabilities.csv',prov['probabilities_sha256']);C.verify(s/'submission.csv',prov['sha256'])
    C.check(validate(s/'submission.csv',s/'probabilities.csv')==C.read(s/'validation.json'),'ordinary validation mismatch')
    ordinary=checked_probs(s/'probabilities.csv',template.id)
    ready=C.read(ROOT/'src/wave11_foundation/READY')['files']
    for n in ('core.py','worker.py','model.py','robust.py','ensemble.py','final_recipe.py','scoring.py'):C.verify(RUN/'source'/n,ready[n])
    contract=dict(protocol_sha256=C.sha(OUT/'PROTOCOL.md'),runner_sha256=C.sha(Path(__file__)),refinement_contract_sha256=C.sha(REF/'contract.json'),validation_sha256=C.sha(REF/'results.json'),training_manifest_sha256=F.TRAIN,family_sha256=F.FAMILY,template_sha256=F.TEMPLATE,checkpoint_sha256=rec['sha256'],ordinary_probability_sha256=prov['probabilities_sha256'],hp6_probability_sha256=C.sha(prior.H/'inference/probabilities.csv'),threshold=.8,aggregation='arithmetic',weights=[.5,.5],description=DESCRIPTION,competition='an2dl2627',one_upload_authorized=True)
    C.immutable(OUT/'contract.json',contract)
    return train,template,hp,ordinary,config,contract
def helper(train):
    p=OUT/'permutation_model.json';h=OUT/'permutation_digest.json'
    if h.exists():
        C.verify(p,C.read(h)['sha256']);d=C.read(p)
    else:
        def images():
            for j in range(0,len(train),32):yield from W.read_images(train.id.iloc[j:j+32],ROOT/'data/train')
        d=R.portable_fit(images())|dict(manifest_sha256=F.TRAIN,contract_sha256=C.sha(OUT/'contract.json'))
        C.write(p,d);C.write(h,dict(sha256=C.sha(p)))
    C.check(d['manifest_sha256']==F.TRAIN and d['contract_sha256']==C.sha(OUT/'contract.json') and d['replay_max_abs']<1e-10,'helper provenance')
    return d
def scan(template,model):
    ids=template.id.to_numpy(str);p=OUT/'posterior_scan.npz';meta=OUT/'posterior_scan.json'
    if meta.exists():
        d=C.read(meta);C.verify(p,d['sha256']);C.check(d['model_sha256']==C.sha(OUT/'permutation_model.json') and d['template_sha256']==F.TEMPLATE,'scan provenance')
        with np.load(p,allow_pickle=False) as a:
            C.check(np.array_equal(a['id'],ids),'scan IDs');return a['posterior']
    parts=[]
    for j in range(0,len(ids),32):
        raw=W.read_images(ids[j:j+32],ROOT/'data/test');parts.append(R.posterior_features(np.stack([R.features(im) for im in raw]),model))
        if j%512==0:status('posterior_scan',processed=min(j+32,len(ids)),total=len(ids))
    a=np.concatenate(parts);C.check(a.shape==(len(ids),6) and np.isfinite(a).all() and np.allclose(a.sum(1),1),'bad posterior')
    with C.atomic_file(p,'wb') as f:np.savez_compressed(f,id=ids,posterior=a)
    C.write(meta,dict(sha256=C.sha(p),model_sha256=C.sha(OUT/'permutation_model.json'),template_sha256=F.TEMPLATE))
    return a
def corrected(template,ordinary,config,contract,post,selected):
    idx=np.flatnonzero(selected);ids=template.id.to_numpy(str);out=ordinary.copy();cache=OUT/'corrected_batches';cache.mkdir(exist_ok=True)
    net=None;extract,_=C.historical()
    for j in range(0,len(idx),32):
        C.guard(OUT);ii=idx[j:j+32];rr=ids[ii];p=cache/f'{j:05}.npz';meta=p.with_suffix('.json')
        if meta.exists():
            d=C.read(meta);C.verify(p,d['sha256']);C.check(d['contract_sha256']==C.sha(OUT/'contract.json') and d['posterior_sha256']==C.sha(OUT/'posterior_scan.npz'),'batch contract')
            with np.load(p,allow_pickle=False) as a:
                C.check(np.array_equal(a['id'],rr),'batch ID mismatch');v=a['p']
        else:
            if net is None:net=prior.load_net(FINAL/'training/final.pt',contract['checkpoint_sha256'],config)
            raw=W.read_images(rr,ROOT/'data/test')
            bank=R.bank(net,raw,extract);v=R.outputs(bank,post[ii],'RGB')['soft_conf_tta']
            with C.atomic_file(p,'wb') as f:np.savez_compressed(f,id=rr,p=v)
            C.write(meta,dict(sha256=C.sha(p),contract_sha256=C.sha(OUT/'contract.json'),posterior_sha256=C.sha(OUT/'posterior_scan.npz')))
        C.check(v.shape==(len(ii),10) and np.isfinite(v).all() and np.allclose(v.sum(1),1,atol=1e-5),'correction probability invalid')
        out[ii]=v
        status('selective_inference',processed=min(j+32,len(idx)),selected=int(len(idx)))
    C.check(np.array_equal(out[~selected],ordinary[~selected]),'ordinary predictions changed outside selection')
    return out
def submit():
    receipt=OUT/'kaggle_submission_receipt.json';attempt=OUT/'kaggle_submission_attempt.json'
    if receipt.exists():
        C.check(C.read(receipt)['exit_code']==0,'previous submission failed');status('submitted',uploaded=True);return
    C.check(not attempt.exists(),'prior submission attempt exists; manual reconciliation required to avoid duplicate')
    # Check account and existing descriptions without exposing credentials; not used for training.
    cli=str(ROOT/'.venv/bin/kaggle')
    r=subprocess.run([cli,'competitions','submissions','an2dl2627','--format','json','--page-size','100'],capture_output=True,text=True,cwd=ROOT)
    C.check(r.returncode==0,'Kaggle CLI account/submissions check failed: '+r.stderr[-1000:])
    C.check(DESCRIPTION not in r.stdout,'matching Kaggle description already exists; no duplicate upload')
    p=OUT/'submission.csv';v=validate(p,OUT/'probabilities.csv');C.check(v==C.read(OUT/'validation.json'),'CSV revalidation failure')
    C.immutable(attempt,dict(competition='an2dl2627',description=DESCRIPTION,path=str(p.resolve()),sha256=v['sha256'],time=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    status('uploading',path=str(p.resolve()),description=DESCRIPTION)
    r=subprocess.run([cli,'competitions','submit','an2dl2627','-f',str(p.resolve()),'-m',DESCRIPTION],capture_output=True,text=True,cwd=ROOT)
    C.write(receipt,dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr,description=DESCRIPTION,sha256=v['sha256'],time=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    print('KAGGLE',r.stdout,r.stderr,flush=True)
    C.check(r.returncode==0,'Kaggle upload failed; no automatic retry')
    status('submitted',uploaded=True,receipt=str(receipt.resolve()))
def main():
    torch.set_num_threads(2)
    train,t,hp,ordinary,cfg,contract=preflight()
    status('fitting_permutation_predictor')
    model=helper(train);post=scan(t,model)
    mask=(post.max(1)>=.8)&(post.argmax(1)!=0)
    status('waiting_for_existing_XPU_jobs',selected=int(mask.sum()),total=len(t),predecessors=[int(a) for a in sys.argv[1:]])
    # Preserve the entire queued night program, not just a single variant.
    pids=[(int(a),start_token(int(a))) for a in sys.argv[1:]]
    while any(live(pid,token) for pid,token in pids):time.sleep(20)
    if mask.any():
        with C.LOCK.open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            status('selective_inference',processed=0,selected=int(mask.sum()))
            p=corrected(t,ordinary,cfg,contract,post,mask)
    else:p=ordinary
    mix=E.fixed_mix([hp,p],[.5,.5],False);ids=t.id
    C.atomic(OUT/'probabilities.csv',pd.DataFrame(mix,columns=C.PC).assign(id=ids)[['id',*C.PC]].to_csv(index=False))
    C.atomic(OUT/'submission.csv',pd.DataFrame({'id':ids,'label':mix.argmax(1)}).to_csv(index=False))
    v=validate(OUT/'submission.csv',OUT/'probabilities.csv')
    C.write(OUT/'validation.json',v)
    C.write(OUT/'provenance.json',dict(**contract,permutation_model_sha256=C.sha(OUT/'permutation_model.json'),posterior_scan_sha256=C.sha(OUT/'posterior_scan.npz'),corrected_images=int(mask.sum()),**v))
    status('ready',path=str((OUT/'submission.csv').resolve()),selected=int(mask.sum()),sha256=v['sha256'])
    submit()
if __name__=='__main__':
    try:main()
    except Exception as e:status('blocked',error=str(e));raise
