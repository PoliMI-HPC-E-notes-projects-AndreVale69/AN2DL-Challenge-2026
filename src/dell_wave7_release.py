"""Fixed Wave7 probability assembly, no inference or upload."""
import json,os
from pathlib import Path
import numpy as np,pandas as pd,torch
from dell_wave4_contract import ROOT,MAN,SPL,COLS,PC,clean,template,checked_probs,require,sha,write_json
from dell_wave6_prepare_submission import hp_member,dell_member,TRAIN,TEMPLATE
from submission_validation import validate
O=ROOT/'outputs/runs/dell/wave7'
MAIN=ROOT.with_name(ROOT.name.removesuffix('-dell-modern-cnn-hybrid'))
X=MAIN/'outputs/runs/x58/received_independent_submission_v1_20261125'
G=ROOT/'outputs/runs/dell/wave6/complete_oof_final_grid'
def read(p):return json.loads(p.read_text())
def x58_member(ids,seed=42):
    r=X/f'seed_{seed}';q=X/f'validated_candidate/seed{seed}';receipt=X/f'transfer_receipts/seed{seed}.json'
    rec=read(receipt)
    for f,h in rec['files'].items():require(sha(X/f)==h,'X58 receipt '+f)
    c=read(r/'config.json');m=read(r/'training_complete.json');p=read(q/'provenance.json')
    require(c['seed']==m['seed']==p['seed']==seed and c['arch']=='multiview' and c['size']==128 and c['epochs']==m['epoch']==80 and c['parameters']==584170 and c['effective_batch']==64 and c['precision']=='fp32','X58 recipe')
    require(c['train_n']==m['train_n']==2985 and c['inner_n']==0 and c['validation_fold'] is None and c['checkpoint_selection']=='fixed epoch 80','X58 final scope')
    require(c['manifest_hashes']==p['manifest_hashes']=={'outputs/splits/split_v1.csv':SPL,'outputs/manifests/data_manifest_v1.csv':MAN},'X58 original metadata')
    require(sha(r/'train_ids.csv')==c['training_membership_sha256']==m['training_membership_sha256']==p['training_membership_sha256']==TRAIN and pd.read_csv(r/'train_ids.csv')[COLS].equals(clean()[COLS]),'X58 membership')
    require(sha(r/'last.pt')==m['checkpoint_sha256']==p['checkpoint_sha256'] and sha(r/'config.json')==m['config_sha256']==p['training_config_sha256'],'X58 checkpoint/config')
    ck=torch.load(r/'last.pt',map_location='cpu',weights_only=True)
    require(ck['epoch']==80,'X58 actual epoch')
    require(c['source_hashes']==p['source_hashes'],'X58 source agreement')
    # Read actual stable source from the original X58 machine (no training interruption).
    import subprocess,shlex
    paths=list(c['source_hashes'])
    cmd='cd /home/andre/AN2DL-X58 && sha256sum -- '+ ' '.join(shlex.quote(f) for f in paths)
    raw=subprocess.check_output(['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=5','andre@100.84.65.113',cmd],text=True,timeout=20)
    got={f:h for h,f in (line.split(maxsplit=1) for line in raw.splitlines())}
    require(got==c['source_hashes'],'X58 actual source hashes')
    require(p['policy']=='ordinary internal C4' and p['sample_sha256']==TEMPLATE and p['class_order']==list(range(10)) and p['valid'] and not p['uploaded'],'X58 inference provenance')
    f=q/'probabilities.csv';s=q/'submission.csv'
    require(sha(f)==p['probabilities_sha256'] and sha(s)==p['submission_sha256'],'X58 probability/submission hash')
    require(validate(s,f)['valid'],'X58 validation')
    require(pd.read_csv(f).id.equals(ids),'X58 exact order')
    return checked_probs(f,ids),dict(member=f'x58_seed{seed}',checkpoint_sha256s=[sha(r/'last.pt')],config_sha256=sha(r/'config.json'),source_hashes=got,probabilities_sha256=sha(f),receipt_sha256=sha(receipt),provenance_sha256=sha(q/'provenance.json'),environment=c['environment'])
def verify_pins():
    p=ROOT/'outputs/runs/dell/wave6/protected_sha256.json'
    d=read(p);require(all(sha(ROOT/f)==h for f,h in d.items()),'protected research files')
    return len(d)
def prepare(name,weights,members,evidence):
    dest=O/'prepared_candidates'/name
    require(not dest.exists(),'refuse overwrite '+str(dest))
    t=template();require(sha(ROOT/'data/sample_submission.csv')==TEMPLATE,'sample SHA')
    require(sum(weights.values())==1 and set(weights)<=set(members),'recipe')
    q=sum(w*members[k][0] for k,w in weights.items())
    require(q.shape==(14736,10) and np.isfinite(q).all() and (q>=0).all() and np.allclose(q.sum(1),1,atol=1e-5,rtol=0),'arithmetic')
    tmp=dest.with_name(dest.name+'.staging');tmp.mkdir(parents=True)
    d=pd.DataFrame(q,columns=PC);d.insert(0,'id',t.id);d.to_csv(tmp/'probabilities.csv',index=False)
    pd.DataFrame(dict(id=t.id,label=q.argmax(1))).to_csv(tmp/'submission.csv',index=False)
    rec=checked_probs(tmp/'probabilities.csv',t.id);require(np.allclose(rec,q,atol=1e-14,rtol=0),'serialized arithmetic')
    v=validate(tmp/'submission.csv',tmp/'probabilities.csv');require(v['valid'],'submission validation')
    v.update(submission_sha256=sha(tmp/'submission.csv'),probabilities_sha256=sha(tmp/'probabilities.csv'),arithmetic_max_abs=float(np.max(abs(rec-q))),uploaded=False)
    write_json(tmp/'submission_validation.json',v)
    write_json(tmp/'provenance.json',dict(status='READY_FOR_MANUAL_SUBMISSION',weights=weights,development=evidence,manifest_sha256=MAN,split_sha256=SPL,training_membership_sha256=TRAIN,template_sha256=TEMPLATE,class_order=list(range(10)),members={k:members[k][1] for k in weights},source_hashes={f:sha(ROOT/'src'/f) for f in ('dell_wave7_release.py','dell_wave6_prepare_submission.py','dell_wave4_contract.py','submission_validation.py')},validation=v,command='uv run --locked --no-sync python src/dell_wave7_release.py',limitations=['Fixed development-selected recipe; competition F1 unknown.','No inference, no Kaggle upload.']))
    tmp.rename(dest);print('READY',dest/'submission.csv',json.dumps(v),flush=True)
def main():
    n=verify_pins();t=template();members={'hp2':hp_member(t.id),'x58':x58_member(t.id),'dell':dell_member(t.id)}
    # Verify actual pinned HP/Dell approval source hashes against available source.
    for name,loc in [('hp2',ROOT/'outputs/runs/hp/received_independent_submission_v1_20261125'),('dell',ROOT/'outputs/runs/dell/independent_submission_v1')]:
        a=read(loc/'final_training_authorization.json');p=a.get('script_sha256',{})
        for f,h in p.items():
            src=ROOT/'src'/f
            if not src.exists():
                src=ROOT.with_name(ROOT.name.removesuffix('-dell-modern-cnn-hybrid')+'-consolidation')/'src'/f
            require(sha(src)==h,'pinned member source '+f)
        members[name][1]['source_hashes']=p
    ranking=pd.read_csv(G/'ensemble_candidates.csv').set_index('name')
    for name,weights,arm in [('hp2_x58_50',{'hp2':.5,'x58':.5},'hp_x58_equal'),('hp2_x58_dell_60_20_20',{'hp2':.6,'x58':.2,'dell':.2},'hp_x58_dell_60')]:
        ev=ranking.loc[arm].to_dict();ev.update(artifact=str(G/'ensemble_candidates.csv'),artifact_sha256=sha(G/'ensemble_candidates.csv'),scope='complete dev OOF, folds 1–4')
        prepare(name,weights,members,ev)
    require(verify_pins()==n,'protected files changed')
if __name__=='__main__':main()
