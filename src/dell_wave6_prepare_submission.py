"""Prepare fixed-weight candidate from already-authorized member probabilities.
No new test-image inference, no test statistics/selection, no Kaggle upload.
The independent member approvals remain unchanged; this is a new review candidate.
"""
import json,argparse
from pathlib import Path
import numpy as np,pandas as pd,torch
from dell_wave4_contract import ROOT,MAN,SPL,PC,COLS,clean,template,checked_probs,require,sha,write_json,approval
from dell_wave6_audit_complete import verify_bundle
from submission_validation import validate
O=ROOT/'outputs/runs/dell/wave6'
H=ROOT/'outputs/runs/hp/received_independent_submission_v1_20261125'
D=ROOT/'outputs/runs/dell/independent_submission_v1'
G=ROOT/'outputs/runs/dell/wave4/final_gate/complete_artifact_comparison_plan.json'
TRAIN='48439e7074be921727c30c9c71a156a9934572ab82d51dc30a0fa6bcb8aa09f9'
TEMPLATE='417de953194f8497793abf5952baac3ed0ac832570979b41af6a3a026a65a73d'
HPW='0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73'
def read(p):return json.loads(p.read_text())
def approved_member(path,expected,ids):
    t=path/'test_inference_authorization.json';tr=path/'final_training_authorization.json'
    a=approval(t,sha(t),'test');b=approval(tr,sha(tr),'final')
    require(a['weights']=={expected:1.} and b['weights']=={expected:1.},'independent member approval')
    require(sha(path/'final_train.csv')==TRAIN and pd.read_csv(path/'final_train.csv')[COLS].equals(clean()[COLS]),'exact approved full clean training membership')
    return a,b
def hp_member(ids):
    verify_bundle(H);r=read(H/'completion_report.json');a,b=approved_member(H,'hp',ids)
    for f,d in r['files_sha256'].items():
        if f=='training/last.pt':continue # optimizer checkpoint explicitly excluded from transfer
        require(sha(H/f)==d,'HP completion hash '+f)
    p=read(H/'inference/provenance.json');c=read(H/'training/config.json');m=read(H/'training/metrics.json');q=H/'inference/probabilities.csv'
    ck=H/'training/final.pt';ch=sha(ck)
    require(p['member']=='hp' and p['scope']=='test' and p['approval_sha256']==sha(H/'test_inference_authorization.json') and p['training_approval_sha256']==sha(H/'final_training_authorization.json'),'HP inference authorization')
    require(p['training_manifest_sha256']==TRAIN and p['pretrained_sha256']==HPW and p['checkpoint_sha256s']==[ch] and a['final_checkpoint_sha256']==ch and m['final_checkpoint_sha256']==ch,'HP provenance/checkpoint')
    require(c['blocks']==2 and c['pooling']=='cls' and c['seed']==42 and c['epochs']==20 and c['train_count']==2985 and c['training_manifest_sha256']==TRAIN and c['pretrained_sha256']==HPW,'HP model recipe')
    ckdata=torch.load(ck,map_location='cpu',weights_only=True);require(ckdata['epoch']==20 and ckdata['config']==c,'HP actual final checkpoint')
    require(p['class_order']==list(range(10)) and p['test_template_sha256']==TEMPLATE and p['probabilities_sha256']==sha(q) and p['view_logits_sha256']==sha(H/'inference/view_logits.npz'),'HP probability provenance')
    require(r['validation']['valid'] and r['validation']['rows']==len(ids) and validate(H/'validated_candidate/submission.csv',q)['valid'],'HP submission validation')
    pr=checked_probs(q,ids)
    with np.load(H/'inference/view_logits.npz',allow_pickle=False) as z:
        require(np.array_equal(z['ids'],ids.to_numpy(dtype=str)) and np.array_equal(z['class_order'],np.arange(10)) and np.array_equal(z['rotation_degrees'],[0,90,180,270]),'HP logits membership')
        l=z['logits'];require(l.shape==(len(ids),4,10) and np.isfinite(l).all(),'HP logits')
        rec=torch.from_numpy(l).softmax(-1).mean(1).numpy();require(np.allclose(rec,pr,atol=1e-6,rtol=0),'HP probability replay')
    return pr,dict(member='hp',approval_sha256=p['approval_sha256'],training_approval_sha256=p['training_approval_sha256'],checkpoint_sha256s=[ch],probabilities_sha256=sha(q),completion_report_sha256=sha(H/'completion_report.json'),transfer_manifest_sha256=sha(H/'transfer_manifest.json'))
def dell_member(ids):
    r=read(D/'completion_report.json');a,b=approved_member(D,'dell',ids);p=read(D/'test_dell/provenance.json')
    require(p['member']=='dell' and p['scope']=='test' and p['approval_sha256']==sha(D/'test_inference_authorization.json') and p['training_manifest_sha256']==TRAIN,'Dell authorization')
    require(p['class_order']==list(range(10)) and p['seeds']==[42,43,44],'Dell recipe')
    for seed,ck in zip(p['seeds'],p['checkpoint_sha256s']):
        f=D/f'seed_{seed}/last.pt';require(sha(f)==ck,'Dell checkpoint hash')
        m=read(f.parent/'training_complete.json');require(m['checkpoint_sha256']==ck and m['epoch']==12,'Dell completed seed')
    q=D/'test_dell/probabilities.csv';require(sha(q)==p['probabilities_sha256'],'Dell probability hash')
    f=D/'test_dell/per_seed_probabilities.npz';require(sha(f)==p['per_seed_probabilities_sha256'],'Dell seed probability hash')
    pr=checked_probs(q,ids)
    with np.load(f,allow_pickle=False) as z:
        require(np.array_equal(z['ids'],ids.to_numpy(dtype=str)) and np.array_equal(z['seeds'],[42,43,44]) and np.array_equal(z['class_order'],np.arange(10)),'Dell seed membership')
        x=z['probabilities'];require(x.shape==(3,len(ids),10) and np.isfinite(x).all() and np.allclose(x.sum(-1),1,atol=1e-5),'Dell seed probabilities')
        require(np.allclose(x.mean(0),pr,atol=1e-6,rtol=0),'Dell seed probability replay')
    return pr,dict(member='dell',approval_sha256=p['approval_sha256'],training_approval_sha256=sha(D/'final_training_authorization.json'),checkpoint_sha256s=p['checkpoint_sha256s'],probabilities_sha256=sha(q),completion_report_sha256=sha(D/'completion_report.json'))
def main():
    dest=O/'prepared_candidates/hp_dell_70';require(not dest.exists(),'refuse overwrite')
    require(sha(ROOT/'data/sample_submission.csv')==TEMPLATE,'official template')
    plan=read(G);weights=plan['weights']['hp_dell_70'];require(weights=={'hp':.7,'dell':.3},'fixed predeclared weights')
    # Candidate choice exclusively from development comparison, not competition data.
    ranking=pd.read_csv(O/'complete_oof_final_grid/ensemble_candidates.csv').set_index('name');require(ranking.loc['hp_dell_70','weighted_f1']>ranking.loc['hp_dell_equal','weighted_f1'],'development-only choice')
    t=template();h,hmeta=hp_member(t.id);d,dmeta=dell_member(t.id)
    probs=.7*h+.3*d;require(np.isfinite(probs).all() and np.allclose(probs.sum(1),1,atol=1e-5),'merged probabilities')
    dest.mkdir(parents=True)
    q=pd.DataFrame(probs,columns=PC);q.insert(0,'id',t.id);q.to_csv(dest/'probabilities.csv',index=False)
    pd.DataFrame(dict(id=t.id,label=probs.argmax(1).astype(int))).to_csv(dest/'submission.csv',index=False)
    v=validate(dest/'submission.csv',dest/'probabilities.csv')
    write_json(dest/'provenance.json',dict(status='PREPARED_FOR_MANUAL_REVIEW_NO_UPLOAD',authorization='Wave 6 user instruction to prepare existing approved member probability candidates; no new inference or upload',weights=weights,comparison_plan_sha256=sha(G),development_result_sha256=sha(O/'complete_oof_final_grid/ensemble_candidates.csv'),training_manifest_sha256=TRAIN,test_template_sha256=TEMPLATE,member_provenance=[hmeta,dmeta],validation=v,script_sha256=sha(Path(__file__)),limitations=['Development-based exploratory weights; competition F1 unknown.','Existing independent approvals are preserved; no automatic upload.']))
    print('PREPARED',str(dest),json.dumps(v),flush=True)
if __name__=='__main__':main()
