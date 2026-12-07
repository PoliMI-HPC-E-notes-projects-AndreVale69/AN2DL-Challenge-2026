"""One-shot HP4 candidate preparation after the verified completed V2 transfer.
No polling, test-image access, inference or upload."""
import numpy as np,pandas as pd,torch
from dell_wave4_contract import ROOT,MAN,SPL,COLS,PC,template,clean,checked_probs,require,sha
from dell_wave6_audit_complete import verify_bundle
from dell_wave6_prepare_submission import approved_member,TRAIN,TEMPLATE,HPW,dell_member
from dell_wave7_release import O,MAIN,read,prepare,x58_member,verify_pins
from submission_validation import validate
from pathlib import Path
H=MAIN/'outputs/runs/hp/received_independent_submission_v2_20261126'
def hp4_member(ids):
    verify_bundle(H);r=read(H/'completion_report.json');a,b=approved_member(H,'hp',ids)
    for f,h in r['files_sha256'].items():
        if f!='training/last.pt':require(sha(H/f)==h,'HP4 completion hash '+f)
    p=read(H/'inference/provenance.json');c=read(H/'training/config.json');m=read(H/'training/metrics.json');q=H/'inference/probabilities.csv'
    ch=sha(H/'training/final.pt')
    require(p['member']=='hp' and p['scope']=='test' and p['approval_sha256']==sha(H/'test_inference_authorization.json') and p['training_approval_sha256']==sha(H/'final_training_authorization.json'),'approval')
    require(p['training_manifest_sha256']==c['training_manifest_sha256']==TRAIN and p['pretrained_sha256']==c['pretrained_sha256']==HPW and p['checkpoint_sha256s']==[ch] and a['final_checkpoint_sha256']==m['final_checkpoint_sha256']==ch,'HP4 provenance')
    require(c['blocks']==p['blocks']==4 and p['prefix_boundary']==8 and c['pooling']=='cls' and c['seed']==42 and c['epochs']==20 and c['train_count']==2985 and c['scope']=='final' and c['fold'] is None and c['precision']==p['precision']=='float32' and c['inference']=='C4 probability','HP4 exact recipe')
    require(c['model']['revision']=='7764ea0f912e53c92e82eb78a2a1631e92725fc8' and c['manifest_sha256']==MAN and c['split_sha256']==SPL,'HP4 base')
    ck=torch.load(H/'training/final.pt',map_location='cpu',weights_only=True);require(ck['epoch']==20 and ck['config']==c and sum(v.numel() for v in ck['state'].values())==28365322,'actual native HP4 checkpoint')
    require(m['frozen_unchanged'] and m['restoration_exact'],'HP4 train state')
    require(a['source_sha256']==b['source_sha256']==p['source_sha256']==c['source_sha256'],'HP4 source agreement')
    for f,h in p['source_sha256'].items():require(sha(H/'reproduction'/f)==h,'HP4 source '+f)
    require(p['class_order']==list(range(10)) and p['test_template_sha256']==TEMPLATE and p['probabilities_sha256']==sha(q) and p['view_logits_sha256']==sha(H/'inference/view_logits.npz') and not p['uploaded'],'HP4 inference')
    require(r['validation']['valid'] and r['validation']['rows']==len(ids) and validate(H/'validated_candidate/submission.csv',q)['valid'],'HP4 validated')
    require(pd.read_csv(q).id.equals(ids),'HP4 exact row order');pr=checked_probs(q,ids)
    with np.load(H/'inference/view_logits.npz',allow_pickle=False) as z:
        require(np.array_equal(z['ids'],ids.to_numpy(dtype=str)) and np.array_equal(z['class_order'],np.arange(10)) and np.array_equal(z['rotation_degrees'],[0,90,180,270]) and z['logits'].shape==(len(ids),4,10),'HP4 logit membership')
        require(np.allclose(torch.from_numpy(z['logits']).softmax(-1).mean(1).numpy(),pr,atol=1e-6,rtol=0),'HP4 aggregation replay')
    return pr,dict(member='hp4',checkpoint_sha256s=[ch],training_approval_sha256=p['training_approval_sha256'],approval_sha256=p['approval_sha256'],probabilities_sha256=sha(q),view_logits_sha256=p['view_logits_sha256'],source_hashes=p['source_sha256'],config_sha256=sha(H/'training/config.json'),completion_report_sha256=sha(H/'completion_report.json'),transfer_manifest_sha256=sha(H/'transfer_manifest.json'),environment=read(H/'environment.json'),release_validator_sha256=sha(Path(__file__)))
def main():
    if not (H/'completion_report.json').is_file() or not (H/'receipt.json').is_file():
        print('HP4 FINAL BUNDLE NOT READY; no polling or inference');return
    n=verify_pins();t=template();m={'hp4':hp4_member(t.id),'x58':x58_member(t.id),'dell':dell_member(t.id)}
    ranking=pd.read_csv(O/'hp4_development/comparison.csv').set_index('name')
    for name,w in [('hp4_x58_50',{'hp4':.5,'x58':.5}),('hp4_x58_dell_60_20_20',{'hp4':.6,'x58':.2,'dell':.2})]:
        ev=ranking.loc[name].to_dict();ev.update(artifact=str(O/'hp4_development/comparison.csv'),artifact_sha256=sha(O/'hp4_development/comparison.csv'),scope='complete dev OOF, conditional nominal intervals')
        prepare(name,w,m,ev)
    require(verify_pins()==n,'protected files changed')
if __name__=='__main__':main()
