"""Prepare a DRAFT candidate and test central integration without outer/test inference."""
import json,hashlib,subprocess,sys,tempfile
from pathlib import Path
import pandas as pd,numpy as np
from dell_wave4_contract import ROOT,MAN,SPL,PC,clean,template,sha,checked_probs,approval,write_json
from submission_validation import validate
W=ROOT/'outputs/runs/dell/wave4'
def main():
    d=clean();dev=d[d.fold!=0];full_hash=hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()
    draft=dict(status='DRAFT_NOT_AUTHORIZED',authorized_scopes=[],split_sha256=SPL,manifest_sha256=MAN,training_manifest_sha256={'outer':sha(W/'clean_development.csv'),'final':full_hash},training_policy='conservative original clean only; no corrected grey; explicit approved manifest',primary_metric='weighted_f1',weights={'hp':1.0},outer_candidates={'hp_only':{'hp':1.},'hp_dell_70':{'hp':.7,'dell':.3},'hp_dell_physical_80':{'hp':.8,'dell':.1,'physical':.1}},decision_rule={'min_weighted_gain':.005,'macro_non_decrease':True,'paired_group_bootstrap_lower_bound_positive':True,'fallback':'hp_only','note':'draft thresholds chosen before any Wave4 outer evaluation; team may review once before approval'},models={'hp':dict(model='DINOv2 ViT-B/14',checkpoint_sha256='0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73',license='Apache-2.0',seeds=[42],epochs=20,blocks=1,pooling='cls',views=4,aggregation='prob',training_views='random C4',resolution=224,normalization='ImageNet mean/std',batch=32,backbone_lr=3e-5,head_lr=.001,weight_decay=.01,dropout=.1,warmup_epochs=2,schedule='per-update cosine'), 'dell':dict(model='tf_efficientnetv2_s.in1k',checkpoint_sha256='b8a4b5462df66612e3c0e63781f73f7890ccdac8bcd950b4fc0ba0c0f29bda1f',license='Apache-2.0',seeds=[42,43,44],epochs=12,views=8,aggregation='prob',trainable='last block group, conv_head, bn2 affine and 128 GELU MLP',training_views='single',resolution=224,normalization='mean/std .5',batch=16,backbone_lr=3e-5,head_lr=.001,weight_decay=.01,dropout=.3,schedule='two epoch warmup, cosine floor .1'), 'physical':dict(model='36-feature L2 logistic regression',C=1.,seed=42,normalization='training-only StandardScaler')},test_template_sha256=sha(ROOT/'data/sample_submission.csv'),limitation='outer fold0 has prior historical evaluation; not pristine; pending HP seed and complete X58 artifacts; no approval implied')
    write_json(W/'final_training_config.json',draft);write_json(W/'outer_evaluation_config.json',draft)
    # Only development predictions: verify real ensemble by independent central path.
    p=W/'development_replay';p.mkdir(exist_ok=False);weights={'hp':.7,'dell':.3};write_json(p/'config.json',{'weights':weights})
    args=[]
    for n,file in [('hp','hp2'),('dell','dell')]:
        src=W/'oof_v1'/f'{file}.csv';m=p/f'{n}_provenance.json';write_json(m,dict(scope='development',probabilities_sha256=sha(src),audit_sha256=sha(W/'model_provenance.json')));args.extend(['--member',n,str(src),str(m)])
    subprocess.run([sys.executable,str(ROOT/'src/final_inference.py'),'--scope','development','--config',str(p/'config.json'),*args,'--output',str(p/'merged')],check=True)
    q=checked_probs(p/'merged/probabilities.csv',dev.id,dev.reset_index(drop=True));old=checked_probs(W/'oof_v1/hp_dell_70.csv',dev.id,dev.reset_index(drop=True));assert np.allclose(q,old,atol=1e-12)
    checks={'development_ensemble_max_abs_delta':float(np.max(abs(q-old))),'sample_template_format':validate(ROOT/'data/sample_submission.csv'),'no_test_predictions_created':True}
    for scope in ('outer','final','test'):
        try:approval(W/'final_training_config.json',sha(W/'final_training_config.json'),scope)
        except ValueError:checks['draft_blocks_'+scope]=True
        else:raise AssertionError('authorization gate failed')
    # Negative tests: development-only fixture, no test image or predictions.
    with tempfile.TemporaryDirectory() as td:
        z=Path(td)/'fixture.csv';a=pd.read_csv(W/'oof_v1/hp2.csv')
        for name,b in [('duplicate',pd.concat([a.iloc[:-1],a.iloc[:1]])),('missing',a.iloc[:-1]),('nan',a.assign(p0=np.nan)),('non_normalized',a.assign(p0=a.p0+1)),('wrong_class_order',a[[*a.columns[:5],*reversed(PC)]])]:
            b.to_csv(z,index=False)
            try:checked_probs(z,dev.id,dev.reset_index(drop=True))
            except (ValueError,KeyError):checks['reject_'+name]=True
            else:raise AssertionError('accepted '+name)
    write_json(W/'submission_contract_smoke.json',checks);print(checks)
if __name__=='__main__':main()
