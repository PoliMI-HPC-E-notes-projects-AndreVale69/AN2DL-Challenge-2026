"""Central deterministic probability integration across native hardware backends.
Development OOF verification requires full IDs and fold/group metadata.
Outer/test require exact approved config hash and authorized scope.
No image reads, training, or Kaggle upload in this program.
"""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from dell_wave4_contract import clean,template,checked_probs,approval,require,sha,PC,write_json
from submission_validation import validate
from sklearn.metrics import f1_score,classification_report,confusion_matrix
def main():
    p=argparse.ArgumentParser();p.add_argument('--scope',choices=['development','outer','test'],required=True);p.add_argument('--config',required=True);p.add_argument('--config-sha256');p.add_argument('--member',action='append',nargs=3,metavar=('NAME','CSV','PROVENANCE'),required=True);p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output);require(not out.exists(),'refuse overwrite');cfg=json.loads(Path(a.config).read_text())
    if a.scope!='development':cfg=approval(a.config,a.config_sha256,a.scope)
    w=cfg['weights'];require(all(v>=0 and np.isfinite(v) for v in w.values()) and np.isclose(sum(w.values()),1),'weights')
    require(len(a.member)==len(w) and set(v[0] for v in a.member)==set(w),'member names must match config exactly')
    d=template()[['id']] if a.scope=='test' else clean().query('fold != 0' if a.scope=='development' else 'fold == 0').reset_index(drop=True)
    probs=[];sources={}
    for n,path,meta in a.member:
        m=json.loads(Path(meta).read_text());require(m.get('scope')==a.scope and m.get('probabilities_sha256')==sha(path),'member export scope/hash mismatch')
        if a.scope!='development':
            require(m.get('approval_sha256')==a.config_sha256 and m.get('member')==n,'member approval/name mismatch')
            require(m.get('training_manifest_sha256')==cfg['training_manifest_sha256']['final' if a.scope=='test' else 'outer'],'member training manifest mismatch')
            require(bool(m.get('checkpoint_sha256s')),'missing checkpoint identities')
        q=checked_probs(path,d.id,d if a.scope!='test' else None);probs.append(w[n]*q);sources[n]=dict(weight=w[n],probabilities_sha256=sha(path),provenance_sha256=sha(meta),metadata=m)
    q=np.sum(probs,axis=0);require(np.allclose(q.sum(1),1,atol=1e-5),'ensemble normalization')
    out.mkdir(parents=True);f=d.copy();f[PC]=q;f['pred']=q.argmax(1);f.to_csv(out/'probabilities.csv',index=False)
    result=dict(scope=a.scope,config_sha256=sha(a.config),members=sources,probabilities_sha256=sha(out/'probabilities.csv'),uploaded=False)
    if a.scope=='test':
        sub=pd.DataFrame(dict(id=d.id,label=q.argmax(1)));sub.to_csv(out/'submission.csv',index=False);result['validation']=validate(out/'submission.csv',out/'probabilities.csv')
    else:
        y=d.label;pred=q.argmax(1);result.update(weighted_f1=f1_score(y,pred,average='weighted'),macro_f1=f1_score(y,pred,average='macro'),per_class=classification_report(y,pred,labels=np.arange(10),output_dict=True,zero_division=0),confusion=confusion_matrix(y,pred,labels=np.arange(10)).tolist())
    write_json(out/'provenance.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('members','per_class','confusion')},indent=2))
if __name__=='__main__':main()
