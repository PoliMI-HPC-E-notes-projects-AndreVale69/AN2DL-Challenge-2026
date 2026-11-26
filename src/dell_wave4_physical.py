"""Independent 36-feature classifier; exact original feature extractor.
Final fitting is gated by the same approved selection contract.
"""
import argparse,json,time,resource
from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from dell_wave4_contract import ROOT,PC,MAN,SPL,clean,selection,template,approval,require,sha,write_json
from galaxy_features import extract_features
W=ROOT/'outputs/runs/dell/wave4'
F=W.parent/'wave2/frozen_cross_backbone_oof'
def features(ids,scope,cols):
    rows=[]
    for id in ids:
        with Image.open(ROOT/'data'/('test' if scope=='test' else 'train')/f'{id}.png') as im:x=np.array(im.convert('RGB'))
        a=extract_features(x);rows.append([a[c] for c in cols])
    x=np.asarray(rows,dtype=np.float64);require(np.isfinite(x).all(),'nonfinite descriptors');return x
def predict(x,z):
    require(np.array_equal(z['classes'],np.arange(10)),'class order')
    l=((x-z['mean'])/z['scale'])@z['coef'].T+z['intercept'];l-=l.max(1,keepdims=True);p=np.exp(l);return p/p.sum(1,keepdims=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['benchmark','train','infer']);p.add_argument('--scope',choices=['development','outer','final','test'],default='development');p.add_argument('--approval');p.add_argument('--approval-sha256');p.add_argument('--manifest');p.add_argument('--manifest-sha256');p.add_argument('--checkpoint');p.add_argument('--output',required=True);p.add_argument('--limit',type=int,default=64);a=p.parse_args();out=Path(a.output);require(not out.exists(),'refuse overwrite')
    cols=json.loads((F/'config.json').read_text())['scalar_columns'];require(len(cols)==36,'descriptor count')
    if a.action=='benchmark':
        require(a.scope=='development','benchmark scope');d=clean().query('fold == 4').iloc[:a.limit].reset_index(drop=True);path=F/'physical/fold4_checkpoint.npz'
    else:
        cfg=approval(a.approval,a.approval_sha256,a.scope);require('physical' in cfg['models'],'model not approved')
        if a.action=='train':
            require(a.scope in ('outer','final') and (a.scope!='final' or 'physical' in cfg['weights']) and cfg['training_manifest_sha256'][a.scope]==a.manifest_sha256,'training manifest not approved')
            d=selection(a.manifest,a.manifest_sha256,a.scope);t=time.perf_counter();x=features(d.id,'train',cols);sc=StandardScaler().fit(x);clf=LogisticRegression(C=1.,solver='lbfgs',max_iter=1000,random_state=42).fit(sc.transform(x),d.label)
            out.mkdir(parents=True);d.to_csv(out/'train_ids.csv',index=False);np.savez(out/'checkpoint.npz',coef=clf.coef_,intercept=clf.intercept_,mean=sc.mean_,scale=sc.scale_,classes=clf.classes_)
            write_json(out/'config.json',dict(member='physical',scope=a.scope,training_manifest_sha256=a.manifest_sha256,approval_sha256=a.approval_sha256,checkpoint_sha256=sha(out/'checkpoint.npz'),columns=cols,feature_source_sha256=sha(ROOT/'src/galaxy_features.py'),seconds=time.perf_counter()-t));return
        require(a.scope in ('outer','test'),'inference scope');path=Path(a.checkpoint);c=json.loads((path.parent/'config.json').read_text());train_scope='outer' if a.scope=='outer' else 'final';expected=cfg['training_manifest_sha256'][train_scope]
        require(c['scope']==train_scope and c['training_manifest_sha256']==expected and c['approval_sha256']==cfg.get('training_approval_sha256',{}).get(train_scope,a.approval_sha256) and c['checkpoint_sha256']==sha(path) and c['columns']==cols and c['feature_source_sha256']==sha(ROOT/'src/galaxy_features.py'),'checkpoint provenance')
        d=template()[['id']] if a.scope=='test' else clean().query('fold == 0').reset_index(drop=True)
    t=time.perf_counter();q=predict(features(d.id,a.scope,cols),np.load(path,allow_pickle=False));dt=time.perf_counter()-t;rt=dict(seconds=dt,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    if a.action=='benchmark':
        old=pd.read_csv(F/'physical/oof.csv').set_index('id').loc[d.id,PC].to_numpy();rt.update(max_probability_delta=float(np.max(abs(q-old))),estimated_14736_seconds=dt*14736/len(d));require(np.allclose(q,old,atol=1e-6),'replay mismatch')
    out.mkdir(parents=True);d[PC]=q;d.to_csv(out/'probabilities.csv',index=False)
    if a.action!='benchmark':rt.update(member='physical',scope=a.scope,training_manifest_sha256=expected,approval_sha256=a.approval_sha256,checkpoint_sha256s=[sha(path)],probabilities_sha256=sha(out/'probabilities.csv'))
    write_json(out/'provenance.json',rt);print(rt)
if __name__=='__main__':main()
