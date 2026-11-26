"""Shared final-stage contract. Metadata only unless explicitly authorized.
No automatic authorization, test-image reads, or Kaggle submission.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
MAN='99caedaf0b40c0588842b82c819d60d6e68b7edadf8b255e5c3b00b7721655b9';SPL='bad273c3a8f3e6e651359f2450c9636250bc3a6f0c0ec7e555d650e46e63c9db'
COLS=['id','label','fold','group'];PC=[f'p{i}' for i in range(10)]
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def clean(root=ROOT):
    root=Path(root);m=root/'outputs/manifests/data_manifest_v1.csv';s=root/'outputs/splits/split_v1.csv'
    require(sha(m)==MAN and sha(s)==SPL,'original split/manifest mismatch')
    d=pd.read_csv(m);q=pd.read_csv(s).set_index('id').loc[d.id]
    for k in ('label','group','fold','grey'):require(np.array_equal(d[k],q[k]),k+' mismatch')
    require(d.id.is_unique and d.groupby('group').fold.nunique().max()==1,'duplicate or crossing group')
    d=d[~d.grey&~d.blank&(d.overlay_decision=='clean')][COLS].sort_values('id').reset_index(drop=True)
    require(len(d)==2985 and sum(d.fold==0)==603 and sum(d.fold!=0)==2382,'clean data count')
    return d
def approval(path,digest,scope):
    require(path and digest,'explicit team-approved configuration and SHA-256 required')
    require(sha(path)==digest,'approval digest mismatch')
    a=json.loads(Path(path).read_text())
    require(a.get('status')=='TEAM_APPROVED' and scope in a.get('authorized_scopes',[]),'scope is not authorized')
    require(a.get('split_sha256')==SPL and a.get('manifest_sha256')==MAN,'approval split/manifest mismatch')
    weights=a.get('weights',{});require(bool(weights) and all(np.isfinite(v) and v>=0 for v in weights.values()) and np.isclose(sum(weights.values()),1),'invalid weights')
    require(a.get('primary_metric')=='weighted_f1','unexpected metric')
    return a
def selection(path,digest,scope,root=ROOT):
    require(sha(path)==digest,'selection hash mismatch');d=pd.read_csv(path);base=clean(root).set_index('id')
    require(list(d.columns)==COLS and d.id.is_unique and len(d)>0 and set(d.id)<=set(base.index),'selection must be original clean labeled records')
    for k in COLS[1:]:require(np.array_equal(d[k],base.loc[d.id,k]),'selection '+k+' mismatch')
    require(scope in ('outer','final'),'bad training scope')
    if scope=='outer':require(set(d.fold)<={1,2,3,4},'fold0 forbidden in outer training')
    return d.sort_values('id').reset_index(drop=True)
def template(root=ROOT):
    d=pd.read_csv(Path(root)/'data/sample_submission.csv')
    require(list(d.columns)==['id','label'] and len(d)==14736 and d.id.is_unique and d.id.notna().all(),'official template schema/count')
    return d
def checked_probs(path,ids,expected_metadata=None):
    d=pd.read_csv(path);require(d.id.notna().all() and d.id.is_unique and set(d.id)==set(ids) and len(d)==len(ids),'probability ID mismatch')
    require([k for k in d if k.startswith('p') and k[1:].isdigit()]==PC,'class order must be p0..p9')
    d=d.set_index('id').loc[list(ids)].reset_index();p=d[PC].to_numpy(dtype=float)
    require(np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5,rtol=0),'invalid probabilities')
    if expected_metadata is not None:
        for k in ('label','fold','group'):
            require(k in d and np.array_equal(d[k],expected_metadata[k]),k+' mismatch')
    for k in ('pred','prediction'):
        if k in d:require(np.array_equal(d[k],p.argmax(1)),'prediction mismatch')
    return p
def write_json(path,x):Path(path).write_text(json.dumps(x,indent=2))
def main():
    p=argparse.ArgumentParser();p.add_argument('scope',choices=['development-manifest','outer-manifest','final-manifest']);p.add_argument('--out',required=True);p.add_argument('--approval');p.add_argument('--approval-sha256');a=p.parse_args();d=clean();out=Path(a.out)
    require(not out.exists(),'refuse overwrite')
    if a.scope=='development-manifest':d=d[d.fold!=0]
    else:
        scope=a.scope.split('-')[0];approval(a.approval,a.approval_sha256,scope)
        if scope=='outer':d=d[d.fold!=0]
    out.parent.mkdir(parents=True,exist_ok=True);d.to_csv(out,index=False);print(len(d),sha(out),out)
if __name__=='__main__':main()
