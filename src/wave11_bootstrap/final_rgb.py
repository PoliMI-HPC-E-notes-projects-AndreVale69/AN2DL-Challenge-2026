"""Authorization-gated final hard RGB correction, reusing exact approved D2 checkpoint.
Default preflight only. No test image access without explicit new recipe authorization."""
import argparse, time, fcntl, json
from pathlib import Path
import numpy as np, pandas as pd, torch
import robust_dev as B
W,K,ROOT,OUT=B.W,B.K,B.ROOT,B.OUT
FINAL=K.FINAL
DEST=OUT/'production_F_hard'
H=ROOT.parent/'AN2DL-Challenge-2026/outputs/runs/hp/received_independent_submission_v3_hp6_20261127'
X=ROOT.parent/'AN2DL-Challenge-2026/outputs/runs/x58/received_independent_submission_v2_dual_20261127'
CHECKPOINT='c69b5497a32338962008d1d67c4a849124589c2e7f3dab8d2a647124f5dc3b39'
def recipe():
    return dict(recipe='F_hard_D2_seed42',protocol_sha256=B.P_SHA,train_sha256=K.TRAIN_SHA,family_sha256=K.FAMILY_SHA,template_sha256=K.TEMPLATE_SHA,checkpoint_sha256=CHECKPOINT,helper='Wave10 StandardScaler+LogisticRegression C=1 seed42 on six synthetic orders of approved train only',threshold=.8,view_order=list(range(8)),aggregation='arithmetic mean softmax probabilities',ensembles=[{'hp6':.5,'F':.5},{'hp6':.5,'shared43':.25,'F':.25}],sources={str(p):K.sha(p) for p in (Path(__file__),Path(B.__file__),*[B.SNAP/n for n in ('worker.py','analysis.py','contracts.py','models.py')])},no_upload=True)
def preflight():
    K.verify(OUT/'PROTOCOL.md',B.P_SHA);B.synthetic();m=W.approved_membership()
    K.require(len(m)==2979,'approved membership count')
    archive=K.hashlist(FINAL/'SHA256SUMS')
    for n in ('final.pt','config.json','final_train.csv','final_membership_with_families.csv','training_complete.json','final_training_authorization.json','test_inference_authorization.json'):
        K.verify(FINAL/n,archive[n])
    K.verify(FINAL/'final.pt',CHECKPOINT)
    c=K.read(FINAL/'config.json');complete=K.read(FINAL/'training_complete.json')
    K.require(c['membership_sha256']==K.TRAIN_SHA and c['family_sha256']==K.FAMILY_SHA and c['epochs']==12 and c['seed']==42 and complete['checkpoint_sha256']==CHECKPOINT,'D2 final recipe provenance')
    ck=torch.load(FINAL/'final.pt',map_location='cpu',weights_only=True)
    K.require(ck['config']==c and ck['epoch']==12 and bool(ck['trainable']),'checkpoint contract')
    del ck
    DEST.mkdir(exist_ok=True)
    r=recipe()
    if (DEST/'recipe.json').exists():K.require(K.read(DEST/'recipe.json')==r,'recipe changed')
    else:K.write(DEST/'recipe.json',r)
    return m,c
def authorization(path,sha):
    K.require(path is not None and sha is not None,'new explicit user authorization required')
    K.verify(path,sha);a=K.read(path)
    K.require(a.get('status')=='USER_AUTHORIZED' and a.get('recipe_sha256')==K.sha(DEST/'recipe.json') and a.get('scopes')==['fit_permutation_on_2979','test_inference','fixed_ensemble_csv'] and a.get('no_upload') is True,'authorization does not cover exact recipe')
    return sha
def components(ids):
    hp=K.read(H/'inference/provenance.json');xp=X/'validated_candidate/original_seed43';xx=K.read(xp/'provenance.json')
    K.require(hp['training_manifest_sha256']==K.TRAIN_SHA==xx['training_membership_sha256'] and hp['test_template_sha256']==K.TEMPLATE_SHA==xx['sample_sha256'] and hp['blocks']==6 and xx['seed']==43 and xx['policy']=='baseline','component recipe')
    K.verify(H/'training/final.pt',hp['checkpoint_sha256s'][0]);K.verify(X/'original_seed43/last.pt',xx['checkpoint_sha256'])
    K.verify(X/'manifest/final_train.csv',K.TRAIN_SHA);K.verify(X/'original_seed43/train_ids.csv',K.TRAIN_SHA)
    K.verify(H/'inference/probabilities.csv',hp['probabilities_sha256']);K.verify(xp/'probabilities.csv',xx['probabilities_sha256'])
    K.require(W.validate(H/'validated_candidate/submission.csv',H/'inference/probabilities.csv')['valid'] and W.validate(xp/'submission.csv',xp/'probabilities.csv')['valid'],'historical component validation')
    return W.checked_probs(H/'inference/probabilities.csv',ids),W.checked_probs(xp/'probabilities.csv',ids),{'hp6':hp['probabilities_sha256'],'shared43':xx['probabilities_sha256']}
def candidate(name,ids,p,provenance):
    q=DEST/name;q.mkdir(exist_ok=True)
    K.require(p.shape==(14736,10) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5),'candidate invalid')
    if (q/'submission_validation.json').exists():
        old=K.read(q/'submission_validation.json');K.require(old==W.validate(q/'submission.csv',q/'probabilities.csv'),'completed candidate mismatch')
        K.require(np.allclose(W.checked_probs(q/'probabilities.csv',ids),p,atol=1e-10,rtol=0),'candidate replay mismatch');return old
    K.atomic(q/'probabilities.csv',pd.DataFrame(p,columns=K.PC).assign(id=ids)[['id',*K.PC]].to_csv(index=False))
    K.atomic(q/'submission.csv',pd.DataFrame({'id':ids,'label':p.argmax(1)}).to_csv(index=False))
    result=W.validate(q/'submission.csv',q/'probabilities.csv');K.require(result['valid'],'submission validation')
    K.write(q/'provenance.json',dict(**provenance,probabilities_sha256=K.sha(q/'probabilities.csv'),submission_sha256=K.sha(q/'submission.csv'),uploaded=False))
    K.write(q/'submission_validation.json',result);return result
def execute(m,c,auth_sha):
    W.guard();torch.set_num_threads(4);torch.manual_seed(42);torch.xpu.manual_seed_all(42)
    model_file=DEST/'permutation_model.json'
    contract={'recipe_sha256':K.sha(DEST/'recipe.json'),'authorization_sha256':auth_sha}
    if (DEST/'run_contract.json').exists():K.require(K.read(DEST/'run_contract.json')==contract,'resume authorization mismatch')
    else:K.write(DEST/'run_contract.json',contract)
    if model_file.exists():
        model=K.read(model_file);K.require(model['run_contract']==contract,'portable model resume mismatch')
    else:
        pipe=W.fit_permutation(m);model=B.portable(pipe)
        a=W.images(m.id.iloc[:16],W.C.TRAIN_DIR)
        err=float(np.abs(pipe.predict_proba([W.permutation_features(x) for x in a])-B.posterior(a,model)).max())
        K.require(err<1e-10,'portable fit replay')
        model.update(run_contract=contract,fit_manifest_sha256=K.TRAIN_SHA,replay_max_abs=err);K.write(model_file,model)
    net=W.Adaptation('D2').to('xpu').eval()
    ck=torch.load(FINAL/'final.pt',map_location='cpu',weights_only=True)
    K.require(W.A.tensorhash(net.prefix)==c['frozen_prefix_sha256'],'frozen prefix mismatch')
    W.restore(net,ck['trainable'])
    K.require(all(torch.equal(v.cpu(),ck['trainable'][k]) for k,v in net.trainable().items()),'restored weights mismatch')
    del ck
    ids=W.template().id.to_numpy(dtype=str)
    cache=DEST/'batches';cache.mkdir(exist_ok=True);probs=[]
    with torch.inference_mode():
        for j in range(0,len(ids),32):
            W.guard();rr=ids[j:j+32];p=cache/f'{j:05d}.npz';meta=cache/f'{j:05d}.json'
            if p.exists() and meta.exists():
                K.verify(p,K.read(meta)['sha256'])
                with np.load(p,allow_pickle=False) as q:
                    K.require(np.array_equal(q['id'],rr),'test batch IDs');bank=q['logits']
            else:
                raw=W.images(rr,ROOT/'data/test')
                post=B.posterior(raw,model);selected=np.where(post.max(1)>=.8,post.argmax(1),0)
                a=W.resized(np.stack([W.T.permute(im,W.inverse_order(B.ORD[k])) for im,k in zip(raw,selected,strict=True)]),224)
                bank=np.stack([W.forward(net,W.input_tensor(a,np.full(len(rr),v),net),True).cpu().numpy() for v in range(8)],axis=1)
                K.require(np.isfinite(bank).all(),'nonfinite test logits')
                W.np_save(p,id=rr,logits=bank,posterior=post,selected=selected)
                K.write(meta,{'sha256':K.sha(p)})
            K.require(bank.shape==(len(rr),8,10) and np.isfinite(bank).all(),'cached shape')
            probs.append(W.average(bank))
            K.write(DEST/'status.json',dict(stage='inference',done=min(j+32,len(ids)),total=len(ids)))
            if j%256==0:print('FINAL F',j,len(ids),flush=True)
    p=np.concatenate(probs);h,x,members=components(ids)
    prov=dict(**contract,checkpoint_sha256=CHECKPOINT,training_manifest_sha256=K.TRAIN_SHA,template_sha256=K.TEMPLATE_SHA,permutation_model_sha256=K.sha(model_file))
    reports={}
    reports['standalone']=candidate('standalone',ids,p,prov)
    reports['hp6_F']=candidate('hp6_F_50_50',ids,.5*h+.5*p,dict(**prov,weights={'hp6':.5,'F':.5},component_hashes=members))
    reports['hp6_shared43_F']=candidate('hp6_shared43_F_50_25_25',ids,.5*h+.25*x+.25*p,dict(**prov,weights={'hp6':.5,'shared43':.25,'F':.25},component_hashes=members))
    K.write(DEST/'status.json',dict(stage='complete',reports=reports,uploaded=False))
def main():
    a=argparse.ArgumentParser();a.add_argument('--run',action='store_true');a.add_argument('--authorization',type=Path);a.add_argument('--authorization-sha256');args=a.parse_args()
    m,c=preflight();print('PREFLIGHT PASS; exact recipe SHA256',K.sha(DEST/'recipe.json'),flush=True)
    if not args.run:return
    digest=authorization(args.authorization,args.authorization_sha256)
    with (B.OLD/'accelerator.lock').open('r+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(m,c,digest)
if __name__=='__main__':main()
