"""Supplementary fixed ensemble analysis; never changes frozen Wave10 gates."""
from w10_analysis import *
EXTFULL=O/'external/d2_full_20261129'
def full_ref(folds=FOLDS):
    mf=j(EXTFULL/'transfer_manifest.json')
    assert all(sha(EXTFULL/n)==h for n,h in mf.items())
    assert j(EXTFULL/'promotion.json')['state']=='promoted'
    out={}
    for f in folds:
        d=EXTFULL/f'fold{f}';m=j(d/'completion.json');tr,va=members(f)
        assert m['config']['fold']==f and m['config']['variant']=={'depth':4}
        assert m['config']['manifest_sha256']=='2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8'
        for n,h in m['files'].items():
            if n!='final.pt':assert sha(d/n)==h
        for n,a in [('training_membership.csv',tr),('evaluation_membership.csv',va)]:
            q=pd.read_csv(d/n);assert q.id.is_unique and set(q.id)==set(a.id)
            q=q.set_index('id').loc[a.id].reset_index()
            assert q[['id','label','fold']].equals(a[['id','label','fold']]) and np.array_equal(q.group,a.safety_guard)
        for c in ('identity','blur_1.5','mixture_A',*['perm_'+p for p in PERMS]):
            n='clean_d4.csv' if c=='identity' else c+'.csv'
            out.setdefault(c,[]).append(align_external(d/n,va))
    return {k:np.concatenate(v) for k,v in out.items()}
def evaluate_full(arm,seed,folds):
    a=rows(folds);r=refs(folds);d=full_ref(folds);draws=draw(a)
    if seed=='mean':
        b=meanp(load('D',42,folds),load('D',44,folds));p=meanp(load(arm,42,folds),load(arm,44,folds))
    else:b=load('D',int(seed),folds);p=load(arm,int(seed),folds)
    base=triple(r['HP6'],d,b);cand=triple(r['HP6'],d,p)
    result={'arm':arm,'seed':seed,'folds':list(folds),'reference':'D2_full promoted development only; clean_d4; corruption ordinary as Dell completion; original gates unchanged','standalone_reference':profile(a,d['identity']),'triple':compare(a,base,cand,draws)}
    y=a.label.to_numpy();mask=(r['HP6']['identity'].argmax(1)!=y)&(d['identity'].argmax(1)!=y)&(b['identity'].argmax(1)!=y)
    bc=base['identity'].argmax(1)==y;cc=cand['identity'].argmax(1)==y
    result['shared_error_diagnostic']={str(k):dict(rows=int(m.sum()),rescued=int((m&~bc&cc).sum()),broken=int((m&bc&~cc).sum())) for k,m in [('all',mask),*[(k,mask&(y==k)) for k in (0,6,7)]]}
    dest=O/'metrics/d2full'/arm;dest.mkdir(parents=True,exist_ok=True);write(dest/f'seed{seed}_folds{"".join(map(str,folds))}.json',result)
    print('D2_FULL',arm,seed,folds,'base',profile(a,base['identity'])['weighted_f1'],'candidate',profile(a,cand['identity'])['weighted_f1'],flush=True)
    return result
if __name__=='__main__':
    if sys.argv[1]=='audit':
        a=rows(FOLDS);p=full_ref();out={'status':'PASS','metrics':{k:profile(a,v) for k,v in p.items()},'manifest_sha256':sha(EXTFULL/'transfer_manifest.json')}
        write(O/'qualification/d2_full_reference.json',out);print('D2_FULL REFERENCE',out['metrics']['identity']['weighted_f1'],flush=True)
    else:evaluate_full(sys.argv[1],sys.argv[2],tuple(map(int,sys.argv[3].split(','))))
