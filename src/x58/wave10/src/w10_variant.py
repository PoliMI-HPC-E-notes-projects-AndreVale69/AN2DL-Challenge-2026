"""Run and validate one qualified advanced architecture with the fixed epoch-80 recipe."""
from w10_core import *
import w10_models as M
vf=module('w10_vfit','variant_fit.py');vb=module('w10_vbench','variant_bench.py')
def validate_variant(arch,seed,f,bench=True):
    assert f in FOLDS and seed in (42,44)
    n=f'{arch}_N2_seed{seed}_fold{f}';d=O/'runs'/n;b=O/'metrics'/n
    m=j(d/'metadata.json');c=j(d/'config.json');tr,va=members(f)
    assert m['config']==c and c['arch']==arch and c['norm']=='N2' and c['seed']==seed and c['fold']==f
    assert c['reference_recipe']==vf.reference_config() and c['strict_manifest_sha256']==sha(W4/'strict_manifest.csv')
    assert c['protocol_sha256']==sha(O/'configs/protocol.json') and c['variant_contract_sha256']==sha(O/'configs/architecture_addendum.json')
    assert m['checkpoint_epoch']==c['epochs']==80 and c['parameters']==m['parameters']==M.params(M.make(arch))
    expected={p.name:sha(p) for p in [HERE/'variant_fit.py',HERE/'w8_common.py',HERE/'gcnn.py',HERE/'w10_models.py',ROOT/'src/x58/architectures/symmetry.py',ROOT/'src/x58/wave4/train_strict.py',ROOT/'src/galaxy_features.py',ROOT/'src/x58/train.py']}
    assert c['source_hashes']==expected and c['input_cache_sha256']==j(O/'cache/train_N2.json')['sha256']
    assert pd.read_csv(d/'training_membership.csv').equals(tr[C]) and pd.read_csv(d/'evaluation_membership.csv').equals(va[C])
    assert not set(tr.safety_guard)&set(va.safety_guard)
    assert m['optimizer_updates']==math.ceil(len(tr)/64)*80 and m['exposures']==len(tr)*80
    assert sha(d/'last.pt')==m['checkpoint_sha256'] and sha(d/'ordinary.csv')==m['probabilities_sha256']
    assert [x['epoch'] for x in j(d/'history.json')]==list(range(1,81))
    p=wc.check_probs(pd.read_csv(d/'ordinary.csv'),va)
    for ep in (20,40,60,80):
        assert sha(d/f'epoch{ep}.pt')==m['snapshot_sha256'][str(ep)]
        wc.check_probs(pd.read_csv(d/f'epoch{ep}_identity.csv'),va)
    if bench:
        z=j(b/'benchmark.json');assert z['arch']==arch and z['fold']==f and z['checkpoint_sha256']==m['checkpoint_sha256'] and z['infer_norm']=='N2' and set(z['conditions'])==set(BENCH)
        for k,q in z['conditions'].items():
            a=b/f'{k}.csv';v=j(b/f'{k}.json');assert sha(a)==q['sha256']==v['probabilities_sha256'] and v['bench_source_sha256']==sha(HERE/'variant_bench.py')
            pr=wc.check_probs(pd.read_csv(a),va)
            assert abs(extra_metrics(va.label.to_numpy(),pr)['weighted_f1']-q['weighted_f1'])<1e-7
            if k=='identity':assert np.max(abs(pr-p))<1e-4
        for ep in (20,40,60,80):
            for k in SNAP_BENCH:
                q=b/f'snap{ep}_{k}.csv';v=j(b/f'snap{ep}_{k}.json');assert sha(q)==v['probabilities_sha256'] and v['snapshot_sha256']==m['snapshot_sha256'][str(ep)];wc.check_probs(pd.read_csv(q),va)
    return d,m
if __name__=='__main__':
    cmd,arch,seed,f=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]);assert j(O/'qualification'/f'{arch}.json')['status']=='passed'
    if cmd=='validate':
        d,m=validate_variant(arch,seed,f);print('VERIFIED EXISTING FIT AND BENCH',d.name,m['checkpoint_sha256'],flush=True)
    elif cmd=='fit':
        vf.run(arch,'N2',f,seed);validate_variant(arch,seed,f,False)
    elif cmd=='bench':
        d,m=validate_variant(arch,seed,f,False);_,va=members(f);vb.bench(arch,d,m['checkpoint_sha256'],f,'N2',O/'metrics'/d.name,BENCH,snapshots=SNAP_BENCH,ordinary=vb.ordinary_of(d,va));validate_variant(arch,seed,f)
    else:raise ValueError(cmd)
