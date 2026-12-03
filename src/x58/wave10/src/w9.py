"""Wave9: exact Wave8 training/benchmark code, fresh seed orchestration and audit."""
from pathlib import Path
import sys, os, json, time, hashlib, math, importlib.util, subprocess
HERE=Path(__file__).resolve().parent
O=HERE.parent
sys.path.insert(0,str(HERE))
from w8_common import *
W8=O.parent/'wave8_acquisition_invariant_equivariance_20261127'
P9=PROT['wave9']
ARMS=P9['arms']
def module(name,file):
    spec=importlib.util.spec_from_file_location(name,HERE/file)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
fit9=module('wave9_fit','fit.py')
bench9=module('wave9_bench','bench.py')
def write(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda z:z.item())+'\n');tmp.replace(path)
def name(arm,seed,f):
    arch,norm=ARMS[arm];return f'{arch}_{norm}_seed{seed}_fold{f}'
def read_manifest(p):
    return {n.strip().removeprefix('./'):h for h,n in (l.split(maxsplit=1) for l in p.read_text().splitlines() if l.strip())}
OLD_HASH=read_manifest(W8/'SHA256SUMS')
def verify_old(p):
    rel=str(p.relative_to(W8));assert rel in OLD_HASH,rel
    assert sha(p)==OLD_HASH[rel],f'Historical SHA mismatch {p}'
def validate(arm,seed,f,base=O,bench=True):
    arch,norm=ARMS[arm];n=name(arm,seed,f);d=base/'runs'/n;b=base/'metrics'/n
    m=j(d/'metadata.json');c=j(d/'config.json');tr,va=members(f)
    assert m['config']==c and c['arch']==arch and c['norm']==norm and c['seed']==seed and c['fold']==f
    assert c['reference_recipe']==fit9.reference_config(), 'training recipe drift'
    assert c['strict_manifest_sha256']==sha(W4/'strict_manifest.csv')
    assert c['protocol_sha256']==sha(base/'configs/protocol.json')
    assert c['parameters']==m['parameters']==(584170 if arm in ('A','B') else 602074)
    assert c['epochs']==m['checkpoint_epoch']==80 and c['train_n']==len(tr) and c['val_n']==len(va)
    assert c['train_groups']==tr.safety_guard.nunique() and c['val_groups']==va.safety_guard.nunique()
    assert not set(tr.safety_guard)&set(va.safety_guard)
    assert m['optimizer_updates']==math.ceil(len(tr)/64)*80 and m['exposures']==80*len(tr)
    assert pd.read_csv(d/'training_membership.csv').equals(tr[C]) and pd.read_csv(d/'evaluation_membership.csv').equals(va[C])
    paths=[d/'metadata.json',d/'config.json',d/'training_membership.csv',d/'evaluation_membership.csv',d/'history.json',d/'last.pt',d/'ordinary.csv']
    assert sha(d/'last.pt')==m['checkpoint_sha256'] and sha(d/'ordinary.csv')==m['probabilities_sha256']
    assert c['input_cache_sha256']==(sha(W4/'cache/clean128.npy') if norm=='N0' else j(O/'cache/train_N2.json')['sha256'])
    expected={p.name:sha(p) for p in [HERE/'fit.py',HERE/'w8_common.py',HERE/'gcnn.py',ROOT/'src/x58/architectures/symmetry.py',ROOT/'src/x58/wave4/train_strict.py',ROOT/'src/galaxy_features.py',ROOT/'src/x58/train.py']}
    assert c['source_hashes']==expected, 'training source drift'
    hist=j(d/'history.json');assert [x['epoch'] for x in hist]==list(range(1,81))
    p=wc.check_probs(pd.read_csv(d/'ordinary.csv'),va)
    assert abs(extra_metrics(va.label.to_numpy(),p)['weighted_f1']-m['metrics']['weighted_f1'])<1e-7
    for ep in (20,40,60,80):
        q=d/f'epoch{ep}.pt';assert sha(q)==m['snapshot_sha256'][str(ep)]
        paths += [q,d/f'epoch{ep}_identity.csv'];wc.check_probs(pd.read_csv(paths[-1]),va)
    if bench:
        z=j(b/'benchmark.json');assert z['checkpoint_sha256']==m['checkpoint_sha256'] and z['infer_norm']==norm and z['fold']==f and z['arch']==arch
        assert set(z['conditions'])==set(BENCH)
        paths.append(b/'benchmark.json')
        for cond,h in z['conditions'].items():
            q=b/f'{cond}.csv';r=b/f'{cond}.json';assert sha(q)==h['sha256']==j(r)['probabilities_sha256']
            v=wc.check_probs(pd.read_csv(q),va);assert abs(extra_metrics(va.label.to_numpy(),v)['weighted_f1']-h['weighted_f1'])<1e-7
            if cond=='identity':assert np.max(abs(v-p))<1e-4
            paths += [q,r]
        for ep in (20,40,60,80):
            for cond in SNAP_BENCH:
                q=b/f'snap{ep}_{cond}.csv';r=b/f'snap{ep}_{cond}.json';z=j(r)
                assert sha(q)==z['probabilities_sha256'] and z['snapshot_sha256']==m['snapshot_sha256'][str(ep)]
                wc.check_probs(pd.read_csv(q),va);paths += [q,r]
    if base==W8:
        for q in paths:verify_old(q)
    return m
def audit():
    wc.verify_input()
    a=strict();assert len(a)==2104 and a.safety_guard.nunique()==2097 and set(a.fold)=={1,2,3,4}
    for p in ('fit.py','bench.py','gcnn.py','w8_common.py','test_gcnn.py'):
        verify_old(W8/'src'/p);assert sha(HERE/p)==sha(W8/'src'/p)
    assert sha(O/'configs/protocol.json')==(O/'configs/protocol.sha256').read_text().split()[0]
    for f in (1,2,3,4):
        wc.verify_baseline(f)
        for arm in ('A','C','D'):
            if arm=='A' and f==4:
                d=W8/'runs'/name(arm,43,f)
                for q in d.iterdir():
                    if q.is_file():verify_old(q)
                continue
            validate(arm,43,f,W8)
    aa=pd.concat([members(f)[1][C] for f in (1,2,3,4)],ignore_index=True)
    h=np.concatenate([w6.hp(f) for f in (1,2,3,4)]);assert h.shape==(len(aa),10) and np.isfinite(h).all() and np.allclose(h.sum(1),1,atol=1e-5)
    p=np.concatenate([wc.check_probs(pd.read_csv(wc.verify_baseline(f)[0]/'ordinary.csv'),members(f)[1]) for f in (1,2,3,4)])
    ref=extra_metrics(aa.label.to_numpy(),(h+p)/2)['weighted_f1'];assert abs(ref-.824357)<1e-6
    raw,clean,ix=wc.prepare();n2=np.load(O/'cache/train_N2.npy',mmap_mode='r')
    meta=j(O/'cache/train_N2.json')
    assert meta['sha256']==sha(O/'cache/train_N2.npy') and meta['source_sha256']==sha(HERE/'w8_common.py') and meta['membership_sha256']==sha(W4/'strict_manifest.csv')
    assert n2.shape==clean.shape==(2104,3,128,128)
    rng=np.random.default_rng(20261128);indices=rng.choice(len(a),32,replace=False);err=0.
    for i in indices:
        for norm,z in [('N0',clean),('N2',n2)]:
            q=normalise(raw[i],norm);err=max(err,float(np.max(abs(q-z[i]))));assert np.allclose(q,z[i],atol=1e-6,rtol=0)
    # Independent deterministic replay of 3 images in each reused benchmark cache.
    caches={}
    for norm in ('N0','N2'):
        for f in (1,2,3,4):
            _,v=members(f);vi=ix.get_indexer(v.id)
            for cond in BENCH:
                p=O/'cache'/f'bench_{norm}_fold{f}_{cond}.npy';assert p.is_symlink() and p.resolve().parent==W8/'cache'
                z=np.load(p,mmap_mode='r');assert z.shape==(len(v),3,128,128) and z.dtype==np.float32
                es=[]
                for i in rng.choice(len(v),3,replace=False):
                    q=normalise(transform(raw[vi[i]],v.id.iloc[i],cond),norm);e=float(np.max(abs(q-z[i])));assert e<1e-6,(p,e);es.append(e)
                caches[p.name]={'size_bytes':p.stat().st_size,'replay_max_abs':max(es),'sha256':sha(p)}
    write(O/'qualification/input_audit.json',dict(status='PASS',strict_sha256=sha(W4/'strict_manifest.csv'),rows=len(a),families=int(a.safety_guard.nunique()),historical_runs_verified=11,historical_A43_fold4='excluded from exact-source comparisons: original w8_common.py de939236 vs current 82d3f9d1; historical run files SHA verified',archived_controls_verified=4,hp6_reference=ref,hp6_standalone=extra_metrics(aa.label.to_numpy(),h)['weighted_f1'],train_cache_replay_max_abs=err,benchmark_cache_files=caches,protocol_sha256=sha(O/'configs/protocol.json'),source_files={p.name:sha(p) for p in HERE.glob('*.py')},utc=now()))
    print('INPUT AUDIT PASS',len(caches),'benchmark caches',flush=True)
def run_fit(arm,seed,f):
    assert f in (1,2,3,4) and seed in (42,44) and arm in ARMS
    arch,norm=ARMS[arm];d=O/'runs'/name(arm,seed,f)
    if (d/'metadata.json').exists():validate(arm,seed,f,bench=False);return
    fit9.run(arch,norm,f,seed)
    validate(arm,seed,f,bench=False)
def run_bench(arm,seed,f):
    arch,norm=ARMS[arm];n=name(arm,seed,f);d=O/'runs'/n;m=validate(arm,seed,f,bench=False);_,va=members(f)
    # Validate frozen cache files used for this fold; only Wave9 output is writable.
    for cond in BENCH:
        p=O/'cache'/f'bench_{norm}_fold{f}_{cond}.npy'
        assert p.is_symlink() and p.exists()
    bench9.bench(arch,d,m['checkpoint_sha256'],f,norm,O/'metrics'/n,BENCH,snapshots=SNAP_BENCH,ordinary=bench9.ordinary_of(d,va))
    validate(arm,seed,f)
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='audit':audit()
    elif cmd=='fit':run_fit(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    elif cmd=='bench':run_bench(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    else:raise ValueError(cmd)
