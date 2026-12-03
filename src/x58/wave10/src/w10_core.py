"""Wave10 exact factorial wrapper. Prior Wave9 is read-only."""
from w9 import *
W9=O.parent/'wave9_resgc4_confirmation_20261128'
P=PROT['wave10']
FOLDS=(1,2,3,4)
def audit10():
    assert sha(O/'configs/protocol.json')==(O/'configs/protocol.sha256').read_text().split()[0]
    assert j(W9/'status.json')['phase']=='finished'
    manifest=read_manifest(W9/'transfer/final/SHA256SUMS')
    bad=[n for n,h in manifest.items() if not (W9/n).is_file() or sha(W9/n)!=h]
    assert not bad,bad[:10]
    for f in FOLDS:
        for seed in (42,44):
            for arm in ('A','D'):
                validate(arm,seed,f,W9)
    audit()
    # Inventory prior evidence without touching or loading fold0 / competition data.
    inv=[]
    for p in sorted(O.parent.glob('wave*')):
        if p==O or not p.is_dir():continue
        fs=[q for q in p.rglob('*') if q.is_file() and not q.is_symlink() and 'cache' not in q.relative_to(p).parts]
        reports=[q for q in fs if q.name in ('REPORT.md','report.md','protocol.json','protocol_addendum.json','status.json','experiment_registry.json','results.json') and 'transfer' not in q.relative_to(p).parts]
        inv.append(dict(wave=p.name,artifact_count=len(fs),checkpoint_count=sum(q.suffix=='.pt' for q in fs),probability_csv_count=sum(q.suffix=='.csv' for q in fs),evidence={str(q.relative_to(p)):sha(q) for q in reports}))
    write(O/'qualification/prior_inventory.json',inv)
    write(O/'qualification/factorial_audit.json',dict(status='PASS',wave9_files=len(manifest),prior_A_D_runs=16,source_and_benchmark_contract='exact Wave9 validator',utc=now(),git_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),strict_manifest_sha256=sha(W4/'strict_manifest.csv')))
    print('W10 AUDIT PASS',len(manifest),'Wave9 files; 16 exact A/D runs',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='audit':audit10()
    elif sys.argv[1]=='fit':run_fit(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    elif sys.argv[1]=='bench':run_bench(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    else:raise ValueError(sys.argv)
