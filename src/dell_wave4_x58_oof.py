"""Follow-on fixed-schedule X58 integration when all four completed fold bundles arrive.
Fail closed on missing completion markers, differing IDs, selection policy or hashes.
"""
import argparse,json,tarfile,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from dell_wave4_integrate import W,MAN,SPL,ref,align,score,evaluate,write,sha
def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle-root',required=True);p.add_argument('--out',required=True);a=p.parse_args();root=Path(a.bundle_root);out=Path(a.out)
    d=ref();rows=[];metadata={};expected_id='X58-010_shared_c4_128_seed42'
    for f in (1,2,3,4):
        marker=root/f'fold{f}.received.json';tar=root/f'fold{f}.tar.gz'
        if not marker.is_file() or not tar.is_file():raise ValueError(f'fold {f}: no completed transfer')
        m=json.loads(marker.read_text());assert sha(tar)==m['bundle_sha256']
        rel=f'fold{f}/{expected_id}/metadata.json';assert rel in m['verified_metadata']
        with tarfile.open(tar) as t:
            for mem in t.getmembers():
                if mem.isfile():assert hashlib.sha256(t.extractfile(mem).read()).hexdigest()==sha(root/mem.name)
        q=root/rel;c=json.loads(q.read_text());cfg=c['config'];assert cfg['id']==expected_id and cfg['validation_fold']==f and sorted(cfg['train_folds'])==[k for k in range(1,5) if k!=f] and not cfg['outer_access']
        assert cfg['class_order']==list(range(10)) and cfg['manifest_hashes']=={'outputs/splits/split_v1.csv':SPL,'outputs/manifests/data_manifest_v1.csv':MAN} and c['checkpoint_epoch']==cfg['epochs']==80 and 'fixed epoch 80' in c['selection_policy']
        assert cfg['train_n']==sum(d.fold!=f) and cfg['inner_n']==sum(d.fold==f) and c['ordinary_internal_views']==4
        source=q.parent/'ordinary.csv';assert sha(source)==c['policies']['ordinary']['sha256'];r=pd.read_csv(source);pr=align(r,d[d.fold==f].reset_index(drop=True));assert np.isclose(score(d.label[d.fold==f],pr)['weighted_f1'],c['policies']['ordinary']['metrics']['weighted_f1']);rows.append(r);metadata[str(f)]=dict(bundle_sha256=sha(tar),metadata_sha256=sha(q),checkpoint_sha256=c['checkpoint_sha256'])
    xp=align(pd.concat(rows),d);base=W/'oof_v1';probs={n:align(pd.read_csv(base/f'{n}.csv'),d) for n in ('hp2','dell','physical')};probs['x58']=xp
    arms={n:{n:1.} for n in probs};arms['hp_dell_70']={'hp2':.7,'dell':.3}
    for w in (.5,.6,.7,.8,.9):arms[f'hp_x58_{int(w*100)}']={'hp2':w,'x58':1-w}
    arms['hp_x58_dell_equal']={'hp2':1/3,'x58':1/3,'dell':1/3};arms['hp_x58_dell_80']={'hp2':.8,'x58':.1,'dell':.1};arms['hp_x58_dell_physical_equal']={'hp2':.25,'x58':.25,'dell':.25,'physical':.25}
    evaluate(out,d,probs,arms,'hp2');write(out/'provenance.json',dict(folds=metadata,limitation='transfer metadata verified; native checkpoints and source required for final reconstruction',scope='complete development OOF exploratory fixed weights'))
if __name__=='__main__':main()
