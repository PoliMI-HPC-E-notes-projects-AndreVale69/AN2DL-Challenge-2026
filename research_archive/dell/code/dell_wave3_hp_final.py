"""Audit newly arrived HP adapted OOF; evaluation-fold checkpoint selection is
explicitly labeled exploratory. No trained HP member is called unbiased."""
from pathlib import Path
import json,time
import numpy as np,pandas as pd
from dell_wave3_ensemble import ROOT,W,MAN,SPL,ref,align,sha,score,write,evaluate
def main():
    t=time.perf_counter();d=ref();p=ROOT/'outputs/runs/hp/received_wave2_final_20261125';manifest=json.loads((p/'final_transfer_manifest.json').read_text())
    path=W/'hp_final_integration_exploratory';path.mkdir(exist_ok=False)
    def verify(rel):
        q=p/rel;assert sha(q)==manifest[rel],rel;return q
    source=verify('src/hp_wave2_train.py');pooling=verify('src/hp_wave2.py')
    code=source.read_text();assert 'tr=np.flatnonzero(d.fold.ne(a.fold)' in code and 'va=np.flatnonzero(d.fold.eq(a.fold)' in code and 'if val["weighted_f1"]>best:' in code and 'ck=torch.load(out/"best.pt"' in code
    rows=[];folds=[];sources={}
    for f in range(1,5):
        rel=f'finetune/HP-W2-014_base_cls_fold{f}_seed42'
        files={n:verify(rel+'/'+n) for n in ('config.json','metrics.json','history.json','predictions.csv','best.pt','last.pt')}
        c=json.loads(files['config.json'].read_text());m=json.loads(files['metrics.json'].read_text());h=json.loads(files['history.json'].read_text())
        assert c['fold']==f and c['seed']==42 and c['manifest_sha256']==MAN and c['split_sha256']==SPL and c['script_sha256']==sha(source) and c['pooling_script_sha256']==sha(pooling)
        assert c['train_count']==sum(d.fold!=f) and c['val_count']==sum(d.fold==f) and c['model']['checkpoint_sha256']=='0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73'
        a=pd.read_csv(files['predictions.csv']);q=align(a,d[d.fold==f].reset_index(drop=True));assert np.isclose(score(d.label[d.fold==f],q)['weighted_f1'],m['weighted_f1'])
        assert len(h)==c['epochs'] and m['best_epoch']==max(h,key=lambda v:v['weighted_f1'])['epoch']
        folds.append(dict(fold=f,best_epoch=m['best_epoch'],best_weighted_f1=m['weighted_f1'],final_epoch=h[-1]['epoch'],final_epoch_weighted_f1=h[-1]['weighted_f1'],seconds=m['seconds']))
        rows.append(a);sources[str(f)]={n:manifest[rel+'/'+n] for n in files}
    oof=verify('oof_HP-W2-014_base_cls_seed42.csv');hp=align(pd.read_csv(oof),d);assert np.allclose(hp,align(pd.concat(rows),d),atol=1e-8)
    pd.DataFrame(folds).to_csv(path/'hp_checkpoint_selection_audit.csv',index=False)
    base=W/'ensemble_reference_v1';rot=W/'rotation_inference'
    probs={n:align(pd.read_csv(base/f'{n}_oof.csv'),d) for n in ('hp','image','hybrid','physical')}
    probs['hp_tuned_selected']=hp
    for n in ('image_c4','image_d4','hybrid_c4','hybrid_d4'):
        probs[n]=align(pd.read_csv(rot/f'{n}_oof.csv'),d)
    probs['hp_family']=.5*(probs['hp']+hp)
    arms={'reference':['hp','hybrid','physical'],'hp_tuned_selected':['hp_tuned_selected'],'hp_tuned_physical':['hp_tuned_selected','physical'],'hp_tuned_image_d4':['hp_tuned_selected','image_d4'],'hp_tuned_hybrid_d4':['hp_tuned_selected','hybrid_d4'],'hp_tuned_image_d4_physical':['hp_tuned_selected','image_d4','physical'],'hp_tuned_hybrid_d4_physical':['hp_tuned_selected','hybrid_d4','physical'],'hp_family_hybrid_d4_physical':['hp_family','hybrid_d4','physical']}
    evaluate(path,d,probs,arms,500,[('reference',k) for k in arms if k!='reference']+[('hp_tuned_selected','hp_tuned_hybrid_d4_physical')])
    write(path/'config.json',dict(source_manifest_sha256=sha(p/'final_transfer_manifest.json'),source_sha256=sha(source),pooling_source_sha256=sha(pooling),oof_sha256=sha(oof),fold_sources=sources,warning='HP tuned probabilities use best checkpoint selected on each evaluation fold. All scores involving that member are selection-biased exploratory development results. Fixed-last-epoch probabilities not transferred; request them from HP before confirmatory use.',seconds=time.perf_counter()-t))
    print(pd.DataFrame(folds).to_string(index=False),flush=True)
if __name__=='__main__':main()
