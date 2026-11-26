"""Executed artifact audit. Training is performed by the separate Wave3 scripts."""
from pathlib import Path
import nbformat as n
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[1]; N=ROOT/'src/dell_wave3_integration_rotation.ipynb'
md=n.v4.new_markdown_cell; code=n.v4.new_code_cell
cells=[
md("# Dell Wave 3 — integration, rotation and robust generalization\nExecuted audit of saved artifacts, not a fresh end-to-end training notebook. All validation is development only. Fold 0 is locked. Pending experiments are explicitly excluded from completed metrics."),
code("""from pathlib import Path
import pandas as pd,numpy as np,json,hashlib
from sklearn.metrics import f1_score
from IPython.display import display
ROOT=Path.cwd()
if not (ROOT/'outputs').exists():ROOT=ROOT.parent
W=ROOT/'outputs/runs/dell/wave3'; W2=W.parent/'wave2'
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
assert sha(ROOT/'outputs/manifests/data_manifest_v1.csv')=='99caedaf0b40c0588842b82c819d60d6e68b7edadf8b255e5c3b00b7721655b9'
assert sha(ROOT/'outputs/splits/split_v1.csv')=='bad273c3a8f3e6e651359f2450c9636250bc3a6f0c0ec7e555d650e46e63c9db'
m=pd.read_csv(ROOT/'outputs/manifests/data_manifest_v1.csv')
assert m.groupby('group').fold.nunique().max()==1
d=m[(m.fold!=0)&~m.grey&~m.blank&(m.overlay_decision=='clean')][['id','label','fold','group']].sort_values('id').reset_index(drop=True)
assert len(d)==2382 and d.group.nunique()==2370
def verify(p,ref=d):
    a=pd.read_csv(p).sort_values('id').reset_index(drop=True)
    assert a[ref.columns].equals(ref.reset_index(drop=True))
    v=a[[f'p{i}' for i in range(10)]].to_numpy()
    assert np.isfinite(v).all() and np.allclose(v.sum(1),1,atol=1e-5)
    return f1_score(a.label,v.argmax(1),average='weighted',zero_division=0)
display(d.groupby('fold').size())"""),
md("## Completed Wave 2 rotating confirmation\nFixed 12 epochs seed42, no checkpoint selection on evaluation fold."),
code("""rows=[]
for k in ('001','002','003','004'):
    z=[];fs=[]
    for f in (1,2,3,4):
        p=W2/f'DELL-W2-{k}_fold{f}_seed42_ep12'
        x=json.loads((p/'metrics.json').read_text())
        assert np.isclose(verify(p/'predictions.csv',d[d.fold==f]),x['weighted_f1'])
        z.append(pd.read_csv(p/'predictions.csv'));fs.append(x['weighted_f1'])
    a=pd.concat(z).sort_values('id').reset_index(drop=True);assert a[d.columns].equals(d)
    rows.append(dict(run=k,mean_fold=np.mean(fs),pooled=f1_score(a.label,a.pred,average='weighted'),macro=f1_score(a.label,a.pred,average='macro')))
display(pd.DataFrame(rows))"""),
md("## Ensemble reference and provenance\nHP metadata and cache verified; transferred bundle does not include head checkpoints or exact train-ID lists. All Dell training-ID lists checked. Equal weight composition retrospectively screened, not an independent outer estimate."),
code("""p=W/'ensemble_reference_v1';s=pd.read_csv(p/'summary.csv')
for row in s.itertuples():assert np.isclose(verify(p/f'{row.name}_oof.csv'),row.weighted_f1)
display(s);display(pd.read_csv(p/'bootstrap.csv'));display(pd.read_csv(p/'complementarity.csv').head(12))"""),
md("## Descriptor invariance audit\n40 training-only galaxies; canonical original-image descriptors are held fixed for exact D4 transforms. Numerical invariance not assumed."),
code("""p=W/'descriptor_d4_audit';display(pd.read_csv(p/'summary.csv').head(10))
if (W/'d4_prefix/metadata.json').exists():
    c=json.loads((W/'d4_prefix/metadata.json').read_text())
    assert sha(W/'d4_prefix/prefix.npy')==c['sha256']
    display(pd.Series(c))"""),
md("## Rotation inference and fixed pooling\nSaved fold-specific checkpoints evaluated on matching held-out images. Incomplete outputs omitted."),
code("""for name in ('fixed_pooling','rotation_inference'):
    p=W/name
    if (p/'bootstrap.csv').exists() and (p/'summary.csv').exists():
        a=pd.read_csv(p/'summary.csv')
        for row in a.itertuples():assert np.isclose(verify(p/f'{row.name}_oof.csv'),row.weighted_f1)
        display(a);display(pd.read_csv(p/'bootstrap.csv'))
        if (p/'view_metrics.csv').exists():display(pd.read_csv(p/'view_metrics.csv'))
    else:print(name,'pending at execution')"""),
md("## HP final transfer — explicitly exploratory checkpoint-selection scores\nThe transferred HP code selects best checkpoints using each evaluation fold's weighted F1. These scores are not fixed-final-epoch estimates. Do not promote them as an unbiased ensemble reference."),
code("""p=W/'hp_final_integration_exploratory'
if (p/'summary.csv').exists():
    a=pd.read_csv(p/'summary.csv')
    for r in a.itertuples():assert np.isclose(verify(p/f'{r.name}_oof.csv'),r.weighted_f1)
    display(a);display(pd.read_csv(p/'hp_checkpoint_selection_audit.csv'))
    display(pd.read_csv(p/'bootstrap.csv'))
for name in ('hp_c4_independent_reconstruction','hp_c4_source_matched_reconstruction'):
    p=W/name
    if (p/'metrics.json').exists():
        q=json.loads((p/'metrics.json').read_text());assert np.isclose(verify(p/'oof.csv'),q['weighted_f1'])
        display(pd.Series(q))"""),
md("## Rotation and calibration diagnostics\nNo probability calibration fitted; ECE/NLL are descriptive development diagnostics."),
code("""p=W/'rotation_diagnostics'
if (p/'consistency.csv').exists():
    display(pd.read_csv(p/'consistency.csv'))
    display(pd.read_csv(p/'per_class_deltas.csv'))
    display(pd.read_csv(p/'calibration_diagnostics.csv'))"""),
md("## New fine-tuning screens\nSingle-fold fixed 12-epoch outcomes, not pooled OOF. Training scripts write a resumable checkpoint after every epoch. Real-grey labels are diagnostic hypotheses."),
code("""rows=[]
for p in sorted(W.glob('DELL-W3-*')):
    if not (p/'config.json').exists():continue
    c=json.loads((p/'config.json').read_text())
    a=pd.read_csv(p/'train_ids.csv');assert set(a.group).isdisjoint(set(d[d.fold==c['fold']].group))
    if (p/'metrics.json').exists():
        m=json.loads((p/'metrics.json').read_text());r={'run':p.name,'status':'complete','seconds':m['seconds']}
        for k in ('single','c4'):
            assert np.isclose(verify(p/f'{k}_predictions.csv',d[d.fold==c['fold']]),m[k]['weighted_f1'])
            r[k]=m[k]['weighted_f1']
        if 'd4' in m:
            assert np.isclose(verify(p/'d4_predictions.csv',d[d.fold==c['fold']]),m['d4']['weighted_f1']);r['d4']=m['d4']['weighted_f1']
        if 'synthetic' in m:r['synthetic']=m['synthetic']['weighted_f1'];r['grey_diagnostic']=m['real_grey_diagnostic']['weighted_f1']
        rows.append(r)
    else:rows.append({'run':p.name,'status':'pending'})
display(pd.DataFrame(rows))
p=W/'adaptive_confirmation'
if (p/'selection.json').exists():display(pd.Series(json.loads((p/'selection.json').read_text())))
if (p/'summary.csv').exists():display(pd.read_csv(p/'summary.csv'))
if (p/'seed_variance.json').exists():display(pd.Series(json.loads((p/'seed_variance.json').read_text())))"""),
md("## Reproduction\nUse the isolated worktree, locked environment and documented PYTHONPATH. Execute dell_wave3_ensemble.py, dell_wave3_descriptor_audit.py, dell_wave3_rotation.py, dell_wave3_fixed_pooling.py, dell_wave3_train.py as documented in RESEARCH_LOG_DELL.md. This notebook verifies saved results, not a replacement for training scripts.")
]
book=n.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
NotebookClient(book,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
n.write(book,N);print(N)
