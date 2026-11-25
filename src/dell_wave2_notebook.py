"""Generate/execute an audit notebook; the separate Wave 2 scripts perform training."""
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[1]
N=ROOT/'src/dell_wave2_finetuning_corruption.ipynb'
def md(s):return nb.v4.new_markdown_cell(s)
def code(s):return nb.v4.new_code_cell(s)
cells=[
md("# Dell Wave 2 — executed artifact audit\nThis notebook verifies already saved experiments, not a fresh training execution. No fold 0 prediction or evaluation. Run the corresponding Python scripts to reproduce the actual training. Fixed 12-epoch schedule, no checkpoint selection against evaluation labels. All comparisons are development-only."),
code("""from pathlib import Path
import json, hashlib
import pandas as pd, numpy as np
from IPython.display import display
from sklearn.metrics import f1_score
ROOT=Path.cwd()
if not (ROOT/'outputs').exists():ROOT=ROOT.parent
W=ROOT/'outputs/runs/dell/wave2'
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
assert sha(ROOT/'outputs/manifests/data_manifest_v1.csv')=='99caedaf0b40c0588842b82c819d60d6e68b7edadf8b255e5c3b00b7721655b9'
assert sha(ROOT/'outputs/splits/split_v1.csv')=='bad273c3a8f3e6e651359f2450c9636250bc3a6f0c0ec7e555d650e46e63c9db'
m=pd.read_csv(ROOT/'outputs/manifests/data_manifest_v1.csv')
assert m.groupby('group').fold.nunique().max()==1
d=m[(m.fold!=0)&~m.grey&~m.blank&(m.overlay_decision=='clean')]
assert len(d)==2382
display(d.groupby('fold').size().rename('clean_count'))"""),
md("## Hardware qualification and frozen-prefix cache\nLast convolutional stage + projection and affine normalization parameters; all BN running statistics stay frozen. FP32/BF16/FP16 qualification is short, not evidence of long-run mixed precision equivalence."),
code("""q=pd.DataFrame(json.loads((W/'qualification.json').read_text()))
display(q.drop(columns=['losses'],errors='ignore'))
p=json.loads((W/'prefix_metadata.json').read_text())
assert sha(W/'efficientnet_prefix_fp32.npz')==p['sha256']
display(pd.Series(p))"""),
md("## Direct grey-image pairs\nIdentity-aligned photometric evidence, including alternative D4 alignments. Eligibility is probabilistic and does not establish the corrected label independently."),
code("""g=pd.read_csv(W/'grey_pair_audit_v2/grey_corrections_v2.csv')
gm=json.loads((W/'grey_pair_audit_v2/summary.json').read_text())
assert sha(W/'grey_pair_audit_v2/grey_corrections_v2.csv')==gm['correction_sha256']
assert len(g)==721 and (g.fold!=0).all()
display(g.groupby('fold').accepted.agg(['sum','count']))
display(g[['gain_r','gain_g','gain_b','rmse','aligned_clipped_smoothed_corr']].describe())"""),
md("## EfficientNet fine-tuning\nFixed final-epoch evaluation on fold 4; statuses are read from actual completed metrics. The cached prefix is equivalent to deterministic frozen-prefix evaluation, with no image augmentation. No best-validation checkpoint selection. Incomplete jobs are excluded from the metrics table."),
code("""def verify(p, ref):
    z=pd.read_csv(p).sort_values('id').reset_index(drop=True)
    r=ref.sort_values('id').reset_index(drop=True)
    assert z[['id','label','fold','group']].equals(r[['id','label','fold','group']])
    probs=z[[f'p{k}' for k in range(10)]].to_numpy()
    assert np.allclose(probs.sum(1),1,atol=1e-5)
    assert np.array_equal(probs.argmax(1),z.pred)
    return f1_score(z.label,z.pred,average='weighted',zero_division=0)
rows=[]
for a in sorted(W.glob('DELL-W2-00*_fold4_seed42_ep12')):
    c=json.loads((a/'config.json').read_text())
    if (a/'metrics.json').exists():
        z=json.loads((a/'metrics.json').read_text())
        assert np.isclose(verify(a/'predictions.csv',d[d.fold==4]),z['weighted_f1'])
        rows.append(dict(run=a.name,status='complete',weighted_f1=z['weighted_f1'],macro_f1=z['macro_f1'],trainable=z['trainable'],seconds=z['seconds']))
    else:
        h=pd.read_csv(a/'history.csv') if (a/'history.csv').exists() else pd.DataFrame()
        rows.append(dict(run=a.name,status=f'no final metrics; {len(h)} epochs saved',trainable=c['trainable']))
display(pd.DataFrame(rows))"""),
md("## Corruption ablation\nFrozen EfficientNet and fixed update count, train-only photometry, clean fold4 evaluation. Real grey diagnostic labels remain hypothesized. Synthetic validation uses training-pair photometry on the clean fold4 images."),
code("""a=W/'corruption_fold4_followup_seed42'
if (a/'summary.csv').exists():
    tab=pd.read_csv(a/'summary.csv')
    for row in tab.itertuples():
        for t in ('clean','synthetic'):
            assert np.isclose(verify(a/row.arm/f'{t}_predictions.csv',d[d.fold==4]),getattr(row,t+'_weighted_f1'))
        p=pd.read_csv(a/row.arm/'train_examples.csv')
        assert set(p.group).isdisjoint(set(d[d.fold==4].group))
        assert np.isclose(p.sampling_probability.sum(),1)
    display(tab)
else: print('follow-up incomplete')"""),
md("## Four-fold frozen representation fusion and fixed probability ensembles\nSeparate fold-fitted classifiers; no learned ensemble weights. Pooled OOF F1 differs from single fold4 screening and is not outer-validation performance."),
code("""f=W/'frozen_cross_backbone_oof'
t=pd.read_csv(f/'summary.csv')
for r in t.itertuples():assert np.isclose(verify(f/r.representation/'oof.csv',d),r.weighted_f1)
display(t)
e=W/'fixed_ensemble_oof'; t=pd.read_csv(e/'summary.csv')
for r in t.itertuples():assert np.isclose(verify(e/f'{r.ensemble}_oof.csv',d),r.weighted_f1)
display(t)
display(pd.DataFrame(json.loads((e/'bootstrap.json').read_text())).T)
b=W/'fold4_paired_bootstrap.csv'
if b.exists():display(pd.read_csv(b))"""),
md("## Reproduction\nTraining scripts: dell_wave2_finetune.py, dell_wave2_grey_pairs.py, dell_wave2_corruption_ablation.py, dell_wave2_corruption_followup.py, dell_wave2_fusion.py, dell_wave2_ensemble.py, dell_wave2_compare.py. See each script and RESEARCH_LOG_DELL.md for commands. Preserve previous artifact directories when rerunning; most scripts refuse to overwrite completed runs. The notebook is an executed audit, not a self-contained competition submission notebook.")
]
book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
NotebookClient(book,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
nb.write(book,N)
print(N)
