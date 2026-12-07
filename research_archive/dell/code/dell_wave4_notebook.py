"""Execute a reproducibility audit of available Wave4 artifacts (no model training)."""
from pathlib import Path
import nbformat as n
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[1];md=n.v4.new_markdown_cell;code=n.v4.new_code_cell
cells=[
md("# Wave 4 — central integration and submission readiness\nAudit of saved development-only results. No fold0 evaluation, test image reads, final training or test predictions. Candidate selection remains a draft."),
code("""from pathlib import Path
import sys,json,hashlib
import pandas as pd,numpy as np
from IPython.display import display
from sklearn.metrics import f1_score
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/'src'))
from dell_wave4_contract import clean,sha,checked_probs,template,approval
W=ROOT/'outputs/runs/dell/wave4'
d=clean().query('fold != 0').reset_index(drop=True)
assert len(d)==2382 and d.group.nunique()==2370
assert pd.read_csv(W/'clean_development.csv').equals(d)
assert len(template())==14736
display(d.groupby('fold').size())
p=json.loads((W/'model_provenance.json').read_text())
display(pd.Series({'HP verified files':p['hp']['files_verified'],'Dell seeds':list(p['dell']['seeds']),'X58 fold4 verified models':len(p['x58']['models'])}))"""),
md("## Verified HP fixed epoch and complete development OOF candidates\nAll candidate weights are fixed exploratory alternatives. Bootstrap intervals are conditional on fitted models, not a multiplicity-adjusted selection test."),
code("""def audit(path,ref):
    t=pd.read_csv(path/'ensemble_candidates.csv')
    for r in t.itertuples():
        q=checked_probs(path/f'{r.name}.csv',ref.id,ref)
        assert np.isclose(f1_score(ref.label,q.argmax(1),average='weighted'),r.weighted_f1)
    return t
s=audit(W/'oof_v1',d)
display(s[['name','weighted_f1','macro_f1','delta_vs_hp','ci_low','ci_high','rescued','harmed']])
display(pd.read_csv(W/'oof_v1/fold_metrics.csv').query("name in ['hp2','hp_dell_70','hp_dell_physical_80']"))"""),
md("## X58 single-fold complementarity\nOnly fold 4; checkpoint/source not in transferred archive. Do not compare with pooled scores."),
code("""f=d[d.fold==4].reset_index(drop=True);x=audit(W/'fold4_x58_v1',f)
display(x.head(12)[['name','weighted_f1','macro_f1','delta_vs_hp','ci_low','ci_high','rescued','harmed']])
display(pd.read_csv(W/'fold4_x58_v1/class_changes.csv').query("name in ['hp2','hp_x58_dell_equal']"))"""),
md("## Generalization, calibration and inference cost\nHistorical validation/public gap is not a proven causal effect; no new test diagnostics."),
code("""p=W/'generalization_diagnostics'
display(pd.read_csv(p/'selection_by_class.csv'))
display(pd.read_csv(p/'calibration.csv'))
display(pd.read_csv(W/'inference_cost_estimates.csv'))
display(pd.Series(json.loads((W/'dell_inference_benchmark/provenance.json').read_text())))
display(pd.Series(json.loads((W/'physical_inference_benchmark/provenance.json').read_text())))"""),
md("## Submission contract and authorization\nThe official sample submission is metadata only, not a model output. Native Dell and physical replay were executed; HP training adapter has only been syntax-checked. No final training or outer evaluation was run."),
code("""c=json.loads((W/'final_training_config.json').read_text())
assert c['status']=='DRAFT_NOT_AUTHORIZED' and not c['authorized_scopes']
for scope in ('outer','final','test'):
    try:approval(W/'final_training_config.json',sha(W/'final_training_config.json'),scope)
    except ValueError:pass
    else:raise AssertionError('draft accepted')
display(pd.Series(json.loads((W/'submission_contract_smoke.json').read_text())))
display(pd.Series(c['decision_rule']))"""),
md("## Reproduction and remaining blockers\nSee candidate_selection.md, submission_readiness.md, research_consolidation.md in outputs/runs/dell/wave4. HP seed transfer and full X58 OOF/native source are pending. Fold0 previously used historically and is not pristine. Team approval must precede any new outer/final/test stage.")
]
book=n.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
NotebookClient(book,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
n.write(book,ROOT/'src/dell_wave4_integration_readiness.ipynb');print('executed Wave4 notebook')
