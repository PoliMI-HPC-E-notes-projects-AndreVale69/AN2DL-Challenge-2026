"""Execute a reproducibility notebook from measured integration and pilot artifacts."""
from pathlib import Path
import argparse,nbformat
from nbclient import NotebookClient
from dell_wave4_contract import ROOT
def main():
    a=argparse.ArgumentParser();a.add_argument('--stage',choices=['integration','kd'],required=True);x=a.parse_args()
    md=nbformat.v4.new_markdown_cell;cc=nbformat.v4.new_code_cell
    cells=[md('# Dell Wave 6 — heterogeneous ensemble integration and offline distillation\n\nAll model selection uses only original clean development folds 1–4. The fixed grid is unchanged; no competition score tuning.'),
    cc("from pathlib import Path\nimport json,pandas as pd,numpy as np\nfrom IPython.display import display\nROOT=Path.cwd(); O=ROOT/'outputs/runs/dell/wave6'; G=O/'complete_oof_final_grid'\nload=lambda name:json.loads((O/name).read_text())\nprint((O/'experimental_protocol.md').read_text())"),
    md('## Provenance and complete OOF results\nAll fixed-schedule member predictions use the same original 2,382 IDs and 2,370 groups. Paired confidence intervals are nominal and model selection is exploratory.'),
    cc("r=load('integration_verification.json'); print('Rows',r['rows'],'groups',r['groups'],'matrices',r['candidate_matrices'])\nrank=pd.read_csv(G/'ensemble_candidates.csv');display(rank[['name','weighted_f1','macro_f1','nll','ece15','delta_vs_hp','ci_low','ci_high','rescued','harmed']])"),
    cc("f=pd.read_csv(G/'class_changes.csv');display(f.pivot(index='label',columns='name',values='f1')[['hp','hp_three_seed','dell','x58','hp_x58_equal','hp_x58_dell_60','hp_dell_70']])\nmc=pd.read_csv(G/'member_complementarity.csv'); display(mc[mc.a.isin(['hp','dell','x58']) & mc.b.isin(['hp','dell','x58'])])"),
    md('## Distillation design\nThe fold-specific teacher is trained only on the student training folds. This pilot uses offline in-sample soft targets rather than nested cross-fitting. C4 probability mean at T=4, not softmax of mean logits, and no extra softmax of targets. The Dell student preserves its existing clean CE and fixed schedule.'),
    cc("print((O/'distillation_tests.log').read_text())\nprint((ROOT/'src/dell_wave6_student.py').read_text().split('def loss(')[1].split('def validate_teacher')[0])")]
    if x.stage=='kd':
        cells += [cc("display(load('teacher_fold4/provenance.json'))\ndisplay(load('student_smoke.json'))"),
        md('## Pilot results and promotion decision\nPaired group bootstrap compares the two matched fixed-schedule students. Teacher evaluation outputs are diagnostic only, never student training targets.'),
        cc("r=load('fold4_pilot_comparison.json');display(pd.DataFrame([r['baseline'],r['distilled']],index=['baseline','KD'])[['weighted_f1','macro_f1','nll','ece15','accuracy']]);display(r['paired_group_bootstrap']);display(load('kd_promotion.json'));display(pd.DataFrame({'baseline':r['baseline']['per_class_f1'],'KD':r['distilled']['per_class_f1']}))"),
        cc("if (O/'confirmation_folds123.json').exists():\n display(load('confirmation_folds123.json'))\n display(load('complete_four_fold_comparison.json'))\nelse: print('No promotion beyond screening fold.')")]
    n=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    path=ROOT/'src'/f'dell_wave6_{x.stage}.ipynb';assert not path.exists()
    NotebookClient(n,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbformat.write(n,path);print('EXECUTED',path)
if __name__=='__main__':main()
