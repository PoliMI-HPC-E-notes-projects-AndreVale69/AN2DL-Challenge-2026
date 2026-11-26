"""Generate and execute a notebook from actual Wave5 evidence (never fake outputs).
The expensive training is in versioned scripts; notebook records exact calls and
displays existing measured outputs instead of silently retraining models.
"""
from pathlib import Path
import argparse,nbformat
from nbclient import NotebookClient
from dell_wave4_contract import ROOT
O=ROOT/'outputs/runs/dell/wave5'
def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['audit','results'],required=True);a=p.parse_args()
    md=nbformat.v4.new_markdown_cell;cc=nbformat.v4.new_code_cell
    cells=[md('# Dell Wave 5 — paired consistency and reliable-data efficiency\n\nDevelopment folds 1–4 only. No fold-0 evaluation, competition test images, test-dependent selection or new submission. The prior Dell final submission remains immutable.\n\nThis executed analysis notebook reads recorded experiment artifacts; the full training implementation is in the pinned Wave 5 scripts. It does not rerun expensive model fitting.'),
    cc("from pathlib import Path\nimport json, pandas as pd, numpy as np\nfrom IPython.display import display\nROOT = Path.cwd()\nO = ROOT/'outputs/runs/dell/wave5'\nassert O.exists()\nload = lambda name: json.loads((O/name).read_text())\nprint((O/'experimental_protocol.md').read_text())"),
    md('## Pair evidence\nOriginal v1 folds and clean labels remain unchanged. The review’s dataset-wide v2 proposal is not adopted. Grey targets are hypotheses, not independently verified truth.'),
    cc("r=load('pair_manifest_report.json')\ndisplay(pd.Series(r['verified_counts']))\ndisplay(pd.DataFrame(r['fold_counts']).T)\nprint('Eligible pairs:',r['eligible_pairs'],'source groups:',r['eligible_groups'])\ndisplay(pd.Series(load('pair_pixel_audit_report.json')))"),
    md('## Equivalence and objectives\nClean CE uses the ordinary dropout head. The auxiliary embedding target is stop-gradient; the raw encoder output is compared by cosine. For prediction KL, target = softmax(clean) detached, input = log_softmax(grey), T=1. The deterministic auxiliary head omits dropout but shares the learned parameters. Pair sums are divided by expected eligible groups per update; one copy per group per epoch.'),
    cc("print((O/'equivalence_reference.log').read_text().split('Ran 26 tests')[-1])\nprint((O/'objective_unit_tests.log').read_text())\nimport ast\nsrc=ROOT/'src/dell_wave5_train.py'\ntext=src.read_text();tree=ast.parse(text)\nfor name in ('deterministic_logits','auxiliary','nested_subsets','partition'):\n node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)\n print(ast.get_source_segment(text,node),'\\n')"),
    md('## Reproduction\nFrom this worktree use the locked environment and targeted dependencies. Commands below are the actual versioned pipeline; run only in a new experiment output directory or with explicitly verified completed artifacts.'),
    cc("print('export PYTHONPATH=\"$PWD/outputs/runs/dell/direct_deps\" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1')\nprint('uv run --locked --no-sync python src/dell_wave5_cache.py')\nprint('uv run --locked --no-sync python src/dell_wave5_train.py pipeline')\ndisplay(load('environment.json'))")]
    if a.stage=='results':
        cells += [md('## Cache provenance and XPU qualification'),cc("display(load('cache_report.json'))\ndisplay(pd.DataFrame(load('objective_smoke.json')))\ndisplay(load('strength_rationale.json'))"),
        md('## Fixed fold-4 screening\nAll arms share clean exposure, updates and the original fixed schedule. Only the auxiliary branch differs. Grey robustness is diagnostic, and selection is based on clean generalization.'),
        cc("screen=pd.read_csv(O/'fold4_screening.csv');display(screen)\ndisplay(pd.DataFrame(load('fold4_group_bootstrap.json')))\ndisplay(load('promotion.json')['selected'])"),
        md('## Rotating-fold comparison\nSelection used fold 4; all pooled results remain exploratory. A nominal paired group bootstrap is not independent confirmation.'),
        cc("display(load('rotating_oof.json'))\ndisplay(load('historical_reference_comparison.json'))"),
        md('## Nested learning curves\nFixed epochs and fixed optimizer updates answer different questions. Actual row and group counts are saved.'),
        cc("lc=pd.read_csv(O/'learning_curves.csv');display(lc)\nimport matplotlib.pyplot as plt\nfor name,g in lc.groupby('budget'):\n plt.plot(g.actual_rows,g.weighted_f1,marker='o',label=name)\nplt.xlabel('Clean training rows');plt.ylabel('Fold-4 weighted F1');plt.legend();plt.show()"),
        md('## Final development status\nNegative results and non-promoted configurations remain part of the evidence. No new competition submission is implied.'),
        cc("display(load('pipeline_complete.json')['status'])\ndisplay(load('pipeline_complete.json')['promoted'])")]
    nb=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    path=ROOT/'src'/f'dell_wave5_{a.stage}.ipynb'
    assert not path.exists(),f'refuse overwrite {path}'
    NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbformat.write(nb,path);print('EXECUTED',path)
if __name__=='__main__':main()
