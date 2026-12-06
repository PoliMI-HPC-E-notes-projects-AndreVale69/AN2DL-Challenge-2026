"""Build and execute a reproducible measured-results notebook, no training or test reads."""
import json
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
from hp_foundation import ROOT,OUT
W=OUT/"wave4"
p=ROOT/"src/hp_04_foundation_model_wave4.ipynb"
cells=[
nb.v4.new_markdown_cell("# HP Wave 4 — fold-safe knowledge transfer and adaptation depth\n\nIndependent submission V1: team-reported public weighted F1 **0.7846**, development pooled OOF 0.785618. This score is recorded, never used to tune hyperparameters. All experiments below use original clean development folds 1–4. Fold 0 and test images are excluded."),
nb.v4.new_code_cell("from pathlib import Path\nimport json, pandas as pd, numpy as np\nfrom IPython.display import display, Image\nW=Path('outputs/runs/hp/wave4')\ndef read(name): return json.loads((W/name).read_text())\nprint('Development-only research; no competition inference')"),
nb.v4.new_markdown_cell("## Fold-specific teacher targets\nEach teacher was fitted on exactly the student training folds, not on the evaluation fold or any associated group. These are **in-sample soft targets**, not OOF predictions. For each image and temperature T we average four softmax(z_v/T) distributions. Scaling after averaging logits is a different operation. The saved logits allow downstream students to reproduce arbitrary temperatures without re-running the teacher."),
nb.v4.new_code_cell("teachers=[]\nfor f in sorted((W/'teachers').glob('fold*/provenance.json')):\n m=json.loads(f.read_text()); train=pd.read_csv(f.parent/'training_membership.csv'); val=pd.read_csv(f.parent/'evaluation_membership.csv'); z=np.load(f.parent/'teacher_logits.npz'); assert not set(train.group)&set(val.group); assert not set(train.id)&set(val.id); assert z['logits'].shape==(len(train),4,10); teachers.append({k:m[k] for k in ['evaluation_fold','training_folds','target_count','evaluation_count','seconds','leakage_validation']})\ndisplay(pd.DataFrame(teachers))"),
nb.v4.new_markdown_cell("## Adaptation depth and fixed training\nDINOv2 has 12 transformer blocks. The two-block baseline caches the output after block 10; four-block adaptation requires a fresh prefix after block 8. Frozen final normalization is retained. Trainable parameters are the suffix and CLS head. AdamW, dropout, random C4, 20 epochs and the effective batch size are fixed. Microbatch changes only if required by hardware; dropout RNG and rounding can differ. The screening promotion gate is +0.005 on fold 4, followed by independent additional-fold evidence."),
nb.v4.new_code_cell("for f in sorted(W.glob('prefix*/qualification.json')):\n print(f.parent.name,json.loads(f.read_text()))\nif (W/'train_folds.csv').exists(): display(pd.read_csv(W/'train_folds.csv'))\nif (W/'promotion.json').exists(): print(read('promotion.json'))"),
nb.v4.new_markdown_cell("## Out-of-fold results, uncertainty and calibration\nWeighted F1 weights per-class F1 by support; macro F1 treats ten classes equally. Group bootstrap resamples duplicate groups to preserve within-group dependence. Equal-weight seed ensembles average probabilities. NLL, Brier and ECE characterize probability quality; reliability diagrams and high-confidence errors are descriptive, with no temperature fitted on these evaluation folds."),
nb.v4.new_code_cell("if (W/'oof_summary.json').exists(): display(pd.DataFrame(read('oof_summary.json')))\nif (W/'seed_diversity.json').exists(): display(pd.DataFrame(read('seed_diversity.json')))\nfor f in sorted((W/'oof').glob('*/metrics.json')):\n m=json.loads(f.read_text()); print(f.parent.name, {k:m.get(k) for k in ['weighted_f1','macro_f1','nll','brier','ece15','high_confidence_errors','paired_vs_two_block_seed42']}); print('Per-class and confusion:',{k:v for k,v in m.items() if 'class' in k or 'confusion' in k});\n if (f.parent/'reliability.png').exists(): display(Image(filename=str(f.parent/'reliability.png')))"),
nb.v4.new_markdown_cell("## Interpretation and limitations\nExamine disturbed galaxies (class 0), tight/loose spirals, bars and edge-on bulges using the stored per-class scores and confusion matrix. Do not relabel examples. Fold-4 screens are exploratory; a single seed or ensemble is not selected by its best fold. No automatic submission or leaderboard-based selection. LoRA and additional depth are conditional research, not assumed improvements.")
]
n=nb.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}})
NotebookClient(n,timeout=300,kernel_name="python3",resources={"metadata":{"path":str(ROOT)}}).execute();nb.validate(n);nb.write(n,p)
parts=["# Wave 4 measured research report","Team-reported independent public F1 0.7846; original submission unchanged.","## Teacher bundles"]
for f in sorted(W.glob("teachers/fold*/provenance.json")):
 m=json.loads(f.read_text());parts.append(f"Fold {m['evaluation_fold']}: {m['target_count']} targets; teacher training folds {m['training_folds']}; leakage checks passed; checkpoint {m['teacher_checkpoint_sha256']}.")
for name in ["train_folds.csv","oof_summary.json","seed_diversity.json","promotion.json"]:
 f=W/name
 if f.exists():parts.extend(["## "+name,"~~~",f.read_text(),"~~~"])
parts.append("Limitations: fold4 screening is exploratory; no fitted calibration temperature; no new competition submission; no nested teachers; LoRA deferred unless primary evidence justifies it.")
(W/"research_report.md").write_text("\n\n".join(parts)+"\n")
with (ROOT/"src/RESEARCH_LOG_HP.md").open("a") as f:f.write("\n\n### Wave 4 measured results\n"+ "\n".join(parts)+"\n")
