"""Measured Wave 5 report and executed notebook; no fitting or inference."""
import sys,json
from pathlib import Path
import pandas as pd,numpy as np
import nbformat as nb
from nbclient import NotebookClient
from hp_wave5_audit import W5,ROOT,STRICT
from hp_foundation import sha
def read(p):return json.loads(p.read_text())
def fmt(x):return f"{x:.6f}" if isinstance(x,(float,np.floating)) else str(x)
def table(rows,cols):
    if not rows:return "No completed fits in this scope."
    return "\n".join(["| "+" | ".join(cols)+" |","|"+"|".join(["---"]*len(cols))+"|"]+["| "+" | ".join(fmt(r.get(k,"—")) for k in cols)+" |" for r in rows])
def main():
    final="--final" in sys.argv
    a=read(W5/"audit.json");pr=read(W5/"probes/summary.json");dep=read(W5/"dell_dependency.json");quals=[read(p) for p in sorted((W5/"qualification").glob("*/qualification.json"))]
    folds=[read(p) for p in sorted((W5/"train").glob("*/*/metrics.json"))]
    oof=read(W5/"oof_summary.json") if (W5/"oof_summary.json").exists() else []
    decisions=read(W5/"decisions.json") if (W5/"decisions.json").exists() else {}
    state="Primary research complete (conditional dependencies may remain)" if final else "Interim: audit, frozen probes and qualification measured; adaptation fits incomplete"
    report=["# HP Wave 5 — Advanced foundation adaptation","**Status:** "+state,"## 1. Executive summary and historical context",
    "Team-reported public scores: HP2 .7846, previous team best .8026, HP4/X58-42 .8274, HP4/X58-42/43 .8282. Historical HP4 OOF .803721; V3 OOF .811101. These are not strict Wave 5 metrics and were not used to tune experiments.",
    "Astra's most consequential finding is the conservative identity firewall, not new labels. Refit matched HP4 under that firewall before attributing gains to architecture.",
    "## 2. Dataset audit and source-family isolation",
    f"Strict development membership: {a['eligible_count']} rows / {a['strict_groups']} safety groups; {a['embargoed_count']} historical clean development rows excluded. Folds {a['fold_counts']}. Manifest SHA-256 {a['strict_manifest_sha256']}. All four Astra pilot manifests checked against original clean IDs, labels, folds, original groups and safety ledger. No fold0 pixels or related families enter research.",
    "Astra: 4,328 labelled files, 2,985 clean rows representing 2,982 inferred source families, 328/332 overlays linked to clean, 993/996 grey rows linked to clean; no verified new independent labels. 272 cross-fold or locked-family embargoes plus six conflicting clean labels. Seven training-side borderlines require human review. Brightness restoration reduced pixel error without evidence of improved morphology; guarded shifts and conditional 0/6/7 losses failed gates. Do not repeat automatic recovery or relabeling.",
    "## 3. Hardware, precision and cache audit",
    f"GPU {a['environment']['gpu']}, capability {a['environment']['capability']}; Python {a['environment']['python']}, torch {a['environment']['torch']}, CUDA {a['environment']['cuda']}. Native BF16 supported: {a['environment']['bf16_supported']}. Host CUDA works unlike Astra's sandbox. Previous six-block batch32 OOM during backward included optimizer/gradient/activation and resident device memory; one isolated step was insufficient. New qualification compares partitions of effective batch32, runs four real updates including AdamW state, checks gradients/frozen hashes and saves/restores state.",
    "FP32 retained: historical ViT-B batch8 frozen FP32 15.51 img/s vs FP16 8.96 img/s; this is not a claim about every FP16 training regime. Verified existing block8 and block6 prefix caches are indexed only by eligible IDs. No new multi-GiB cache or deletion. Full-depth Q/V LoRA requires raw training rendering and checkpointing, no reusable transformer prefix. Gradient accumulation reduces activation footprint, actual last effective batch normalization is preserved, stochastic dropout/rounding may differ.",
    table([dict(experiment=q["experiment"],parameters=q["trainable_parameters"],micro=q["spec"]["micro"],accum=q["accum"],allocated=q["hardware"]["peak_allocated_mib"],reserved=q["hardware"]["peak_reserved_mib"],gradient_l2=q["gradient_relative_l2"],img_s=q["images_per_second"],estimated_fold_s=q["estimated_fold_training_seconds"],safe=q["safe"],merge_error=q["merge_max_abs_logit_error"]) for q in quals],["experiment","parameters","micro","accum","allocated","reserved","gradient_l2","img_s","estimated_fold_s","safe","merge_error"]),
    "## 4. Frozen representation screen",
    table(pr["results"],["experiment","weighted_f1","macro_f1","nll","ece15","trainable_parameters","seconds","exposures","updates"]),
    "The base CLS+radial+intermediate8 vector is the strongest observed frozen probe. Three annuli preserve radial information lost in global pooling. The block-8 patch means are appended to the final CLS/radial vector. All probes use per-image LayerNorm, fixed 24 epochs and matched exposures. This is frozen-head evidence, not proof of fine-tuned HP4 superiority. Final-layer CLS+radial passed the predeclared gate for an independent HP4 head ablation; multilevel adaptive heads remain a hypothesis.",
    "Existing pinned DINOv2-S/B weights compared. Official ViT-L/14 is a 300M-parameter generic LVD-142M pretrained backbone, Apache-2.0 (https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md). Official weight HEAD HTTP 200, 1,217,586,395 bytes. New download and other families deferred pending current eligibility confirmation and bounded compute. No evidence that a different family is better or worse.",
    "## 5. Controlled adaptation and PEFT",
    "HP4 uses the same architecture, seed, dropout, LR, weight decay, schedule and random C4 as Wave4. Strict membership differs. Six original trainable blocks use micro16/accum2. Hybrid Q/V rank8 alpha16 adapters on blocks7–8 plus original last four blocks use block6 prefix, adapter LR3e-4. Full-depth Q/V rank8 freezes all original transformer weights, learns Q/V updates across 12 blocks plus CLS head, micro8/accum4 with non-reentrant activation checkpointing. LoRA initializes B=0; Q,V updates scale by alpha/rank=2, K unchanged. Qualification checks merged Q/V logits without mutating original weights.",
    "Fixed20, effective32, one view per source per epoch, matched exposure and optimizer updates within a fold. No evaluation-selected checkpoint. Each candidate requires realistic memory and compute qualification.",
    table(folds,["experiment","fold","weighted_f1","macro_f1","accuracy","nll","brier","ece15","final_loss","seconds","peak_allocated_mib","peak_reserved_mib","training_exposures","optimizer_updates","inference_seconds","targeted_confusions"]),
    "## 6. Small-data generalization and robustness",
    "Compare loss, weighted/macro F1, NLL/Brier/ECE, targeted 0↔7 and 6↔7 errors, per-class precision/recall/F1 and class-normalized confusion. No fitted temperature, repeated class-weight or layerwise-LR grid. C4 view agreement, single-view score and separate horizontal reflection stress on fold4 are descriptive. Seed42 fixed; strict seed replication needed after architecture evidence.",
    "## 7. Complete strict OOF results and uncertainty",
    table(oof,["experiment","weighted_f1","macro_f1","accuracy","nll","brier","ece15","mean_fold_f1","sd_fold_f1","confirmation_folds123_mean","trainable_parameters","seconds","paired_vs_strict_hp4","confirmed_standalone_gain"]),
    "Fold4 is exploratory. Paired group bootstrap intervals condition on fitted models and repeatedly explored folds, not complete model-selection or seed uncertainty. Historical HP4 is not a matched strict control.",
    "## 8. Corruption-aware adaptation and ensemble dependency",
    "Dell historical fold4 seed42 stageD results inspected without reading test statistics: permutation augmentation clean .742443→.745260, synthetic mixture_A .650533→.725232. One exploratory split, no strict confirmation or refreshed eligibility. No HP corruption intervention. When independently validated, transform training images before prefix extraction using a bounded identity-verified variant bank, match exposures, never reuse untransformed features.",
    "Historical HP4 and X58 fits use older duplicate-family safeguards. Restricting their predictions to strict IDs does not undo training leakage risks. Strict X58 seed42/43 OOF on this exact membership needed for valid fixed 50/50 and 50/25/25 comparisons. Strict manifest already delivered to Dell. No historical ensemble used for promotion.",
    "## 9. Decisions and next research direction",
    "Protocol gates frozen before adapted candidate results: >=0.005 weighted gain, no >0.005 macro drop, no >0.10 NLL increase, <=3 added targeted errors, realistic memory/runtime. At most two passing candidates receive rotating-fold confirmation; standalone confirmation requires >=0.005 pooled gain and gains on at least two of three confirmation folds. No final fit/submission authorized. Ensemble complementarity unresolved.",
    "~~~json",json.dumps(decisions,indent=2),"~~~",
    "## 10. Reproduction, artifacts and limitations",
    "Reproduce.md, protocol.json, audit.json and all source hashes define the run. Existing V1/V2/V3 digests verified. All new histories, checkpoints, configs, metrics and predictions saved. Transfer omits large caches and optimizer states. No Git commit/push, no competition-data research, no Kaggle upload. Live rules unavailable on recheck; existing authorized generic DINOv2 only. Instructor logbook checked Nov26; course RAG transfer learning vs fine-tuning, 2026_AN2DL_08_CNN_TL_Data_Scarcity.pdf p122. AI assistance: ChatGPT GPT-6.2 via MCP shell; team-reported Astra 6.2 and Dell Opus independent investigations. Exact dependencies recorded, no invented version identifiers.",
    "Initial probe-summary helper expected a prediction column; fixed by deriving argmax from saved probabilities, all five fitted artifacts preserved without refitting."]
    if not final:
        report.append("Interim limitations: HP4 control running. Six-block sustained training, LoRA predictive quality, full-depth feasibility, confirmation and best strict standalone model not yet known. Four-step qualification does not certify sustained training.")
    else:
        best=max(oof,key=lambda x:x["weighted_f1"]) if oof else None
        report+=["## 11. Explicit research answers",
        "Six or more: "+("Six-block fixed20 training completed." if any(m["experiment"]=="six_block" for m in folds) else "Qualification only or failed; sustained fit not established."),
        "LoRA: "+("Matched hybrid/full QV comparisons above; no unconditional claim." if any(m["experiment"] in ("hybrid_qv_r8","full_qv_r8") for m in folds) else "No completed PEFT fit."),
        "Full depth: "+("Completed full-QV fold pilot; inspect held-out results." if any(m["experiment"]=="full_qv_r8" for m in folds) else "Not established; see qualification and budget decisions."),
        "Alternative family: not tested, S vs B measured. Spatial representation: strong frozen evidence; "+("matched HP4 CLS+radial pilot completed." if any(m["experiment"]=="hp4_cls_radial" for m in folds) else "no completed adaptation claim."),
        "Corruption-aware: not tested; Dell dependency unresolved. Best complete standalone: "+(f"{best['experiment']} {best['weighted_f1']:.6f} (strict OOF; see confirmation)." if best else "not established."),
        "Best heterogeneous contribution: not established, strict X58 unavailable. Abandon unsupported grey/alien recovery and failed Astra shift/loss interventions, reject adaptation arms failing gates. Next: strict X58, independently confirm promising architectures and seed sensitivity, separate authorized competition proposal only if warranted."]
    fname="research_report.md" if final else "interim_report.md"
    (W5/fname).write_text("\n\n".join(report)+"\n")
    results=dict(status=state,strict_manifest_sha256=sha(STRICT),historical=dict(hp4=.8037214810291377,v3=.81110136962214,public_v3=.8282),probe_results=pr,qualification=quals,completed_folds=folds,complete_oof=oof,decisions=decisions,dell_dependency=dep,protocol_sha256=sha(W5/"protocol.json"))
    (W5/("results.json" if final else "interim_results.json")).write_text(json.dumps(results,indent=2)+"\n")
    (W5/"reproduce.md").write_text("""# Wave 5 reproduction

Use repository root and the validated CUDA uv environment, no sync.
Do not rerun over existing outputs. For a new run preserve the strict membership
and use a new dedicated output directory.

    uv run --locked --no-sync python src/hp_wave5_audit.py
    uv run --locked --no-sync python src/hp_wave5_probes.py
    uv run --locked --no-sync python src/hp_wave5_train.py qualify hp4_control
    uv run --locked --no-sync python src/hp_wave5_train.py qualify six_block
    uv run --locked --no-sync python src/hp_wave5_train.py fit hp4_control --fold 4

The controller waits for the published first control, qualifies/fits candidates
serially, then runs remaining matched controls and at most two promotions:

    uv run --locked --no-sync python src/hp_wave5_pipeline.py

Report only, no training:

    uv run --locked --no-sync python src/hp_wave5_report.py --final

Original source hashes and cache metadata are in audit.json. Fixed parameters
and gates are in protocol.json. Last checkpoint includes optimizer/scheduler
state; final is predetermined epoch20 trainable state. No fold0/test CLI.
""")
    cells=[
      nb.v4.new_markdown_cell("# HP Wave 5 — measured foundation adaptation\n"+state+"\n\nStrict development folds 1–4 only. Public scores historical, never used in selection."),
      nb.v4.new_code_cell("from pathlib import Path\nimport json, pandas as pd, numpy as np\nfrom IPython.display import display\nW=Path('outputs/runs/hp/wave5')\nd=pd.read_csv(W/'strict_development.csv')\nassert len(d)==2104 and d.groupby('group').fold.nunique().max()==1\ndisplay(d.groupby('fold').size().rename('eligible images'))"),
      nb.v4.new_markdown_cell("## Frozen representations\nViT-B/14 input: 16×16 patch grid. Annuli average patch embeddings within increasing radius. Intermediate block8 features precede the final four blocks. Equal source-exposure and optimizer budget."),
      nb.v4.new_code_cell("r=json.loads((W/'probes/summary.json').read_text())\ndisplay(pd.DataFrame(r['results']))"),
      nb.v4.new_markdown_cell("## Memory-efficient adaptation\nAdamW stores first/second moments. Smaller microbatches preserve effective batch. LoRA Q/V rank8 learns B@A scaled by 2, base and K frozen. Checkpointing recomputes activations."),
      nb.v4.new_code_cell("q=[json.loads(p.read_text()) for p in sorted((W/'qualification').glob('*/qualification.json'))]\ndisplay(pd.DataFrame([{**{k:v[k] for k in ['experiment','trainable_parameters','accum','gradient_relative_l2','images_per_second','safe','merge_max_abs_logit_error']},**v['hardware']} for v in q]))"),
      nb.v4.new_markdown_cell("## Adaptation outcomes\nFixed epoch20. Group bootstrap conditional on fitted models; separate reflection stress and per-class metrics."),
      nb.v4.new_code_cell("f=W/'train_folds.csv'\nif f.exists(): display(pd.read_csv(f))\nelse: print('No completed adaptation fits at this snapshot.')\nf=W/'oof_summary.json'\nif f.exists(): display(pd.DataFrame(json.loads(f.read_text())))\nfor p in sorted((W/'train').glob('*/*/metrics.json')):\n m=json.loads(p.read_text()); print(p.parent, 'targeted errors',m['targeted_confusions']); display(pd.DataFrame(m['per_class']).T); display(pd.DataFrame(m['confusion_normalized']))"),
      nb.v4.new_markdown_cell("## Decisions\nAstra firewall changes denominator. Strict X58 controls needed before ensemble claims. No recovered labels or unvalidated corruption policy."),
      nb.v4.new_code_cell("p=W/'decisions.json'\nprint(json.loads(p.read_text()) if p.exists() else 'Adaptation screening in progress')"),
    ]
    n=nb.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}})
    NotebookClient(n,timeout=300,kernel_name="python3",resources={"metadata":{"path":str(ROOT)}}).execute();nb.validate(n)
    name=ROOT/"src/hp_05_foundation_model_wave5.ipynb" if final else W5/"interim_notebook.ipynb"
    nb.write(n,name)
    log=ROOT/"src/RESEARCH_LOG_HP.md";marker="## Wave 5 — measured final research" if final else "## Wave 5 — strict audit and initial measured results"
    if marker not in log.read_text():
        with log.open("a") as f:f.write("\n\n"+marker+"\n\n"+"\n".join(report)+"\n")
    print("REPORT",W5/fname,name,flush=True)
if __name__=="__main__":main()
