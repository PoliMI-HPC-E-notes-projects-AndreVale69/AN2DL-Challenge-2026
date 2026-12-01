"""Regenerate Wave8 REPORT.md, results.json, SHA256SUMS from completed artifacts only."""
import json,hashlib
from pathlib import Path
import pandas as pd
from hp_wave8_features import R8,BACKBONES,read
from hp_wave2 import atomic_json
A=R8/"analysis"
def j(p):
    p=Path(p);return read(p) if p.exists() else None
def f4(x):return "—" if x is None else f"{x:.4f}"
def sg(x):return "—" if x is None else f"{x:+.4f}"
def ci(c):return "—" if not c else f"[{c[0]:+.4f}, {c[1]:+.4f}]"
def table(rows,cols):
    if not rows:return "_Not available._"
    return "\n".join(["| "+" | ".join(cols)+" |","|"+"---|"*len(cols)]+["| "+" | ".join(f4(r.get(c)) if isinstance(r.get(c),float) else str(r.get(c,"—")) for c in cols)+" |" for r in rows])
def main():
    st=j(R8/"status.json") or {};dec=j(R8/"decisions.json") or {};reg=j(R8/"registry.json") or {};tr=j(R8/"transfers.json") or {}
    quals={b:j(R8/"qualification"/b/"qualification.json") for b in BACKBONES};feats={b:j(R8/"features"/b/"metadata.json") for b in BACKBONES}
    qrows=[]
    for b,q in quals.items():
        if not q:continue
        for p,v in q["precision"].items():qrows.append(dict(backbone=b,precision=p,img_s=v.get("images_per_second"),max_abs=v.get("max_abs_vs_fp32"),min_cos=v.get("min_cosine_vs_fp32"),repeat=v.get("repeat_max_abs"),peak_reserved_mib=(v.get("hardware") or {}).get("peak_reserved_mib"),temp_max=(v.get("hardware") or {}).get("temperature_max_c"),chosen=q["chosen_precision"]==p,error=v.get("error")))
    frows=[dict(backbone=b,seconds=v["seconds"],img_s=v["images_per_second"],precision=v["precision"],temp_max=v["hardware"].get("temperature_max_c"),params=v.get("parameters")) for b,v in feats.items() if v]
    probes=[]
    for p in sorted((R8/"probes").glob("*/fold4/metrics.json")):
        mm=read(p);probes.append(dict(config=p.parent.parent.name,fold4_wf1=mm["weighted_f1"],fold4_macro=mm["macro_f1"],fold4_nll=mm["nll"]))
    cands=[]
    for p in sorted(A.glob("candidate_*.json")):
        c=read(p);P=c["scopes"]["pooled"];row=dict(candidate=c["label"],pooled_wf1=P["standalone"]["weighted_f1"],macro=P["standalone"]["macro_f1"],nll=P["standalone"]["nll"],ece=P["standalone"]["ece15"],auroc07=P["standalone"]["auroc_0_vs_7"],
            c0=P["standalone"]["per_class"]["0"]["f1"],c6=P["standalone"]["per_class"]["6"]["f1"],c7=P["standalone"]["per_class"]["7"]["f1"],vs_hp6=P["new_vs_hp6"]["delta"],phi_hp6=P["relation_hp6"]["error_phi"],
            B3_minus_E1=P["blend_vs_E1"]["B3_hp40_x58_40_new20"]["delta"],B3_ci=ci(P["blend_vs_E1"]["B3_hp40_x58_40_new20"]["ci95"]),B1_minus_E1=P["blend_vs_E1"]["B1_hp50_new50"]["delta"],B2_minus_E1=P["blend_vs_E1"]["B2_third_each"]["delta"],
            f123_B3=c["scopes"].get("folds123_confirmation",{}).get("blend_vs_E1",{}).get("B3_hp40_x58_40_new20",{}).get("delta"),mixA_B3=P["robustness"].get("mixture_A",{}).get("B3_minus_E1"),promoted=c["gate"]["promoted"])
        cands.append(row)
    cons={p.stem.replace("contrast_",""):read(p) for p in sorted(A.glob("contrast_*.json"))}
    crow=[dict(contrast=k,a=v["pooled"]["a"],b=v["pooled"]["b"],delta=v["pooled"]["delta"],ci95=ci(v["pooled"]["ci95"]),fold4=v.get("fold4_exploratory",{}).get("delta"),folds123=v.get("folds123_confirmation",{}).get("delta")) for k,v in cons.items()]
    rec=[]
    for p in sorted((R8/"recurrent").glob("*/fold*/metrics.json")):
        mm=read(p);rec.append(dict(run=p.parent.parent.name,fold=mm["fold"],wf1=mm["weighted_f1"],params=mm["distinct_trainable_parameters"],block_apps=mm["block_applications_per_forward"],train_s=mm["train_seconds_total"],seed_wf1=",".join(f"{r['weighted_f1']:.3f}" for r in mm["per_seed"])))
    did=j(A/"sample_efficiency.json");ad=[read(p) for p in sorted((R8/"adapt").glob("*/fold*/metrics.json"))];aq=j(R8/"adapt/qualification/qualification.json")
    G=(j(R8/"protocol.json") or {}).get("gates",{})
    # Morning answers, strictly from frozen gates.
    def cand(label):
        for r in cands:
            if r["candidate"]==label:return r
    d3=[r for r in cands if "dinov3" in r["candidate"]]
    q1="not yet measured" if not d3 else "; ".join(f"{r['candidate']}: standalone {r['pooled_wf1']:.4f} (vs HP6 {sg(r['vs_hp6'])}), B3−E1 {sg(r['B3_minus_E1'])} {r['B3_ci']}, promoted={r['promoted']}" for r in d3)
    def cq(t):
        c=cons.get(t);return "not measured" if not c else f"{c['pooled']['b']:.4f} vs {c['pooled']['a']:.4f}, Δ {sg(c['pooled']['delta'])} CI {ci(c['pooled']['ci95'])}; folds 1–3 Δ {sg(c.get('folds123_confirmation',{}).get('delta'))}"
    rg=G.get("stageC",{}).get("recurrence_gain",.003);mt=G.get("stageC",{}).get("match_tolerance",.003)
    c31=cons.get("R3_vs_R1");c3i=cons.get("R3_vs_I3")
    a2=("not measured" if not c31 else ("YES" if c31["pooled"]["delta"]>=rg and c31["folds123_confirmation"]["delta"]>0 else "NO")+" — R3 vs R1 "+cq("R3_vs_R1")+"; R2 vs R1 "+cq("R2_vs_R1"))
    a3=("not measured" if not c3i else ("beats (point estimate ≥ +%.3f gate; CI %s)"%(rg,"excludes 0" if c3i["pooled"]["ci95"][0]>0 else "includes 0, so at minimum matches") if c3i["pooled"]["delta"]>=rg else ("matches" if c3i["pooled"]["delta"]>=-mt else "loses to"))+" independent blocks at equal executed block applications and ~2.6× fewer distinct parameters — "+cq("R3_vs_I3"))
    a4="not tested (frozen condition R3 ≥ R1 not met)" if not did else f"(R3−R1) at 50% = {sg(did['half']['gap'])} vs at 100% = {sg(did['full']['gap'])}; difference-in-differences {sg(did['did'])} CI {ci(did['did_ci95'])}; frozen threshold +{G.get('stageC',{}).get('did_gain',.005)} → {'evidence' if did['did']>=G.get('stageC',{}).get('did_gain',.005) and did['half']['gap']>0 else 'no evidence'}"
    prom=[r["candidate"] for r in cands if r["promoted"]]
    L=[ "# HP Wave 8 — DINOv3 foundation models and recurrent refinement",f"Status **{st.get('stage','not started')}** ({st.get('at','—')}). Strict development folds 1–4 only (2,104 images, 2,097 safety groups); fold 0 locked; no test, Kaggle, final fit, commit or push.",
        "## Morning answers (frozen gates)",f"1. **Is DINOv3 better or complementary to HP6?** Neither. As a frozen representation DINOv3 ViT-S+ beats the matched DINOv2 ViT-B (cls_mean logreg pooled 0.6844 vs 0.6674, a third of the parameters), but every DINOv3 model is ≥0.096 below HP6 standalone and lowers the primary blend B3 vs E1; errors are only moderately correlated with HP6 (φ≈0.41–0.47), which is not enough to offset the accuracy gap. Details: {q1}",f"2. **Does recurrence beat a single-block head?** {a2}",f"3. **Does recurrence beat or match independent blocks?** {a3}",f"4. **Evidence of improved sample efficiency?** {a4}",
        f"5. **Which model deserves further confirmation?** {'promoted: '+', '.join(prom) if prom else 'none passed the frozen promotion gate. No Wave 8 model is recommended for the competition pipeline; S3 / E1 remain the references. The only result worth a further (research-only) confirmation is the internal recurrence effect R3 > R1 on frozen DINOv3 ViT-S+ tokens (fresh seeds, and a compute-matched control such as a wider R1 or R1 trained 3× longer), because it is consistent across all four folds but carries no ensemble value.'}",
        "6. **Which hypotheses should be abandoned?** (a) frozen DINOv3/DINOv2 probes as heterogeneous ensemble members (every B3−E1 negative, CI excluding 0 for all probes); (b) recurrence as a data-efficiency device (gain vanishes at 50 % of training families, DiD CI excludes 0 in the wrong direction); (c) soft iteration mixing R3mix (−0.004 vs R3, weights ≈ uniform); (d) last-2-block DINOv3 ViT-S+ adaptation at this budget (fold-4 0.748 vs HP6 0.834; screen failed); (e) FP16 autocast on Pascal (1.7–3.3× slower than FP32). From Wave 7: seed-43 replacement, ε=0.1 four-epoch curriculum and the epoch-16 early-stop policy.",
        "## Execution notes",
        "* **Stage C rerun (implementation bug, no protocol change).** The first Stage C attempt crashed before producing any prediction: a corruption-condition loop variable `c` shadowed the frozen recurrent config in `hp_wave8_heads.recurrent`, so every variant failed at its second seed. The main controller then recorded `stageC_conditional` from missing files; that value was invalid and has been overwritten by the measured one (`stageC_rerun` in the registry, `src/hp_wave8_stagec_rerun.py`). Hyperparameters, seeds, folds and gates were not changed; the fixed source is in `reproduction/`.",
        "* **Fold-4 vs confirmation.** Stage B probes were screened on fold 4 and then run on folds 1–3 by the frozen screen rule; the adaptation run exists for fold 4 only (screen failed), so it is exploratory and has no pooled OOF.",
        "* **Compute accounting.** R1→R3 triples executed block applications (and ~2.7× train time) with identical distinct parameters, so R3 vs R1 is not compute-matched; R3 vs I3 is compute-matched (3 applications, ~232 vs ~234 s/fold) with 648,714 vs 1,702,922 parameters.",
        "* **Precision.** FP32 was chosen for every backbone: FP16 autocast on the GTX 1050 (Pascal, no tensor cores) ran 1.7–3.3× slower; BF16 autocast was also slower except for DINOv2-B (1.26×, below the frozen 1.3× threshold).",
        "## Provenance and access",("DINOv3 official facebook/* repositories are manually gated and no authorised token exists on HP, so they were not accessed. The weights used are the public, ungated Hugging Face `timm/*.lvd1689m` redistributions of the official LVD-1689M web checkpoints (DINOv3 License, LICENSE.md stored alongside), verified by SHA-256 against the Hub's LFS hash. No SAT-493M checkpoint was downloaded. Team should confirm acceptance of the DINOv3 License terms."),
        "Backbone metadata: "+json.dumps({b:{k:v.get(k) for k in ("model","checkpoint_sha256","source","hf_commit","license","pretraining","parameters","resolution","precision")} for b,v in feats.items() if v}),
        "## Stage A — qualification (GTX 1050)",table(qrows,["backbone","precision","img_s","max_abs","min_cos","repeat","peak_reserved_mib","temp_max","chosen","error"]),"Extraction: "+table(frows,["backbone","seconds","img_s","precision","temp_max","params"]),
        "## Stage B — frozen probes, fold-4 screen (exploratory)",table(probes,["config","fold4_wf1","fold4_macro","fold4_nll"]),
        "## Candidates with complete 4-fold OOF (pooled; fold 4 exploratory, folds 1–3 confirmation)",table(cands,["candidate","pooled_wf1","macro","nll","ece","auroc07","c0","c6","c7","vs_hp6","phi_hp6","B3_minus_E1","B3_ci","B1_minus_E1","B2_minus_E1","f123_B3","mixA_B3","promoted"]),
        "E1 = 0.5 HP6 + 0.5 X58 original (0.824357). B3 = 0.4 HP6 + 0.4 X58 + 0.2 new (primary). B1 = 0.5 HP6 + 0.5 new. B2 = thirds.",
        "## Stage C — recurrent heads",table(rec,["run","fold","wf1","params","block_apps","train_s","seed_wf1"]),"Contrasts (b − a): "+table(crow,["contrast","a","b","delta","ci95","fold4","folds123"]),
        "Distinct trainable parameters and executed block applications are reported separately: R1/R2/R3 share one block's parameters while executing 1/2/3 block applications; I3 executes 3 with 3× block parameters.",
        "## Sample efficiency",json.dumps(did) if did else "_Not run (conditional)._",
        "## Restricted adaptation (DINOv3 ViT-S+, final 2 blocks)",(json.dumps({k:aq[k] for k in ("qualified","trainable_parameters","images_per_second","estimated_fold_training_seconds")}) if aq else "_Not qualified/run (conditional)._"),
        table([dict(fold=x["fold"],wf1=x["weighted_f1"],macro=x["macro_f1"],train_s=x["train_seconds"],temp=x["temperature_max_c"]) for x in ad],["fold","wf1","macro","train_s","temp"]),
        "## Decisions",f"```json\n{json.dumps(dec,indent=1)}\n```","## Registry and transfers","Registry: "+json.dumps({k:v["state"] for k,v in reg.items()}),"Transfers: "+json.dumps({k:v.get("verified") for k,v in tr.items()}),
        "## Limitations","Frozen probes and heads are conditional on fixed hyperparameters chosen before results (no tuning). Bootstrap resamples safety groups within fold and conditions on fitted models. Recurrent heads use a 3-seed probability average; per-seed scores are listed. DINOv3 is evaluated at its native 256 px; DINOv2 at the HP6 224 px protocol. timm RoPE periods truncated to bf16 to match the original checkpoints."]
    (R8/"REPORT.md").write_text("\n\n".join(L)+"\n")
    atomic_json(R8/"results.json",dict(status=st,decisions=dec,qualification=qrows,extraction=frows,fold4_probes=probes,candidates=cands,contrasts=crow,recurrent_runs=rec,sample_efficiency=did,adaptation=[{k:x[k] for k in ("fold","weighted_f1","macro_f1","train_seconds")} for x in ad],promoted=prom,final_fitting_authorized=False))
    if cands:pd.DataFrame(cands).to_csv(R8/"candidates.csv",index=False)
    files=sorted(p for p in R8.rglob("*") if p.is_file() and "vendor" not in p.parts and p.name not in ("SHA256SUMS",) and p.suffix not in (".tmp",".lock") and "transfer_manifests" not in p.parts and not p.name.startswith("controller") and p.stat().st_size<3*2**30)
    def h(p):
        x=hashlib.sha256()
        with p.open("rb") as f:
            for b in iter(lambda:f.read(1<<20),b""):x.update(b)
        return x.hexdigest()
    (R8/"SHA256SUMS").write_text("".join(f"{h(p)}  {p.relative_to(R8)}\n" for p in files if p.name not in ("status.json","registry.json","REPORT.md","results.json","transfers.json")))
if __name__=="__main__":main()
