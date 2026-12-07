"""Regenerate Wave7 REPORT.md, dashboard.json and summary CSVs from whatever has completed.
Only measured artifacts are reported; missing stages are stated as missing."""
import json
from pathlib import Path
import pandas as pd
from hp_wave7 import R,ARMS,EVAL_EPOCHS,read
from hp_wave2 import atomic_json
A=R/"analysis"
def j(p):
    p=Path(p);return read(p) if p.exists() else None
def f(x,n=4):return "—" if x is None else (f"{x:+.{n}f}" if isinstance(x,float) and abs(x)<.2 and n==4 and False else (f"{x:.{n}f}" if isinstance(x,float) else str(x)))
def d(x):return "—" if x is None else f"{x:+.4f}"
def cis(c):return "—" if not c else f"[{c[0]:+.4f}, {c[1]:+.4f}]"
def fits():
    rows=[]
    for arm in ARMS:
        for fold in (1,2,3,4):
            o=R/"train"/arm/f"fold{fold}"
            for e in EVAL_EPOCHS:
                m=j(o/f"metrics_epoch{e}.json")
                if m:rows.append(dict(arm=arm,fold=fold,epoch=e,weighted_f1=m["weighted_f1"],macro_f1=m["macro_f1"],nll=m["nll"],brier=m["brier"],ece15=m["ece15"],class0_f1=m["per_class"]["0"]["f1-score"],class6_f1=m["per_class"]["6"]["f1-score"],class7_f1=m["per_class"]["7"]["f1-score"],errors=m.get("errors"),errors_conf_gt_0_9=m.get("errors_conf_gt_0_9"),mean_conf_correct=m.get("mean_confidence_correct"),mean_conf_incorrect=m.get("mean_confidence_incorrect"),inference_seconds=m.get("inference_seconds")))
            m=j(o/"metrics.json")
            if m:
                for r in rows:
                    if r["arm"]==arm and r["fold"]==fold and r["epoch"]==20:r.update(train_seconds=m["seconds"],temperature_max_c=m["temperature_max_c"],peak_reserved_mib=m["peak_reserved_mib"],optimizer_updates=m["optimizer_updates"],training_exposures=m["training_exposures"])
    return pd.DataFrame(rows)
def table(df,cols):
    if df is None or len(df)==0:return "_Not yet available._"
    out=["| "+" | ".join(cols)+" |","|"+"---|"*len(cols)]
    for _,r in df.iterrows():out.append("| "+" | ".join(f"{r[c]:.4f}" if isinstance(r[c],float) else str(r[c]) for c in cols)+" |")
    return "\n".join(out)
def main():
    st=j(R/"status.json") or {};dec=j(R/"decisions.json") or {};reg=j(R/"registry.json") or {};tr=j(R/"transfers.json") or {}
    F=fits()
    if len(F):F.to_csv(R/"fit_summary.csv",index=False)
    S=j(A/"seed_diversity.json");E=j(A/"epoch_budget_hp6_s43.json");C=j(A/"curriculum_hp6_ls4_s42_screen.json");CF=j(A/"curriculum_hp6_ls4_s42_confirmation.json");CA=j(A/"curriculum_hp6_ls4_s42_aggregate.json")
    DE=j(A/"curriculum_hp6_lsdecay_s42_screen.json");DV=j(A/"curriculum_hp6_lsdecay_s42_screen_vs_switch4.json");CS=j(A/"curriculum_hp6_ls4_s43_seed43_screen.json")
    L=["# HP Wave 7 — seed diversity, label-smoothing curriculum and training budget",f"Status: **{st.get('stage','not started')}** (updated {st.get('at','—')}). Development-only, strict folds 1–4 (2,104 images, 2,097 safety groups); fold 0 locked. S3 public 0.8371 is team-reported context, never used for selection.",
       "## Dashboard"]
    q=[]
    if S:
        m=S["models"];p=S["paired"]
        q.append(f"- **How strong is HP6 seed 43?** pooled strict wF1 {m['B_hp6_s43']['weighted_f1']:.4f} (seed 42: {m['A_hp6_s42']['weighted_f1']:.4f}; B−A {d(p['B_minus_A']['weighted_delta'])}, 95% CI {cis(p['B_minus_A']['weighted_ci95'])}).")
        q.append(f"- **Does averaging seeds 42+43 help?** C = {m['C_seed_mean']['weighted_f1']:.4f}; C−A {d(p['C_minus_A']['weighted_delta'])} CI {cis(p['C_minus_A']['weighted_ci95'])}; macro {d(p['C_minus_A']['macro_delta'])}. Frozen seed gate: **{'PASS' if S['gate']['passed'] else 'FAIL'}** {S['gate']['criteria']}.")
        h=S["heterogeneous"];hp=S["heterogeneous_paired"]
        q.append(f"- **Does seed diversity improve HP6/X58?** cand1 (s42/X58 50/50) {h['cand1_s42_50_x58o_50']['weighted_f1']:.4f} → cand3 (25/25/50) {h['cand3_s42_25_s43_25_x58o_50']['weighted_f1']:.4f} ({d(hp['cand3_minus_cand1']['weighted_delta'])}, CI {cis(hp['cand3_minus_cand1']['weighted_ci95'])}); cand4 {h['cand4_s42_30_s43_30_x58o_20_x58m_20']['weighted_f1']:.4f} vs 60/20/20 {h['ref_s42_60_x58o20_x58m20']['weighted_f1']:.4f}; cand5 {h['cand5_s42_30_s43_30_x58o_20_dellperm_20']['weighted_f1']:.4f}.")
    else:q.append("- Seed-diversity analysis not yet available (needs all four seed-43 folds).")
    if C:q.append(f"- **Early smoothing → hard targets?** fold-4 screen Δ wF1 {d(C['paired']['weighted_delta'])} CI {cis(C['paired']['weighted_ci95'])}, Δ macro {d(C['paired']['macro_delta'])}: **{'PASS' if C['gate']['passed'] else 'FAIL'}** {C['gate']['criteria']}." + (f" Confirmation folds 1–3: Δ {d(CF['paired']['weighted_delta'])} **{'PASS' if CF['gate']['passed'] else 'FAIL'}**." if CF else ""))
    else:q.append("- Curriculum screen not yet available.")
    if E:
        pe=E["pooled"];q.append(f"- **Is epoch 16 competitive?** seed 43 pooled epoch16 {pe['epoch16']['weighted_f1']:.4f} vs epoch20 {pe['epoch20']['weighted_f1']:.4f} (e20−e16 {d(pe['e20_minus_e16']['weighted_delta'])}, CI {cis(pe['e20_minus_e16']['weighted_ci95'])}); corrected {pe['transition_16_to_20']['corrected']} / lost {pe['transition_16_to_20']['lost']}; frozen criterion competitive={E['gate'].get('competitive')}.")
    q.append(f"- **Decisions so far:** {json.dumps(dec)}")
    q.append("- **Competition readiness:** any new final fitting/competition inference needs separate authorization; nothing was submitted.")
    L+=q
    L+=["## Per-fold, per-checkpoint results (measured)",table(F,["arm","fold","epoch","weighted_f1","macro_f1","nll","brier","ece15","class0_f1","class6_f1","class7_f1","errors","errors_conf_gt_0_9"]) if len(F) else "_No completed fits yet._"]
    if S:
        rows=[dict(model=k,**{x:v[x] for x in ("weighted_f1","macro_f1","nll","brier","ece15","errors","errors_conf_gt_0_9","mean_confidence_correct","mean_confidence_incorrect")},class0=v["per_class"]["0"]["f1-score"],class6=v["per_class"]["6"]["f1-score"],class7=v["per_class"]["7"]["f1-score"]) for k,v in S["models"].items()]
        L+=["## Stage C — seed diversity (complete strict OOF)",table(pd.DataFrame(rows),list(rows[0])),"Per-fold weighted F1: "+json.dumps({k:{a:round(b,4) for a,b in v.items()} for k,v in S["per_fold"].items()}),
            "Seed relation: "+json.dumps({k:v for k,v in S["relation_A_B"].items() if k!="per_class"}),
            "### Heterogeneous candidates (frozen weights)",table(pd.DataFrame([dict(candidate=k,**{x:v[x] for x in ("weighted_f1","macro_f1","nll","ece15","class0_f1","class6_f1","class7_f1")}) for k,v in S["heterogeneous"].items()]),["candidate","weighted_f1","macro_f1","nll","ece15","class0_f1","class6_f1","class7_f1"]),
            "Paired: "+"; ".join(f"{k}: {d(v['weighted_delta'])} CI {cis(v['weighted_ci95'])}" for k,v in S["heterogeneous_paired"].items())]
        if S.get("robustness"):L+=["### Robustness (Wave6 native corruption conditions, all folds)",table(pd.DataFrame([dict(condition=k,**v) for k,v in S["robustness"].items()]),["condition","A","B","C","C_minus_A"])]
    if E:L+=["## Stage B/G — training trajectory and epoch-16 budget (seed 43)","Pooled: "+json.dumps({k:E["pooled"][k] for k in ("epoch16","epoch20","per_fold16","per_fold20","hetero_x58_50_50")}),"Fold-4 matched seed ensemble: "+json.dumps(E.get("fold4_matched_seed_ensemble",{})),E["missing"]]
    for lab,X in (("Stage D — switch4 screen (fold 4, exploratory)",C),("Stage F — confirmation folds 1–3",CF),("Four-fold aggregate (fold 4 exploratory included)",CA),("Stage E — decay5_8 screen",DE),("Stage E — decay vs switch4",DV),("Curriculum with seed 43 (fold 4)",CS)):
        if X:L+=[f"## {lab}",f"Control {X['control']} vs {X['arm']} folds {X['folds']}: control {json.dumps(X['control_metrics'])}; candidate {json.dumps(X['candidate_metrics'])}; paired Δ wF1 {d(X['paired']['weighted_delta'])} CI {cis(X['paired']['weighted_ci95'])}, Δ macro {d(X['paired']['macro_delta'])} CI {cis(X['paired']['macro_ci95'])}; X58 50/50 {json.dumps(X['heterogeneous'])}; gate {X['gate']}."]+([ "Fold-4 trajectory vs Astra hard / constant-ε: "+json.dumps(X["trajectory_fold4"])] if X.get("trajectory_fold4") else [])
    rep=j(R/"train/hp6_ls4_s42/fold4/metrics.json")
    if rep and rep.get("astra_smooth_epoch4_replication"):L.append(f"Replication: curriculum epoch-4 predictions vs Astra's constant-ε epoch-4 run: {rep['astra_smooth_epoch4_replication']}.")
    L+=["## Registry, transfers and integrity","Registry: "+json.dumps({k:v["state"] for k,v in reg.items()}),"Transfers to Dell: "+json.dumps({k:v.get("verified") for k,v in tr.items()}),
        "Gates and comparisons were frozen in protocol.json before any Wave7 training outcome. Bootstrap = safety groups resampled within fold (2,000 reps); intervals are conditional on fitted models and do not include seed/selection uncertainty beyond the explicit seed comparison.",
        "Reproduce: see reproduce.md."]
    (R/"REPORT.md").write_text("\n\n".join(L)+"\n")
    atomic_json(R/"dashboard.json",dict(status=st,decisions=dec,seed=dict(A=S["models"]["A_hp6_s42"]["weighted_f1"],B=S["models"]["B_hp6_s43"]["weighted_f1"],C=S["models"]["C_seed_mean"]["weighted_f1"],gate=S["gate"],heterogeneous={k:v["weighted_f1"] for k,v in S["heterogeneous"].items()}) if S else None,
        epoch16=E["gate"] if E else None,curriculum_screen=C["gate"] if C else None,curriculum_confirmation=CF["gate"] if CF else None,final_fitting_authorized=False))
if __name__=="__main__":main()
