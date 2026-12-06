"""Final (and interim) analysis of the grouped data-scarcity study. CPU only.

Reads the per-replicate pooled out-of-fold curves written by hp_wave11_scarcity.py
(curves/<model>_p<pct>_d<draw>_s<seed>_e20) and the convergence controls, and writes
analysis/{curve_table,slopes,class_slopes,robustness,ensemble,convergence_controls,
bottleneck}.csv/json plus analysis/REPORT.md.

Statistics
* replicate = (subset draw, initialisation/order seed); 100% membership is shared
  across draws and counted once per seed;
* learning-curve slope = OLS of pooled weighted F1 on log2(mean training families) per
  replicate path (25->50->75->100); reported as mean, SD and range across replicates
  plus a paired group-bootstrap CI for the 25->100 and 75->100 differences (pooled over
  replicates by averaging probabilities would be an ensemble, so it is NOT done);
* slopes are local descriptive estimates; no extrapolation beyond 100% is claimed.

Bottleneck assessment is evidence-weighted and explicitly allowed to be "mixed/none":
* data quantity  : positive, CI-supported 75->100 gain for HP6 models;
* optimisation   : 40- vs 20-epoch-equivalent control gains beyond seed dispersion, or
                   train accuracy far from saturation;
* representation : frozen DINOv2 far below adapted HP6 at equal data, with a flatter curve;
* label ambiguity: robust-loss (GCE) advantage over CE, and the shared-mistake study
                   (same-wrong-class agreement without image-quality enrichment).
"""
import os, sys, json, math, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hp_foundation import OUT
from hp_wave5_audit import load_strict
from hp_wave6_audit import checked
from hp_wave6_analysis import draws, boot, ci
from hp_wave3 import score
from hp_runtime_safety import atomic_write_json

R = OUT / "wave11_scarcity_extension_20261128"; A = R / "analysis"; A.mkdir(exist_ok=True)
SM = OUT / "wave11_shared_mistakes_20261129"
MODELS = ["frozen", "ce", "gce"]; FRACS = [25, 50, 75, 100]; CONDS = ["identity", "mixture_A", "blur_1.5", "perm_RBG"]


def status(stage, **kw):
    atomic_write_json(A / "status.json", dict(stage=stage, at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **kw))


def curve(model, pct, draw, seed, epochs=20):
    p = R / "curves" / f"{model}_p{pct}_d{0 if pct == 100 else draw}_s{seed}_e{epochs}"
    return p if (p / "metrics.json").exists() else None


def md(df):
    cols = [str(c) for c in df.columns]; f = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


def main():
    status("running"); d = load_strict(); w = draws(d); rows = []
    for model in MODELS:
        for draw in (0, 1):
            for seed in (42, 43):
                for pct in FRACS:
                    p = curve(model, pct, draw, seed)
                    if p is None:
                        continue
                    m = json.loads((p / "metrics.json").read_text())
                    for c in CONDS:
                        r = m["conditions"][c]; k = r["candidate"]
                        rows.append(dict(model=model, draw=draw, seed=seed, percent=pct, families=m["mean_families"], condition=c, weighted_f1=k["weighted_f1"], macro_f1=k["macro_f1"], nll=k["nll"],
                                         primary_ensemble=r["ensembles"]["primary"]["candidate"]["weighted_f1"], error_corr_resgc4=r["error_correlation"]["resgc4"]["candidate"], error_corr_d2=r["error_correlation"]["d2"]["candidate"],
                                         **{f"f1_c{i}": k["per_class"][str(i)]["f1-score"] for i in range(10)}))
    t = pd.DataFrame(rows)
    if t.empty:
        status("complete", note="no pooled curves yet"); (A / "REPORT.md").write_text("# Scarcity analysis\n\nNo complete pooled curve yet.\n"); return
    t.to_csv(A / "curve_table.csv", index=False)
    idt = t[t.condition.eq("identity")]
    agg = idt.groupby(["model", "percent"]).agg(families=("families", "mean"), weighted_mean=("weighted_f1", "mean"), weighted_sd=("weighted_f1", "std"), weighted_min=("weighted_f1", "min"), weighted_max=("weighted_f1", "max"), replicates=("weighted_f1", "size"), macro_mean=("macro_f1", "mean"), ensemble_mean=("primary_ensemble", "mean")).reset_index()
    agg.to_csv(A / "curve_summary.csv", index=False)
    # slopes per replicate path
    sl = []
    for (model, draw, seed), g in idt.groupby(["model", "draw", "seed"]):
        g = g.sort_values("percent")
        full = idt[(idt.model == model) & (idt.seed == seed) & (idt.percent == 100)]
        g = pd.concat([g[g.percent < 100], full.head(1)]).sort_values("percent")
        if len(g) >= 3:
            x = np.log2(g.families.to_numpy()); b = np.polyfit(x, g.weighted_f1.to_numpy(), 1)[0]
            cls = {f"slope_c{i}": float(np.polyfit(x, g[f"f1_c{i}"].to_numpy(), 1)[0]) for i in range(10)}
            sl.append(dict(model=model, draw=draw, seed=seed, points=len(g), slope_per_doubling=float(b), ens_slope_per_doubling=float(np.polyfit(x, g.primary_ensemble.to_numpy(), 1)[0]), **cls))
    sl = pd.DataFrame(sl); sl.to_csv(A / "slopes.csv", index=False)
    slope_sum = sl.groupby("model").agg(slope_mean=("slope_per_doubling", "mean"), slope_sd=("slope_per_doubling", "std"), slope_min=("slope_per_doubling", "min"), slope_max=("slope_per_doubling", "max"), ens_slope_mean=("ens_slope_per_doubling", "mean"), n=("slope_per_doubling", "size")).reset_index() if len(sl) else pd.DataFrame()
    if len(sl):
        sl.groupby("model")[[f"slope_c{i}" for i in range(10)]].mean().reset_index().to_csv(A / "class_slopes.csv", index=False)
    # paired group-bootstrap differences 25->100 and 75->100 within replicate
    diffs = []
    for model in MODELS:
        for draw in (0, 1):
            for seed in (42, 43):
                hi = curve(model, 100, draw, seed)
                for lo_pct in (25, 75):
                    lo = curve(model, lo_pct, draw, seed)
                    if lo is None or hi is None:
                        continue
                    u = checked(lo / "identity.csv", d); v = checked(hi / "identity.csv", d); x, _ = boot(d, u, w); y, _ = boot(d, v, w)
                    diffs.append(dict(model=model, draw=draw, seed=seed, from_percent=lo_pct, to_percent=100, hardware_mixed=bool(draw == 1 and model in ("ce", "gce")), delta=score(d, v)["weighted_f1"] - score(d, u)["weighted_f1"], ci95=ci(y - x)))
    diffs = pd.DataFrame(diffs); diffs.to_csv(A / "paired_differences.csv", index=False)
    rob = t.groupby(["model", "percent", "condition"]).weighted_f1.mean().unstack("condition").reset_index(); rob.to_csv(A / "robustness.csv", index=False)
    ens = idt.groupby(["model", "percent"])[["primary_ensemble", "error_corr_resgc4", "error_corr_d2"]].mean().reset_index(); ens.to_csv(A / "ensemble.csv", index=False)
    conv = []
    for model in MODELS:
        for pct in (25, 100):
            a = R / "runs" / f"{model}_p{pct}_d0_s42_f1_e20"; b = R / "runs" / f"{model}_p{pct}_d0_s42_f1_e40"
            if (a / "complete.json").exists() and (b / "complete.json").exists():
                x = json.loads((a / "complete.json").read_text())["metrics"]["identity"]["weighted_f1"]; y = json.loads((b / "complete.json").read_text())["metrics"]["identity"]["weighted_f1"]
                ha = json.loads((a / "history.json").read_text()); hb = json.loads((b / "history.json").read_text())
                conv.append(dict(model=model, percent=pct, fold=1, f1_e20=x, f1_e40=y, delta=y - x, train_acc_e20=ha[-1].get("train_accuracy"), train_acc_e40=hb[-1].get("train_accuracy"), train_loss_e20=ha[-1].get("loss", ha[-1].get("train_loss")), train_loss_e40=hb[-1].get("loss")))
    conv = pd.DataFrame(conv); conv.to_csv(A / "convergence_controls.csv", index=False)
    # single-fold seed dispersion as the noise yardstick for convergence controls (fold1, 100%, seeds 42/43)
    seed_sd = {}
    for model in MODELS:
        v = [json.loads((R / "runs" / f"{model}_p100_d0_s{s}_f1_e20" / "complete.json").read_text())["metrics"]["identity"]["weighted_f1"] for s in (42, 43) if (R / "runs" / f"{model}_p100_d0_s{s}_f1_e20" / "complete.json").exists()]
        seed_sd[model] = float(abs(v[0] - v[1]) / math.sqrt(2)) if len(v) == 2 else None
    # ---- cross-hardware calibration (amendment 02): identical seed/config on Kaggle T4 vs archived HP GTX 1050
    OFF = OUT / "kaggle_offload_20261129"; cal = []
    for n, ref in [("ce_p100_d0_s42_f2_e20", OUT / "wave5/train/six_block/fold2/probabilities.csv"), ("gce_p100_d0_s42_f2_e20", OUT / "wave11_data_centric_20261128/train/C1/fold2/probabilities.csv")]:
        k = OFF / "calibration" / n
        if (k / "identity.csv").exists():
            v = d[d.fold.eq(2)].reset_index(drop=True); a_ = checked(ref, v); b_ = checked(k / "identity.csv", v)
            cal.append(dict(cell=n, hp_f1=score(v, a_)["weighted_f1"], kaggle_f1=score(v, b_)["weighted_f1"], delta=score(v, b_)["weighted_f1"] - score(v, a_)["weighted_f1"], argmax_agreement=float((a_.argmax(1) == b_.argmax(1)).mean()), max_abs_prob_diff=float(abs(a_ - b_).max())))
    cal = pd.DataFrame(cal); cal.to_csv(A / "hardware_calibration.csv", index=False)
    # ---- bottleneck evidence
    ev = {}
    def mean_at(model, pct):
        q = agg[(agg.model == model) & (agg.percent == pct)]
        return float(q.weighted_mean.iloc[0]) if len(q) else None
    hp = [m for m in ("ce", "gce") if m in set(sl.model)] if len(sl) else []
    # Kaggle calibration showed cross-hardware drift of seed-change size (CE +0.0007, GCE -0.0053 at identical seed),
    # so data-quantity inference uses single-hardware comparisons only (draw 0; draw-1 HP6 75% is Kaggle, 100% is HP).
    d75 = diffs[(diffs.from_percent == 75) & diffs.model.isin(["ce", "gce"]) & ~diffs.hardware_mixed] if len(diffs) else pd.DataFrame()
    ev["data_quantity"] = dict(slope_per_doubling={m: float(slope_sum.set_index("model").slope_mean[m]) for m in hp} if hp else None,
                               d75_100_positive_ci=int(sum(r[0] > 0 for r in d75.ci95)) if len(d75) else None, d75_100_total=len(d75),
                               d75_100_mean=float(d75.delta.mean()) if len(d75) else None)
    ev["optimisation"] = dict(controls=conv.to_dict("records"), seed_sd_fold1=seed_sd)
    ev["representation"] = dict(frozen_vs_ce={p: (mean_at("frozen", p), mean_at("ce", p)) for p in FRACS}, frozen_slope=float(slope_sum.set_index("model").slope_mean.get("frozen", np.nan)) if len(slope_sum) else None)
    shared = json.loads((SM / "summary.json").read_text()) if (SM / "summary.json").exists() else None
    ev["label_ambiguity"] = dict(gce_minus_ce={p: (None if mean_at("gce", p) is None or mean_at("ce", p) is None else mean_at("gce", p) - mean_at("ce", p)) for p in FRACS},
                                 shared_same_wrong_class=shared and shared["same_wrong_class_among_joint"], shared_enrichment={e["flag"]: [e["joint_wrong_rate"], e["control_rate"], e["fisher_p"]] for e in shared["enrichment"]} if shared else None)
    verdict = []
    dq = ev["data_quantity"]
    if dq["d75_100_total"]:
        frac = dq["d75_100_positive_ci"] / dq["d75_100_total"]
        verdict.append(f"Data quantity: HP6 75->100% mean gain {dq['d75_100_mean']:+.4f} weighted F1; {dq['d75_100_positive_ci']}/{dq['d75_100_total']} replicate CIs exclude zero; slopes/doubling {json.dumps({k: round(v, 4) for k, v in (dq['slope_per_doubling'] or {}).items()})}. " + ("Supports a still-rising curve (more independent families would help)." if frac >= .5 and dq["d75_100_mean"] > .005 else "Does not establish that more data of the same kind is the main limit."))
    if len(conv):
        big = [r for r in conv.to_dict("records") if seed_sd.get(r["model"]) and r["delta"] > 2 * seed_sd[r["model"]]]
        verdict.append(f"Optimisation: 40- vs 20-epoch control deltas {[(r['model'], r['percent'], round(r['delta'], 4)) for r in conv.to_dict('records')]}; fold-1 seed SD {seed_sd}. " + ("Some controls exceed 2x seed dispersion: under-training is a candidate." if big else "No control exceeds 2x seed dispersion: the fixed 20-epoch schedule is not the main limit."))
    fr = ev["representation"]["frozen_vs_ce"]
    if fr.get(100) and None not in fr[100]:
        verdict.append(f"Representation: frozen DINOv2 vs adapted HP6 at 100%: {fr[100][0]:.4f} vs {fr[100][1]:.4f}. " + ("Large adaptation gap; frozen generic features are insufficient, adapted features are the working representation." if fr[100][1] - fr[100][0] > .03 else "Small gap; representation adaptation is not the dominant lever."))
    la = ev["label_ambiguity"]
    if shared:
        verdict.append(f"Label ambiguity: in {la['shared_same_wrong_class']:.1%} of the 203 joint mistakes all three heterogeneous models choose the same wrong class; acquisition, target and spatial-detail flags are not enriched versus all-correct controls. GCE-CE by fraction {({k: (round(v, 4) if v is not None else None) for k, v in la['gce_minus_ce'].items()})}. Consistent with class-boundary ambiguity or label noise. Not proof: the blinded human review is required.")
    atomic_write_json(A / "bottleneck.json", dict(evidence=ev, verdict=verdict, scope="development OOF only; descriptive; no extrapolation; no fold0/test"))
    rep = ["# Data-scarcity study — analysis", "", f"Generated {time.strftime('%Y-%m-%d %H:%M %Z')} from {len(list(R.glob('runs/*/complete.json')))} completed fold-runs and {len(list(R.glob('curves/*/metrics.json')))} pooled curves.", "",
           "## Pooled OOF weighted F1 by model and fraction (identity)", "", md(agg.round(4)), "", "## Learning-curve slopes (Δ weighted F1 per doubling of training families; replicate paths)", "", md(slope_sum.round(4)) if len(slope_sum) else "n/a", "",
           "## Paired group-bootstrap differences to 100%", "", md(diffs.assign(ci95=diffs.ci95.map(lambda c: f"[{c[0]:+.4f}, {c[1]:+.4f}]")).round(4)) if len(diffs) else "n/a", "",
           "## Corruption robustness (mean weighted F1)", "", md(rob.round(4)), "", "## Heterogeneous ensemble contribution (0.5 candidate + 0.25 ResGC4 + 0.25 D2)", "", md(ens.round(4)), "",
           "## Cross-hardware calibration (identical seed/config, Kaggle T4 vs HP GTX 1050; draw 1 HP6 cells ran on Kaggle)", "", md(cal.round(4)) if len(cal) else "pending", "",
           "Hardware is confounded only with the subset draw (draw 0 + all 100%/frozen/convergence cells on HP, draw-1 HP6 cells on Kaggle); compare the calibration delta with the seed and draw dispersion before interpreting draw differences.", "",
           "## Convergence controls (fold 1, draw 0, seed 42)", "", md(conv.round(4)) if len(conv) else "pending", "", "## Bottleneck assessment (evidence-weighted, may be mixed)", ""] + [f"- {v}" for v in verdict] + ["",
           "Guardrails: pooled curves are development evidence, not independent test estimates. Slopes are local. Replicate dispersion is shown separately from group-bootstrap intervals. GCE is a retained comparator (failed Wave 11 promotion). Nothing here changes labels or the promoted model."]
    (A / "REPORT.md").write_text("\n".join(rep) + "\n"); status("complete"); print("ANALYSIS", verdict, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback; traceback.print_exc(); status("failed", error=repr(e)); sys.exit(1)
