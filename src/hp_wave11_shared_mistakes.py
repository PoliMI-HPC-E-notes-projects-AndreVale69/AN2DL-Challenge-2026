"""Shared-mistake investigation (CPU only; never blocks the GPU queue; never relabels).

Population: strict development folds 1-4 (fold 0 sealed). Focus: the 203 validation
images that HP6, ResGC4 and Dell D2 all misclassify out-of-fold (Wave11 scarcity
review key), compared with images all three classify correctly.

Logbook 28/11 ("Confident Mistakes"): line up the loudest mistakes and look at the
pictures before the names. Logbook 29/11 ("Image Size", riddle only, no text yet) is
recorded as a *hypothesis* about spatial detail / resampling, not an instruction.

For every image we compute label-free descriptors from the native 256x256 pixels:
* acquisition: border sky noise (MAD), horizontal lag-1 sky-noise autocorrelation and
  its mode (A/B/C, thresholds at the antimodes of the trimodal X58 distribution),
  normalised Laplacian sharpness, saturation, manifest grey/blank/overlay flags;
* target identification: significant sources (> sky + 3 sigma, >= 12 px), whether the
  component under the image centre is the brightest, flux ratio of the 2nd source,
  offset of the brightest source from centre;
* spatial detail: area and second-moment radius of the central source, and its size at
  the HP6 input scale (224 px, 14 px patches).
and model-side descriptors (three-model agreement on the same wrong class, entropy).

Triage flags are *screening hypotheses* for a human reviewer, thresholded on the
all-correct control distribution (5th/95th percentiles), never verdicts. Enrichment
of each flag among joint mistakes vs controls is reported with exact Fisher tests and
group bootstrap CIs. Blinded review packets (codes only) are prepared with a
structured response form; the private key stays separate.
"""
import os, sys, json, math, time
from pathlib import Path
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "4"
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage, stats
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hp_foundation import ROOT, OUT, sha
from hp_wave5_audit import STRICT, load_strict
from hp_wave11_data import model_oof
from hp_runtime_safety import atomic_write_json

R = OUT / "wave11_shared_mistakes_20261129"; R.mkdir(exist_ok=True)
SC = OUT / "wave11_scarcity_extension_20261128"
MANIFEST = ROOT / "outputs/manifests/data_manifest_v1.csv"
NAMES = ["hp6", "resgc4", "d2"]


def status(stage, **kw):
    atomic_write_json(R / "status.json", dict(stage=stage, at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **kw))


def lum(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.float64)
    return a.mean(2), a


def descriptors(i):
    g, rgb = lum(ROOT / "data/train" / f"{i}.png"); h, w = g.shape
    b = np.concatenate([g[:16].ravel(), g[-16:].ravel(), g[16:-16, :16].ravel(), g[16:-16, -16:].ravel()])
    med = np.median(b); mad = 1.4826 * np.median(np.abs(b - med)) + 1e-6
    # lag-1 horizontal autocorrelation of the sky, from top/bottom border strips
    s = np.concatenate([g[:16], g[-16:]]); s = s - s.mean(1, keepdims=True)
    acf = float((s[:, 1:] * s[:, :-1]).sum() / max((s * s).sum(), 1e-9))
    lap = ndimage.laplace(g); sharp = float(np.std(lap[h // 4:3 * h // 4, w // 4:3 * w // 4]) / mad)
    m = g > med + 3 * mad; m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m); flux = []
    for k in range(1, n + 1):
        sel = lab == k; area = int(sel.sum())
        if area >= 12:
            flux.append((float((g[sel] - med).sum()), k, area))
    flux.sort(reverse=True)
    cy, cx = h // 2, w // 2
    win = lab[cy - 6:cy + 7, cx - 6:cx + 7]; central = np.bincount(win[win > 0].ravel()).argmax() if (win > 0).any() else 0
    big = [k for _, k, _ in flux]
    out = dict(id=i, sky_mad=float(mad), sky_median=float(med), sky_acf1=acf, sharpness=sharp, saturated_frac=float((rgb >= 254).mean()),
               n_sources=len(flux), central_found=bool(central in big), central_is_brightest=bool(big and central == big[0]),
               second_flux_ratio=float(flux[1][0] / flux[0][0]) if len(flux) > 1 else 0.0)
    if big:
        yy, xx = np.nonzero(lab == big[0]); out["brightest_offset_px"] = float(math.hypot(yy.mean() - cy, xx.mean() - cx))
    else:
        out["brightest_offset_px"] = float("nan")
    if central in big:
        sel = lab == central; yy, xx = np.nonzero(sel); wgt = np.clip(g[sel] - med, 0, None) + 1e-9
        r2 = ((yy - (yy * wgt).sum() / wgt.sum()) ** 2 + (xx - (xx * wgt).sum() / wgt.sum()) ** 2) * wgt
        rad = float(math.sqrt(r2.sum() / wgt.sum()))
        out.update(central_area_px=int(sel.sum()), central_radius_px=rad, central_radius_patches224=rad * 224 / 256 / 14,
                   central_snr=float(wgt.sum() / (mad * math.sqrt(sel.sum()))))
    else:
        out.update(central_area_px=0, central_radius_px=0.0, central_radius_patches224=0.0, central_snr=0.0)
    return out


def acf_mode(a):
    # antimodes between the X58 modes A .18 / B .32 / C .49
    return np.where(a < .25, "A", np.where(a < .405, "B", "C"))


def group_boot_ci(flag, case, groups, reps=2000, seed=20261129):
    """Bootstrap CI of the rate difference (case - control) resampling safety groups."""
    rng = np.random.default_rng(seed); g = pd.Series(groups); u = g.unique(); idx = {k: np.flatnonzero(g.values == k) for k in u}; out = []
    for _ in range(reps):
        s = np.concatenate([idx[k] for k in rng.choice(u, len(u))]); f, c = flag[s], case[s]
        if c.sum() and (~c).sum():
            out.append(f[c].mean() - f[~c].mean())
    return [float(np.quantile(out, .025)), float(np.quantile(out, .975))]


def sheets(rows, tag, per=12):
    """Blinded triptychs: native, 2x centre zoom, asinh stretch. Codes only."""
    out = R / "review_packets"; out.mkdir(exist_ok=True); W, H = 3 * 160 + 16, 160 + 26
    for start in range(0, len(rows), per):
        rr = rows.iloc[start:start + per]; c = Image.new("RGB", (2 * W, 6 * H), (20, 20, 20)); dr = ImageDraw.Draw(c)
        for k, (_, r) in enumerate(rr.iterrows()):
            assert int(r.fold) in (1, 2, 3, 4)
            with Image.open(ROOT / "data/train" / f"{r.id}.png") as im:
                im = im.convert("RGB"); a = np.asarray(im, dtype=np.float64)
            z = im.crop((64, 64, 192, 192)).resize((160, 160), Image.NEAREST)
            s = np.arcsinh((a - np.median(a)) / (a.std() + 1e-6) * 3); s = (255 * (s - s.min()) / (np.ptp(s) + 1e-9)).astype(np.uint8)
            x0, y0 = (k % 2) * W, (k // 2) * H
            for j, p in enumerate([im.resize((160, 160)), z, Image.fromarray(s).resize((160, 160))]):
                c.paste(p, (x0 + 4 + j * 162, y0 + 4))
            dr.text((x0 + 6, y0 + 166), f"{r.code}   [native | centre x2 | asinh]", fill="white")
        c.save(out / f"{tag}_{start // per + 1:03d}.jpg", quality=92)


def md(df, index=True):
    """Minimal markdown table (no optional tabulate dependency)."""
    df = df.reset_index() if index else df
    cols = [str(c) for c in df.columns]; fmt = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)])


def main():
    status("running")
    d = load_strict(); assert sha(STRICT) == "2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8" and set(d.fold) == {1, 2, 3, 4}
    key = pd.read_csv(SC / "review/private_key.csv"); assert key.id.equals(d.id), "review key order"
    seal = pd.read_csv(SC / "review/sealed_mapping.csv")[["id", "code"]]
    y = d.label.to_numpy(); P = {n: model_oof(d, n) for n in NAMES}
    wrong = np.stack([P[n].argmax(1) != y for n in NAMES], 1); joint = wrong.all(1); control = ~wrong.any(1)
    assert int(joint.sum()) == 203 and np.array_equal(joint, key.joint_wrong.to_numpy()), int(joint.sum())
    feats = R / "descriptors.csv"
    if feats.exists() and pd.read_csv(feats).id.equals(d.id):
        f = pd.read_csv(feats)
    else:
        f = pd.DataFrame([descriptors(i) for i in d.id]); f.to_csv(feats, index=False)
    man = pd.read_csv(MANIFEST).set_index("id").loc[d.id].reset_index()
    z = d[["id", "label", "fold", "group"]].copy().merge(f, on="id", validate="one_to_one")
    z["acq_mode"] = acf_mode(z.sky_acf1.to_numpy()); z["manifest_flag"] = (man.grey.to_numpy() | man.blank.to_numpy() | man.overlay_decision.ne("clean").to_numpy())
    mean = np.mean([P[n] for n in NAMES], 0); z["ens_entropy"] = -(mean * np.log(np.clip(mean, 1e-12, 1))).sum(1); z["ens_true_p"] = mean[np.arange(len(y)), y]
    preds = np.stack([P[n].argmax(1) for n in NAMES], 1); z["same_wrong_class"] = joint & (preds == preds[:, :1]).all(1); z["consensus_pred"] = np.where(z.same_wrong_class, preds[:, 0], -1)
    z["hp6_conf"] = P["hp6"].max(1); z["joint_wrong"] = joint; z["all_correct"] = control
    c = z[control]
    lo = lambda col, q=.05: float(c[col].quantile(q)); hi = lambda col, q=.95: float(c[col].quantile(q))
    thr = dict(sky_mad_hi=hi("sky_mad"), sharp_lo=lo("sharpness"), sat_hi=hi("saturated_frac"), radius_lo=lo("central_radius_px"), snr_lo=lo("central_snr"), offset_hi=hi("brightest_offset_px"), second_hi=hi("second_flux_ratio"))
    z["flag_acquisition"] = z.manifest_flag | (z.sky_mad > thr["sky_mad_hi"]) | (z.sharpness < thr["sharp_lo"]) | (z.saturated_frac > thr["sat_hi"])
    z["flag_target_identification"] = (~z.central_found) | (~z.central_is_brightest) | (z.second_flux_ratio > thr["second_hi"]) | (z.brightest_offset_px > thr["offset_hi"])
    z["flag_spatial_detail"] = z.central_found & ((z.central_radius_px < thr["radius_lo"]) | (z.central_snr < thr["snr_lo"]))
    z["flag_ambiguous_morphology"] = z.same_wrong_class & ~z.flag_acquisition & ~z.flag_target_identification & ~z.flag_spatial_detail
    z["triage_primary"] = np.select([z.flag_acquisition, z.flag_target_identification, z.flag_spatial_detail, z.flag_ambiguous_morphology], ["acquisition_corruption", "target_identification", "spatial_detail", "ambiguous_morphology"], "unexplained")
    z.to_csv(R / "PRIVATE_descriptors_with_labels.csv", index=False)
    case = joint; sub = case | control; enr = []
    for fl in ["flag_acquisition", "flag_target_identification", "flag_spatial_detail", "manifest_flag", "same_wrong_class"] + [f"mode_{m}" for m in "ABC"]:
        v = (z.acq_mode == fl[-1]).to_numpy() if fl.startswith("mode_") else z[fl].to_numpy(bool)
        a, b = int(v[case].sum()), int(v[control].sum()); n1, n0 = int(case.sum()), int(control.sum())
        orr, p = stats.fisher_exact([[a, n1 - a], [b, n0 - b]])
        enr.append(dict(flag=fl, joint_wrong_rate=a / n1, control_rate=b / n0, odds_ratio=float(orr), fisher_p=float(p), diff_ci95_group_boot=group_boot_ci(v[sub], case[sub], z.group[sub].to_numpy()) if fl != "same_wrong_class" else None))
    enr = pd.DataFrame(enr); enr.to_csv(R / "enrichment.csv", index=False)
    # size-stratified error (logbook 29/11 hypothesis): native radius quintiles over all strict images with a central source
    q = z[z.central_found].copy(); q["radius_quintile"] = pd.qcut(q.central_radius_px, 5, labels=False, duplicates="drop")
    size = q.groupby("radius_quintile").agg(n=("id", "size"), radius_px_median=("central_radius_px", "median"), patches224_median=("central_radius_patches224", "median"), joint_wrong_rate=("joint_wrong", "mean"), hp6_error_rate=("hp6_conf", "size")).reset_index()
    size["hp6_error_rate"] = [float((P["hp6"].argmax(1) != y)[q.index[q.radius_quintile == k]].mean()) for k in size.radius_quintile]
    size.to_csv(R / "size_stratified_error.csv", index=False)
    conf = pd.crosstab(z.label[joint], z.consensus_pred[joint]); conf.to_csv(R / "PRIVATE_joint_consensus_confusion.csv")
    tri = pd.crosstab(z.triage_primary[joint], z.label[joint]); tri.to_csv(R / "PRIVATE_triage_by_class.csv")
    # Human review: joint mistakes ordered by HP6 confidence ("loudest first"), then 40 fixed controls; codes reuse the sealed scarcity mapping.
    jm = z[joint].merge(seal, on="id", how="left"); assert jm.code.notna().all()
    jm = jm.sort_values(["hp6_conf", "id"], ascending=[False, True])
    ctrl = z[control].merge(seal, on="id", how="inner").sort_values("code")
    order = pd.concat([jm, ctrl]).reset_index(drop=True); order["review_order"] = np.arange(1, len(order) + 1)
    rng = np.random.default_rng(20261129); order = order.iloc[np.r_[rng.permutation(len(jm)), len(jm) + np.arange(len(ctrl))]].reset_index(drop=True)  # blinded: confidence order not revealed by position
    sheets(order[["id", "fold", "code"]], "blind_triptych")
    form = order[["code"]].copy()
    for col in ["target_is_central_object(yes/no/unsure)", "acquisition_problem(none/noise/blur/overlay/colour/other)", "detail_sufficient(yes/no/unsure)", "morphology_clear(yes/borderline/no)", "suspected_category(ambiguous_morphology/target_identification/spatial_detail/acquisition_corruption/none)", "confidence(1-3)", "reviewer", "notes"]:
        form[col] = ""
    form.to_csv(R / "HUMAN_REVIEW_FORM.csv", index=False)
    order[["code", "id", "label", "fold", "review_order", "triage_primary", "hp6_conf", "consensus_pred"]].to_csv(R / "PRIVATE_unblinding_key.csv", index=False)
    (R / "REVIEW_INSTRUCTIONS.md").write_text(f"""# Shared-mistake human review (blinded)

Stage 1 — pictures before names (Logbook 28/11). Open `review_packets/blind_triptych_*.jpg` ({math.ceil(len(order)/12)} pages, 12 specimens each: native | centre x2 nearest | asinh stretch).
Fill `HUMAN_REVIEW_FORM.csv` per code without looking at labels, predictions or the PRIVATE_* files. {len(jm)} codes are joint HP6/ResGC4/D2 out-of-fold mistakes and {len(ctrl)} are all-correct controls, mixed in a shuffled order. Reviewers should not know which is which.
At least two team members review independently. Disagreements are recorded, not resolved by vote.

Stage 2 — only after stage 1 is complete: join with `PRIVATE_unblinding_key.csv` and compare with the automated triage in `PRIVATE_descriptors_with_labels.csv`.

Rules: this is diagnostic evidence. No label is changed, no image is removed, and no running or queued training uses these judgements. Any proposed relabelling or exclusion requires a separate written team decision under the challenge rules. Fold 0 stays sealed.
""")
    summ = dict(population=dict(strict=len(d), joint_wrong=int(joint.sum()), all_correct_controls=int(control.sum())), thresholds_from_controls=thr,
                triage_joint=z.triage_primary[joint].value_counts().to_dict(), triage_controls=z.triage_primary[control].value_counts().to_dict(),
                same_wrong_class_among_joint=float(z.same_wrong_class[joint].mean()), enrichment=enr.to_dict("records"), size_strata=size.to_dict("records"),
                review=dict(codes=len(order), joint=len(jm), controls=len(ctrl), pages=math.ceil(len(order) / 12)),
                logbook=dict(advice_28_11="Confident Mistakes: line up loudest mistakes, look at pictures before names (implemented as blinded stage 1).", advice_29_11="Image Size riddle, no explanatory text at retrieval 2026-11-29; recorded as a resolution/spatial-detail hypothesis only (size-stratified error table)."),
                scope="diagnostic only; heuristic flags are screening hypotheses; no relabelling, no training use, fold0 sealed")
    atomic_write_json(R / "summary.json", summ)
    e = enr.set_index("flag")
    lines = ["# Wave 11 shared-mistake investigation", "", f"Joint HP6 ∧ ResGC4 ∧ D2 out-of-fold mistakes: **{int(joint.sum())}** of {len(d)} strict development images; all-correct controls: {int(control.sum())}.", "",
             "## Automated triage (screening hypotheses, thresholds = control 5th/95th percentiles)", "", pd.Series(summ["triage_joint"]).rename("joint mistakes").to_frame().join(pd.Series(summ["triage_controls"]).rename("controls")).fillna(0).astype(int).pipe(md), "",
             f"All three models agree on the same wrong class in {summ['same_wrong_class_among_joint']:.1%} of joint mistakes.", "", "## Enrichment versus all-correct controls", "", md(enr,False), "",
             "## Size-stratified error (logbook 29/11 'Image Size' hypothesis)", "", md(size,False), "",
             "Interpretation guardrails: a flag enriched among mistakes points to a *candidate* mechanism. Heuristic segmentation can fail on faint or blended sources. The categories overlap, and the primary triage is a priority order (acquisition > target > detail > morphology), not exclusive evidence. The decisive evidence is the blinded human review (REVIEW_INSTRUCTIONS.md). No label changed.", ""]
    (R / "REPORT.md").write_text("\n".join(lines))
    status("complete"); print("SHARED MISTAKES", summ["triage_joint"], flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback; traceback.print_exc(); status("failed", error=repr(e)); sys.exit(1)
