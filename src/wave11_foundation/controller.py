"""Full Dell Wave 11 controller. Only the supervising Dell process runs XPU jobs."""
import argparse
from datetime import datetime, timezone
import sys

from core import (CONFIRM, PROTOCOL_SHA, RUN, SCREEN, accelerator, atomic, development, guard,
                  immutable, read, sha, snapshot, verify, write)
from ensemble import received, run_analysis
from final_recipe import inspect as inspect_final
from robust import BOOT, FALLBACK, evaluate_f, verify_fold
from scoring import load, metrics
from spatial import STRESS
from stage2 import PHASE2, SOURCES, STAGE, Stage, install_signals, invoke, phase2, summary, verify_ready

FULL = (*SOURCES, "controller.py", "spatial.py", "diagnostics.py", "robust.py", "ensemble.py", "final_recipe.py")
ERRORS = (OSError, ValueError, KeyError, RuntimeError, AssertionError)
LATER = RUN / "architecture_phases"


def multiscale(stages, fusion, depth):
    return dict(type="multiscale", stages=stages, fusion=fusion, depth=depth)


PHASE3 = {"MS_frozen_stage3": dict(depth=0)}
for depth, label in ((0, "frozen"), (2, "adapt")):
    for suffix, stages, fusion in (("23", [2, 3], "concat"), ("123", [1, 2, 3], "concat"),
                                    ("weighted", [1, 2, 3], "weighted"), ("pyramid", [1, 2, 3], "pyramid"),
                                    ("gated", [1, 2, 3], "gated"), ("attention", [1, 2, 3], "attention")):
        PHASE3[f"MS_{label}_{suffix}"] = multiscale(stages, fusion, depth)


def polar(log=False, encoder="shared", fusion="late", radii=(.6,), circular=True):
    return dict(type="polar", depth=2, log=log, encoder=encoder, fusion=fusion,
                radii=list(radii), circular=circular, stress=STRESS)


PHASE4 = {
    "polar_linear_shared": polar(),
    "polar_log_shared": polar(log=True),
    "polar_linear_separate": polar(encoder="separate"),
    "polar_log_separate": polar(log=True, encoder="separate"),
    "polar_log_gated": polar(log=True, fusion="gated"),
    "polar_log_multiradius": polar(log=True, radii=(.35, .6, .8)),
    "polar_log_no_wrap_control": polar(log=True, circular=False),
}
PHASE5 = {f"V2_{name}": dict(backbone="convnextv2_t", **recipe)
          for name, recipe in {"last1_control": {"depth": 1}, "last2": {"depth": 2},
                               "last3": {"depth": 3}, "progressive": {"depth": "progressive", "schedule": [1, 2, 3]},
                               "full": {"depth": 4}, "full_llrd": {"depth": 4, "rates": "llrd"}}.items()}
PHASE6 = {arm: dict(depth=0, scratch=arm) for arm in ("D4_CNN", "D4_groupnorm", "Haar_CNN", "Haar_noise")}


class Campaign:
    def __init__(self, fd, retry):
        self.fd, self.retry = fd, retry
        self.m = development()
        self.record_path = RUN / "controller_state.json"
        self.record = read(self.record_path) if self.record_path.exists() else {}
        self.record.setdefault("started", datetime.now(timezone.utc).isoformat())
        self.record["state"] = "running"
        self.source = RUN / "source"
        self.hashes = snapshot(self.source, FULL)
        immutable(RUN/"campaign_contract.json", dict(protocol_sha256=PROTOCOL_SHA, source=self.hashes,
                  phase2=PHASE2, phase3=PHASE3, phase4=PHASE4, phase5=PHASE5, phase6=PHASE6,
                  screen=list(SCREEN), confirmation=list(CONFIRM), final_recipe_separately_authorized=True))
        self.publish()

    def update(self, name, state, **data):
        self.record.setdefault("phases", {})[name] = dict(state=state, **data)
        self.publish()

    def entries(self):
        return [(directory, read(directory/"registry.json") if (directory/"registry.json").exists() else {})
                for directory in (STAGE, LATER)]

    def publish(self):
        write(self.record_path, self.record)
        registry = dict(controller=self.record, phases={}, source=self.hashes, protocol_sha256=PROTOCOL_SHA)
        for directory, data in self.entries():
            registry["phases"][directory.name] = data
        ensemble_path = RUN/"phase8_ensembles.json"
        ensemble = read(ensemble_path) if ensemble_path.exists() else None
        if ensemble:
            registry["predictions"] = ensemble["registry"]
        write(RUN/"EXPERIMENT_REGISTRY.json", registry)
        jobs = {name: row for phase in registry["phases"].values() for name, row in phase.items()}
        phases = self.record.get("phases", {})
        summary(RUN/"summary.csv", {**phases, **jobs})
        write(RUN/"status.json", dict(state=self.record["state"], active=self.record.get("active"),
                                    phases={n: v["state"] for n, v in phases.items()},
                                    candidates={n: v["state"] for n, v in jobs.items()},
                                    updated=datetime.now(timezone.utc).isoformat()))
        lines = ["# Dell Wave 11 foundation optimization", "",
                 f"Controller state **{self.record['state']}**.", "",
                 "Strict development uses 2,104 images in 2,097 safety groups. Screens use folds 1 and 4. "
                 "Candidate confirmation uses folds 2 and 3. Stage 2 and later compute use the shared Dell XPU lock.",
                 "", "## Phase status", ""]
        for name, row in phases.items():
            lines.append(f"- **{name}** {row['state']}. {row.get('reason', '')}")
        lines.extend(["", "## Candidate decisions", ""])
        for name, row in jobs.items():
            gate = ", ".join(row.get("promoted", []))
            lines.append(f"- **{name}** {row['state']}. {gate} {row.get('reason') or ''}".rstrip())
        lines.extend(["", "Final F fit and test inference require separately authorized exact recipe hashes."])
        atomic(RUN/"REPORT.md", "\n".join(lines)+"\n")
        self.architecture_report(jobs)
        self.robust_report()
        if ensemble:
            self.ensemble_report(ensemble)

    def architecture_report(self, jobs):
        lines = ["# Architectures and adaptation", "",
                 "D2 variants share the published ConvNeXt Tiny weights, 12 epochs, seed 42, "
                 "batch 32, warmup/cosine and Wave 12 random D4 augmentation. "
                 "Learned combinations require separate parent promotions.", "",
                 "| Arm | State | Screen Δ F1 | Pooled Δ F1 | Confirmation Δ F1 |",
                 "|---|---|---:|---:|---:|"]
        for name, row in jobs.items():
            effects = [row.get(scope, {}).get("effects", {}).get("standalone")
                       for scope in ("screen", "pool", "independent")]
            values = ["—" if val is None else f"{val:+.4f}" for val in effects]
            lines.append("| " + " | ".join([name, row["state"], *values]) + " |")
        path = RUN/"phase4_centering.json"
        if path.exists():
            stress = read(path)
            lines.extend(["", "## Centering stress", "",
                          "| Arm | Folds | Condition | Weighted F1 | F1 class 6 | F1 class 7 | 6/7 errors |",
                          "|---|---|---|---:|---:|---:|---:|"])
            for name, scopes in stress.items():
                for scope, data in scopes.items():
                    for c, result in data.items():
                        cm = result["confusion"]
                        lines.append(f"| {name} | {scope} | {c} | {result['weighted']:.4f} | "
                                     f"{result['per_class'][6]:.4f} | {result['per_class'][7]:.4f} | "
                                     f"{cm[6][7]+cm[7][6]} |")
        diagnostics = RUN/"phase6_diagnostics.json"
        if diagnostics.exists():
            q = read(diagnostics)
            lines.extend(["", "## Scratch model diagnosis", "",
                          f"D4 composition checks passed on {q['indexing_pairs']} pairs. "
                          f"Haar relative energy error was {q['haar_relative_energy_error']:.3g}.",
                          f"Historical fold 4 weighted F1 was {q['previous']['C']['weighted_f1']:.4f} for D4 "
                          f"and {q['previous']['B']['weighted_f1']:.4f} for Haar.",
                          "", "| Model | Seed | Tiny-set accuracy | Loss |", "|---|---:|---:|---:|"])
            for name, seeds in q["models"].items():
                for seed, value in seeds.items():
                    lines.append(f"| {name} | {seed} | {value['final_accuracy']:.3f} | {value['final_loss']:.4f} |")
        atomic(RUN/"ARCHITECTURES.md", "\n".join(lines)+"\n")

    def robust_report(self):
        path = RUN/"phase1_F_analysis.json"
        if not path.exists():
            entry = self.record.get("phases", {}).get("phase1_F", {})
            text = entry.get("reason") or "Waiting for verified fold evidence."
            atomic(RUN/"ROBUST_INFERENCE.md", f"# RGB correction and TTA\n\n{text}\n")
            return
        f = read(path)
        lines = ["# RGB correction and TTA", "",
                 "All modes share the same underlying D2 view bank per fold. "
                 "Confidence-weighted TTA uses .5 + .5 × maximum class probability per view. "
                 "The ambiguous stratum is defined by order-posterior maximum below .80.", "",
                 "| Policy | Pooled clean Δ vs original D4 | Pooled robustness Δ | Confirmation robustness Δ |",
                 "|---|---:|---:|---:|"]
        for mode, scopes in f["deltas"].items():
            pool, val = scopes["pooled"], scopes["confirmation"]
            lines.append(f"| {mode} | {pool['clean_vs_original']:+.4f} | {pool['robust_vs_original']:+.4f} | "
                         f"{val['robust_vs_original']:+.4f} |")
        noninferior = ", ".join(f["noninferior_to_hard_d4"]) or "none"
        lines.extend(["", f"Hard correction robustness replication gate **{f['hard_robustness_gate']}**.",
                      f"Policies meeting paired-population noninferiority margins against hard D4 **{noninferior}**.",
                      "", "| Condition | Ambiguous rows | Original D4 F1 | Hard D4 F1 | Soft D4 F1 | Hard F1 ambiguous | Soft F1 ambiguous |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for condition, scopes in f["panel"].items():
            pooled = scopes["pooled"]
            modes = pooled["modes"]
            cells = [condition, str(pooled["ambiguous_n"])]
            pairs = [("original_d4", "full"), ("hard_d4", "full"), ("soft_d4", "full"),
                     ("hard_d4", "ambiguous"), ("soft_d4", "ambiguous")]
            cells.extend(f"{modes[k][slot]['weighted']:.4f}" if modes[k][slot] else "—" for k, slot in pairs)
            lines.append("| " + " | ".join(cells) + " |")
        lines.extend(["", f"Latency scope is {f['latency_scope']}.",
                      "", *[f"- Fold {fold} bank runtime {r['seconds']:.1f} seconds."
                            for fold, r in f["source"].items()]])
        atomic(RUN/"ROBUST_INFERENCE.md", "\n".join(lines)+"\n")

    def ensemble_report(self, ensemble):
        lines = ["# Fixed ensembles", "",
                 "Scores below compare aligned clean IDs against the fixed historical R on the same folds. "
                 "Fold-2-only HP milestones are exploratory.", "",
                 "| Recipe | Folds | Arithmetic F1 | Geometric F1 | Arithmetic Δ vs R (paired group CI) |",
                 "|---|---|---:|---:|---|"]
        for name, panels in ensemble["results"].items():
            if "clean_d4" not in panels:
                continue
            p = panels["clean_d4"]
            a, g = p["arithmetic"], p["geometric"]
            lo, hi = a["paired_ci"]
            lines.append(f"| {name} | {p['folds']} | {a['left']['weighted']:.4f} | {g['left']['weighted']:.4f} | "
                         f"{a['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}] |")
        lines.extend(["", f"Nested adaptive weights blocked because {ensemble['adaptive']['reason']}.",
                      "", "The JSON report records calibration, pairwise error correlations, disagreements, "
                      "rescues, breaks and oracle accuracy for each matched condition."])
        atomic(RUN/"ENSEMBLE_REPORT.md", "\n".join(lines)+"\n")

    def f_evidence(self):
        for fold in (*SCREEN, *CONFIRM):
            errors = []
            for parent in (BOOT, FALLBACK):
                try:
                    verify_fold(parent/f"fold{fold}", fold, self.m)
                    break
                except ERRORS as exc:
                    errors.append(str(exc))
            else:
                self.update("phase1_F", "fallback_running", fold=fold, reason="; ".join(errors))
                invoke(self.source/"robust.py", [fold], FALLBACK/f"fold{fold}"/"worker.log", self.fd)
        return evaluate_f()

    def stress_report(self, entries):
        stress = {}
        for name, row in entries.items():
            if name not in PHASE4 or not row.get("folds"):
                continue
            paths = {f: LATER/"jobs"/name/f"fold{f}" for f in row["folds"]}
            scopes = {k: fs for k, fs in (("screen", SCREEN), ("confirmation", CONFIRM))
                      if set(fs) <= paths.keys()}
            stress[name] = {}
            for scope, folds in scopes.items():
                stress[name][scope] = {}
                for condition in ["clean_d4", *STRESS]:
                    import numpy as np
                    val = [self.m[self.m.fold == fold] for fold in folds]
                    ps = np.concatenate([load(paths[f]/f"{condition}.csv", m) for f, m in zip(folds, val)])
                    stress[name][scope][condition] = metrics(np.concatenate([m.label for m in val]), ps)
        write(RUN/"phase4_centering.json", stress)

    def run(self):
        f = None
        self.record["active"] = "phase1_F"
        self.update("phase1_F", "verifying")
        try:
            f = self.f_evidence()
            write(RUN/"phase1_F_analysis.json", f)
            self.update("phase1_F", "complete", path="phase1_F_analysis.json")
        except ERRORS as exc:
            self.update("phase1_F", "blocked", reason=str(exc))
        try:
            _, digest, _, _, _ = inspect_final()
            self.update("final_F_recipe", "authorization_required", recipe_sha256=digest,
                        reason="The exact D2 checkpoint was restored on CPU")
        except ERRORS as exc:
            self.update("final_F_recipe", "blocked", reason=str(exc))
        self.record["active"] = "phase2"
        self.update("phase2", "running")
        phase2(self.fd, self.retry, self.publish)
        self.update("phase2", "queue_processed")
        stage = Stage(LATER, FULL, PHASE3 | PHASE4 | PHASE5 | PHASE6, self.fd, "spatial.py", self.publish, self.retry)

        self.record["active"] = "phase3"
        self.update("phase3", "running")
        stage.candidate("MS_frozen_stage3", PHASE3["MS_frozen_stage3"], gate_control=False)
        frozen_control = stage.records["MS_frozen_stage3"]["state"] == "control_complete"
        control_paths = {fold: LATER/"jobs/MS_frozen_stage3"/f"fold{fold}" for fold in (*SCREEN, *CONFIRM)}
        for name, recipe in list(PHASE3.items())[1:]:
            if recipe["depth"] == 0 and not frozen_control:
                stage.skip(name, "frozen stage-3 matched control is blocked")
            else:
                stage.candidate(name, recipe, control_paths if recipe["depth"] == 0 else None)
        self.update("phase3", "queue_processed")

        self.record["active"] = "phase4"
        self.update("phase4", "running")
        for name, recipe in PHASE4.items():
            stage.candidate(name, recipe)
        self.stress_report(stage.records)
        self.update("phase4", "queue_processed")

        self.record["active"] = "phase5"
        self.update("phase5", "running")
        stage.candidate("V2_last1_control", PHASE5["V2_last1_control"])
        screen = stage.records["V2_last1_control"].get("screen", {}).get("passed")
        for name, recipe in list(PHASE5.items())[1:]:
            if screen:
                stage.candidate(name, recipe)
            else:
                stage.skip(name, "clean V2 last-stage control has no qualifying fold 1/4 evidence")
        self.update("phase5", "queue_processed")

        self.record["active"] = "phase6"
        self.update("phase6", "running")
        diag = RUN/"phase6_diagnostics.json"
        try:
            if not diag.exists():
                invoke(self.source/"diagnostics.py", [diag], RUN/"phase6_diagnostics.log", self.fd)
            result = read(diag)
            immutable(RUN/"phase6_diagnostics_digest.json", {"sha256": sha(diag), "source": self.hashes})
            if result["normalization_intervention_passed"]:
                stage.candidate("D4_CNN", PHASE6["D4_CNN"], gate_control=False)
                if stage.records["D4_CNN"]["state"] == "control_complete":
                    paths = {k: LATER/"jobs/D4_CNN"/f"fold{k}" for k in (*SCREEN, *CONFIRM)}
                    stage.candidate("D4_groupnorm", PHASE6["D4_groupnorm"], paths)
                else:
                    stage.skip("D4_groupnorm", "capacity-matched CNN control failed")
            else:
                for name in ("D4_CNN", "D4_groupnorm"):
                    stage.skip(name, "tiny-set comparisons did not establish a reproducible correctable D4 cause")
            if result["haar_normalization_intervention_passed"]:
                stage.candidate("Haar_CNN", PHASE6["Haar_CNN"], gate_control=False)
                if stage.records["Haar_CNN"]["state"] == "control_complete":
                    paths = {k: LATER/"jobs/Haar_CNN"/f"fold{k}" for k in (*SCREEN, *CONFIRM)}
                    stage.candidate("Haar_noise", PHASE6["Haar_noise"], paths)
                else:
                    stage.skip("Haar_noise", "capacity-matched Haar CNN control failed")
            else:
                for name in ("Haar_CNN", "Haar_noise"):
                    stage.skip(name, "tiny-set comparisons did not establish a reproducible correctable Haar cause")
            stage.skip("B2_substantial", "B2 has a historical hardware qualification and a tiny probe; no two-level corrective intervention was demonstrated")
            self.update("phase6", "queue_processed", reason="X58 residual-C4 evidence is assessed separately in phase 8")
        except ERRORS as exc:
            self.update("phase6", "blocked", reason=str(exc))
        self.record["active"] = "phase7"
        if f:
            self.update("phase7", "complete", path="phase1_F_analysis.json",
                        reason="reused the verified F view bank to compare all eight policies")
        else:
            self.update("phase7", "blocked", reason="verified four-fold RGB/TTA evidence unavailable")
        self.record["active"] = "phase8"
        self.update("phase8", "running")
        try:
            result = run_analysis(self.m, self.entries(), f)
            write(RUN/"phase8_ensembles.json", result)
            self.update("phase8", "complete", path="phase8_ensembles.json")
        except ERRORS as exc:
            self.update("phase8", "blocked", reason=str(exc))
        self.record["active"] = None
        self.update("phase9", "complete", reason="sequential controller processed all scheduled gates")
        self.record["state"] = "queue_processed"
        self.publish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry-blocked", action="store_true")
    parser.add_argument("--audit-receipts", action="store_true", help="verify received milestones on CPU")
    args = parser.parse_args()
    verify_ready("READY")
    if args.audit_receipts:
        import json
        _, registry, audit = received(development())
        print(json.dumps({"registry": registry, "milestones": audit}, indent=2))
        return
    install_signals()
    campaign = None
    try:
        with accelerator() as fd:
            guard(RUN)
            campaign = Campaign(fd, args.retry_blocked)
            campaign.run()
    except BlockingIOError:
        sys.exit("Dell accelerator lock busy")
    except KeyboardInterrupt:
        if campaign:
            campaign.record["state"] = "interrupted"
            campaign.publish()
        sys.exit(130)
    except ERRORS as exc:
        if campaign:
            campaign.record["state"] = "blocked"
            campaign.update("controller", "blocked", reason=str(exc))
        raise


if __name__ == "__main__":
    main()
