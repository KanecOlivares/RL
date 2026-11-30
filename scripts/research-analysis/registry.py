"""Rebuild the research experiment registry from the pinned archive."""
import os

from archive import CONTROL, EXPERIMENTS, EXTENDED, REPORT, ROOT, SCREEN, SEASONS, SEEDS
from archive import SETTINGS, SMOKE, VERIFICATION
from archive import checkpoints, csv, load, suite


def link(path, label):
    return f"[{label}]({os.path.relpath(path, REPORT)})"


def metrics(frame, reward):
    means = frame.mean(numeric_only=True)
    return (f"{means[reward]:.3f} / {means.total_irrigation_mm:.2f} / "
            f"{means.final_biomass_t_ha:.5f} / {means.water_stress_days:.1f}")


QUESTIONS = {
    "Control": "Can PPO learn on matched weather?",
    "E1A": "Does a mild water penalty save irrigation?",
    "E1B": "Is there an intermediate water–stress trade-off?",
    "E1C": "Does a strong water penalty save more irrigation?",
    "E2A": "Does a shorter discount horizon reduce regression?",
    "E2B": "Does a longer discount horizon reduce regression?",
    "E3A": "Does slight entropy regularization help stability?",
    "E3B": "Does wider sampling help stability?",
}


def policy_row(identifier, run, source, panel, question, setting, finding, extra=None):
    meta = load(run / "manifest.json")
    steps = f"{meta['ending_timestep']:,}"
    if meta["starting_timestep"]:
        steps = f"{meta['starting_timestep']:,} → {steps}"
    sources = [link(run / "manifest.json", "run"), link(run / "config.yaml", "config"), link(source, "evaluation")]
    if extra:
        sources.append(link(extra, "audit"))
    reward = "common_reference_return" if "common_reference_return" in panel else "total_reward"
    seasons = "all three" if sorted(panel.season.unique()) == SEASONS else ", ".join(sorted(panel.season.unique()))
    return [identifier, question, setting, str(meta["seed"]), steps, f"Train · {seasons}",
            metrics(panel, reward), finding, " · ".join(sources)]


def render():
    lines = [
        "# Experiment registry", "",
        "One row per archived PPO training run or diagnostic regimen. The stochastic rows reference "
        "frozen policies and add no training runs. Final metrics are undiscounted reference return "
        "/ applied irrigation (mm) / dry biomass (t/ha) / depletion-proxy stress days. PPO and "
        "heuristic rows use unweighted season means at the stated endpoint. The stochastic rows "
        "give a focal mean and its sampling scope explicitly. A continuation budget is cumulative. "
        "All three means 2021–2022, 2022–2023 and 2023–2024. Seed on heuristic rows identifies the "
        "verification reset. Seed on PPO rows identifies training. Linked run manifests give the full run IDs.", "",
        "| Experiment | Research question | Configuration change | Seed | Training steps | Evaluation split and seasons | R / mm / t/ha / days | Finding | Sources |",
        "| --- | --- | --- | ---: | ---: | --- | --- | --- | --- |",
    ]

    def row(values):
        lines.append("| " + " | ".join(values) + " |")

    heuristic = csv(VERIFICATION, "comparison_by_season.csv")
    for name, setting, finding in (
        ("no_irrigation", "0 mm/day", "Water-deficit anchor"),
        ("excessive", "20 mm/day", "Large drainage and low biomass"),
        ("fixed_schedule", "10 mm every third day from day index 0", "More water and drainage than threshold"),
        ("moisture_threshold", "10 mm when available water <0.7", "Strongest diagnostic reference by return"),
    ):
        panel = heuristic.loc[heuristic.policy.eq(name)]
        row([name, "Does the simulator produce plausible contrasts?", setting, "42", "—",
             "Train · all three", metrics(panel, "cumulative_reward"), finding,
             " · ".join([link(VERIFICATION / "comparison_by_season.csv", "season metrics"),
                         link(VERIFICATION / "manifest.json", "verification"),
                         link(ROOT / "scripts/validate_environment.py", "rules")])])

    early, = (SMOKE / "rollouts").glob("final_model*")
    row(policy_row("Stage 2 smoke", SMOKE, early / "episode_metrics.csv", csv(early, "episode_metrics.csv"),
                   "Does the optimizer update and replay?", "Reference at short budget",
                   "Pipeline verified; final schedule still water-intensive"))
    screened = checkpoints(SCREEN)
    for identifier, finding in zip(SETTINGS, [
        "Recovered from a 7.23-point drawdown",
        "Saved 3.7 mm; added 11.3 stress days",
        "Saved 7.9 mm; added 24.7 stress days",
        "Saved 12.0 mm; added 39.3 stress days",
        "Smaller drawdown; used more water at endpoint",
        "Smaller drawdown at seed 42; lower endpoint return",
        "Slightly lower water; drawdown persisted",
        "Broader sampling; larger drawdown",
    ]):
        panel = screened.loc[screened.experiment_id.eq(identifier) & screened.checkpoint_timestep.eq(102400)]
        run = CONTROL if identifier == "Control" else EXPERIMENTS / panel.run_id.iloc[0]
        row(policy_row(identifier, run, SCREEN / "checkpoint_evaluation.csv", panel,
                       QUESTIONS[identifier], SETTINGS[identifier], finding))

    ledger = load(suite(SEEDS))
    for identifier, job in ledger["jobs"].items():
        continuation = job["kind"] == "continuation"
        directory, steps = (EXTENDED, 204800) if continuation else (SEEDS, 102400)
        panel = checkpoints(directory)
        run = ROOT / job["run"]
        panel = panel.loc[panel.run_id.eq(run.name) & panel.checkpoint_timestep.eq(steps)]
        treatment = job["experiment_id"]
        if continuation:
            changes = {"Control": "Return fell; stress rose", "E2B": "Return slightly lower",
                       "E1B": "Similar return; 1.63 mm less water", "E1C": "+0.207 return; seven fewer stress days"}
            finding = changes[treatment]
            question = "Does more training improve outcomes and stabilize behavior?"
            setting = f"{SETTINGS[treatment]}; resume from 102,400"
        else:
            question = "Does the seed-42 pattern recur at a matched budget?"
            setting = f"{SETTINGS[treatment]}; fresh seed"
            control = csv(SEEDS, "seed_level_results.csv")
            ref, = control.loc[control.experiment_id.eq("Control") &
                               control.training_seed.eq(job["training_seed"])].itertuples()
            finding = ("Independent control reference" if treatment == "Control" else
                       f"Δ vs same-seed control · {panel.total_irrigation_mm.mean() - ref.total_irrigation_mm:+.1f} mm, "
                       f"{panel.common_reference_return.mean() - ref.common_reference_return:+.2f} return")
        row(policy_row(identifier, run, directory / "checkpoint_evaluation.csv", panel,
                       question, setting, finding, ROOT / job["audit"]))

    focal = csv(SCREEN, "stochastic_evaluation.csv")
    row(["Stage 3.4 stochastic", "Does sampling compensate at the control regression?",
         "Frozen Control at 20,480 / 30,720 / 40,960 / 102,400", "42; eval 101/202/303/404/505", "102,400 archive",
         "Train · all three · 60 rollouts", metrics(focal.loc[focal.checkpoint_timestep.eq(30720)], "common_reference_return"),
         "Focal sampling adds irrigation and drainage", link(SCREEN / "stochastic_evaluation.csv", "rollouts")])
    followup = csv(SEEDS, "stochastic_evaluation.csv")
    worst = followup.loc[followup.experiment_id.eq("E2B") & followup.training_seed.eq(456) &
                         followup.checkpoint_timestep.eq(61440) & followup.season.eq("2021-2022")]
    row(["Stage 3.5 stochastic", "Does sampling compensation recur at triggered losses?",
         "Frozen E1B/123, E1C/123, E1C/456, E2B/456 and neighboring checkpoints",
         "123/456; eval 101/202/303/404/505", "102,400 per archive",
         "Train · all three · 180 rollouts", metrics(worst, "common_reference_return"),
         "Focal E2B/456 case at 61,440 in 2021–2022; compensation in each triggering season",
         link(SEEDS / "stochastic_evaluation.csv", "rollouts")])
    lines += [
        "", "## Planned work with missing outcome records", "",
        "- Validation 2024–2025 and held-out test 2025–2026 have complete weather windows. "
        "The archived policy rollout manifests contain only training seasons. "
        f"{link(ROOT / 'data/processed/quality_report.json', 'Weather quality record')}",
        "- The original one-season Stage 1 diagnostic output is a subset of the subsequent verification. "
        f"The latter records 24 executions, including exact repeats of 12 policy-season pairs. "
        f"{link(ROOT / 'results/logs/2021-2022_summary.csv', 'Initial diagnostics')} · "
        f"{link(VERIFICATION / 'repeatability.csv', 'Repeatability')}",
        "- A direct drainage penalty, changed weather inputs, and an uninterrupted comparison at "
        "204,800 steps remain proposed experiments.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (REPORT / "06-experiment-registry.md").write_text(render(), encoding="utf-8")
