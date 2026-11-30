"""Read-only inventory and consistency checks for the archived research runs."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/reports/research-analysis"
EXPERIMENTS = ROOT / "results/experiments"
CONTROL = EXPERIMENTS / "ppo_baseline_v1_20261130T015047Z_h0gjflqa"
SMOKE = EXPERIMENTS / "ppo_baseline_20261129T213445Z_cq46iv0e"
VERIFICATION = ROOT / "results/verification"
COMPARISONS = ROOT / "results/comparisons"
SCREEN = COMPARISONS / "stage_3_4_20261130T024529Z_vjc9g_jf"
EXTENDED = COMPARISONS / "stage_3_4b_20261130T031012Z_51i60jpj"
SEEDS = COMPARISONS / "stage_3_5_20261130T031014Z_417ttv9h"
SEASONS = ["2021-2022", "2022-2023", "2023-2024"]
SETTINGS = {
    "Control": "Reference (water 0.1, γ 0.99, entropy 0)",
    "E1A": "Irrigation penalty 0.2",
    "E1B": "Irrigation penalty 0.3",
    "E1C": "Irrigation penalty 0.5",
    "E2A": "γ 0.95",
    "E2B": "γ 0.999",
    "E3A": "Entropy 0.001",
    "E3B": "Entropy 0.01",
}


def load(path):
    return json.loads(path.read_text())


def csv(directory, filename, **kwargs):
    return pd.read_csv(directory / filename, **kwargs)


def checkpoints(directory):
    return csv(directory, "checkpoint_evaluation.csv")


def suite(comparison):
    return ROOT / load(comparison / "manifest.json")["suite"] / "suite.json"


def audit_evaluation(manifest):
    directory = manifest.parent
    counts = Counter()
    rollouts = load(manifest).get("rollouts")
    paths = (directory / r["directory"] for r in rollouts) if rollouts else [directory]
    for path in paths:
        meta = load(path / "manifest.json")
        if meta["split"] != "train" or meta["season"] not in SEASONS:
            raise ValueError(f"Unexpected split or season in {path}")
        days = csv(path, "daily_trajectories.csv")
        ep, = csv(path, "episode_metrics.csv").itertuples()
        if ep.termination_reason != "maturity" or ep.episode_days != 100:
            raise ValueError(f"Unexpected termination in {path}")
        if days.season.unique().tolist() != [ep.season] or ep.season != meta["season"]:
            raise ValueError(f"Season mismatch in {path}")
        np.testing.assert_array_equal(days.day, np.arange(1, ep.episode_days + 1))
        np.testing.assert_allclose(days.total_reward, days.growth_reward - days.irrigation_penalty - days.stress_penalty)
        np.testing.assert_allclose(
            [days.total_reward.sum(), days.actual_irrigation_mm.sum(),
             days.biomass_t_ha.iloc[-1], days.drainage_mm.sum(),
             days.precipitation_mm.sum(), days.water_stress.gt(0).sum()],
            [ep.total_reward, ep.total_irrigation_mm, ep.final_biomass_t_ha,
             ep.total_drainage_mm, ep.total_precipitation_mm, ep.water_stress_days],
            err_msg=str(path),
        )
        counts[meta["mode"]] += 1
    return counts


def audit_panel(directory, expected_rows):
    data = checkpoints(directory)
    keys = ["experiment_id", "training_seed", "checkpoint_timestep"]
    if len(data) != expected_rows or data.duplicated(keys + ["season"]).any():
        raise ValueError(f"Unexpected rows or duplicate checkpoint-season keys in {directory}")
    for _, panel in data.groupby(keys):
        if sorted(panel.season) != SEASONS:
            raise ValueError(f"Incomplete weather panel in {directory}")
    reference = data.total_growth_reward - 0.005 * data.total_irrigation_mm - data.total_stress_penalty
    np.testing.assert_allclose(data.common_reference_return, reference)
    np.testing.assert_allclose(
        data.total_reward,
        data.total_growth_reward - data.total_irrigation_penalty - data.total_stress_penalty,
    )
    weather = csv(VERIFICATION, "comparison_by_season.csv").groupby("season").total_precipitation_mm.first()
    np.testing.assert_allclose(data.total_precipitation_mm, data.season.map(weather))


def audit_screen():
    """Confirm the declared one-factor interventions against effective settings."""
    reference = load(CONTROL / "manifest.json")
    ledger = load(suite(SCREEN))
    changes = {
        "E1A": ("irrigation_weight", 0.2), "E1B": ("irrigation_weight", 0.3),
        "E1C": ("irrigation_weight", 0.5), "E2A": ("gamma", 0.95),
        "E2B": ("gamma", 0.999), "E3A": ("ent_coef", 0.001), "E3B": ("ent_coef", 0.01),
    }
    for identifier, (parameter, value) in changes.items():
        run = ROOT / ledger["variants"][identifier]["run"]
        candidate = load(run / "manifest.json")
        env = reference["environment"].copy()
        ppo = reference["effective_ppo"].copy()
        if parameter == "irrigation_weight":
            env["reward"] = env["reward"] | {parameter: value}
        else:
            ppo[parameter] = value
        hold_fixed = ("seed", "actual_timesteps", "starting_timestep", "ending_timestep",
                      "effective_device", "training_seasons")
        if (candidate["environment"] != env or candidate["effective_ppo"] != ppo
                or any(candidate[field] != reference[field] for field in hold_fixed)):
            raise ValueError(f"Controlled settings differ from plan in {run}")


def audit():
    """Verify archived CSVs and manifests without importing the simulator or PPO."""
    runs = sorted(EXPERIMENTS.glob("*/manifest.json"))
    for path in runs:
        meta = load(path)
        if not meta.get("completed_at_utc") or meta.get("failures"):
            raise ValueError(f"Incomplete or failed run {path}")
        directory = path.parent / "logs"
        ep = csv(directory, "episode_metrics.csv")
        updates = csv(directory, "ppo_metrics.csv")
        daily = csv(directory, "daily_trajectories.csv", usecols=["training_timestep", "season", "split"])
        if len(ep) != meta["completed_episodes"] or len(updates) != meta["optimization_cycles"]:
            raise ValueError(f"Training row count mismatch in {path}")
        if not set(daily.season).issubset(SEASONS) or set(daily.split) != {"train"}:
            raise ValueError(f"Unexpected training season or split in {path}")
        np.testing.assert_array_equal(
            daily.training_timestep, np.arange(meta["starting_timestep"] + 1, meta["ending_timestep"] + 1)
        )
        season_counts = meta.get("completed_episodes_by_season")
        if season_counts is not None and ep.season.value_counts().to_dict() != season_counts:
            raise ValueError(f"Training season counts disagree in {path}")
        np.testing.assert_allclose(ep.total_reward, ep.total_growth_reward - ep.total_irrigation_penalty - ep.total_stress_penalty)
    for directory, count in ((SCREEN, 264), (EXTENDED, 252), (SEEDS, 396)):
        audit_panel(directory, count)
    for directory, key in ((SCREEN, "variants"), (SEEDS, "jobs")):
        ledger = load(suite(directory))
        if not ledger.get("completed_at_utc") or any(job["status"] != "complete" for job in ledger[key].values()):
            raise ValueError(f"Incomplete suite {directory}")
    audit_screen()
    repeated = csv(VERIFICATION, "repeatability.csv")
    if len(repeated) != 12 or not repeated.exact_match.all():
        raise ValueError("Stage 1 repeatability check failed")
    rollout_manifests = {
        p.parent / "manifest.json"
        for source in (EXPERIMENTS, ROOT / "results/suites")
        for p in source.rglob("episode_metrics.csv")
        if (p.parent / "manifest.json").exists()
    }
    modes = Counter()
    for path in sorted(rollout_manifests):
        modes.update(audit_evaluation(path))
    print(f"Audited {len(runs)} run manifests and training logs, "
          f"{modes['deterministic']} deterministic and {modes['stochastic']} stochastic policy rollouts, "
          "seven one-factor settings, and three matched comparison panels.")


if __name__ == "__main__":
    audit()
