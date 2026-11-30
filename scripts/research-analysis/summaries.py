"""Print source-derived numbers used in the experimental and policy reports."""
import numpy as np
import pandas as pd

from archive import CONTROL, EXTENDED, SCREEN, SEEDS, VERIFICATION, checkpoints, csv

OUTCOMES = ["common_reference_return", "total_irrigation_mm", "final_biomass_t_ha",
            "water_stress_days", "total_drainage_mm", "biomass_per_irrigation"]
REWARD = ["total_growth_reward", "total_irrigation_penalty", "total_stress_penalty"]


def print_table(title, table):
    print(f"\n{title}\n{table.to_string(float_format=lambda value: f'{value:.6f}')}")


def learning():
    ep = csv(CONTROL / "logs", "episode_metrics.csv")
    blocks = pd.cut(ep.end_timestep, np.arange(0, 102401, 20480))
    metrics = ["total_reward", *OUTCOMES[1:-1], *REWARD]
    print_table("Sampled control means by block", ep.groupby(blocks, observed=True)[metrics].mean())
    print_table("Sampled control return SD by block", ep.groupby(blocks, observed=True).total_reward.std())
    data = checkpoints(SCREEN)
    control = data.loc[data.experiment_id.eq("Control")]
    print_table("Deterministic control checkpoints", control.groupby("checkpoint_timestep")[OUTCOMES + REWARD].mean())


def comparisons():
    data = checkpoints(SCREEN)
    final = data.loc[data.checkpoint_timestep.eq(102400)]
    mean = final.groupby("experiment_id")[["total_reward", *OUTCOMES]].mean()
    print_table("Screen endpoint means", mean)
    print_table("Screen endpoint differences vs control", mean.subtract(mean.loc["Control"]))
    heuristic = csv(VERIFICATION, "comparison_by_season.csv").rename(columns={"cumulative_reward": OUTCOMES[0]})
    heuristic["biomass_per_irrigation"] = heuristic.final_biomass_t_ha / heuristic.total_irrigation_mm.replace(0, np.nan)
    print_table("Heuristic means", heuristic.groupby("policy")[OUTCOMES].mean())
    threshold = heuristic.loc[heuristic.policy.eq("moisture_threshold")].set_index("season")
    control = final.loc[final.experiment_id.eq("Control")].set_index("season")
    print_table("Control minus threshold by season", control[OUTCOMES] - threshold[OUTCOMES])
    continuation = checkpoints(EXTENDED).groupby(["checkpoint_timestep", "experiment_id"])[OUTCOMES].mean()
    print_table("Continuation endpoint differences", continuation.loc[204800] - continuation.loc[102400])
    seeds = csv(SEEDS, "seed_level_results.csv").groupby("experiment_id")
    print_table("Outcomes across seeds", seeds[OUTCOMES].mean())
    print_table("Return SD across seeds", seeds.common_reference_return.std())


def behavior():
    daily = csv(CONTROL / "analysis", "evaluation_daily_derived.csv")
    active = daily.loc[daily.actual_irrigation_mm.gt(0)]
    steps = daily.groupby("checkpoint_timestep").soil_water_fraction_input.min().to_frame("lowest_pre_action_water")
    steps["positive_events"] = active.groupby("checkpoint_timestep").size()
    steps["median_event_mm"] = active.groupby("checkpoint_timestep").actual_irrigation_mm.median()
    print_table("Irrigation events at control checkpoints", steps)
    final = daily.loc[daily.checkpoint_timestep.eq(102400)]
    print_table("Irrigation by season and elapsed-day third",
                final.groupby(["season", "stage"]).actual_irrigation_mm.agg(["size", "mean"]))
    previous_rain = final.precipitation_scaled_input.gt(0).rename("after_rain")
    print_table("Irrigation after rain and on other days",
                final.groupby(["season", previous_rain]).actual_irrigation_mm.agg(["size", "mean"]))
    moisture = pd.cut(final.soil_water_fraction_input, [0, 0.7, 0.8, 0.9, 1], include_lowest=True)
    print_table("Irrigation by pre-action soil water band",
                final.groupby(moisture, observed=True).actual_irrigation_mm.agg(["size", "mean", "median"]))
    stochastic = csv(SCREEN, "stochastic_evaluation.csv")
    print_table("Sampled control checkpoint outcomes", stochastic.groupby("checkpoint_timestep")[OUTCOMES].mean())


if __name__ == "__main__":
    learning()
    comparisons()
    behavior()
