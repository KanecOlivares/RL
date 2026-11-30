"""Regenerate the research figures from archived CSVs, with no simulator imports."""
import os
import tempfile
from pathlib import Path

from archive import CONTROL, EXTENDED, REPORT, SCREEN, SEASONS, SEEDS, VERIFICATION
from archive import checkpoints, csv

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "rl-research-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

CREAM = "#faf6ec"
GREEN = "#203d31"
MOSS = "#56785d"
TERRACOTTA = "#a75d45"
GOLD = "#9b762e"
BLUE = "#537c8c"
GRASS = "#9ca786"
GRID = "#ded9cd"
PALETTE = {"Control": GREEN, "E1B": GOLD, "E1C": TERRACOTTA, "E2B": BLUE}
SHORT = {"Control": "PPO control", "E1B": "Water 0.3", "E1C": "Water 0.5", "E2B": "Gamma 0.999"}
OUTCOMES = ["common_reference_return", "total_irrigation_mm", "water_stress_days"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": GREEN,
    "axes.labelcolor": GREEN, "axes.titlecolor": GREEN, "axes.titleweight": "bold",
    "axes.facecolor": CREAM, "figure.facecolor": CREAM, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.65,
    "xtick.color": GREEN, "ytick.color": GREEN, "legend.frameon": False,
    "svg.fonttype": "none", "svg.hashsalt": "lettuce-irrigation-research",
})


def title(fig, text):
    fig.suptitle(text, fontsize=16, fontweight="bold")


def save(fig, name):
    stem = REPORT / "figures" / name
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
    plt.close(fig)


def progress():
    ep = csv(CONTROL / "logs", "episode_metrics.csv")
    evaluation = checkpoints(SCREEN).loc[lambda x: x.experiment_id.eq("Control")]
    fig, (ax, fixed) = plt.subplots(1, 2, figsize=(11, 4.15), sharey=True, layout="constrained")
    title(fig, "Sampled return improved while the fixed policy regressed")
    ax.set_title("Sampled training episodes")
    ax.plot(ep.end_timestep / 1000, ep.total_reward, ".", color=MOSS, alpha=0.23, ms=2.6, label="Episode")
    ax.plot(ep.end_timestep / 1000, ep.total_reward.rolling(50, min_periods=50).mean(),
            color=GREEN, label="Trailing 50 episodes", lw=2)
    ax.set_ylabel("Undiscounted episode return (points)")
    ax.legend(loc="lower right")
    fixed.set_title("Deterministic checkpoint rollouts")
    for (season, part), color in zip(evaluation.groupby("season"), [TERRACOTTA, GOLD, BLUE]):
        fixed.plot(part.checkpoint_timestep / 1000, part.common_reference_return,
                   color=color, linewidth=1.2, alpha=0.85, label=season)
    mean = evaluation.groupby("checkpoint_timestep").common_reference_return.mean()
    fixed.plot(mean.index / 1000, mean, "o-", color=GREEN, lw=2.2, ms=4, label="Season mean")
    fixed.axvline(30.72, color=GRASS, linestyle="--", linewidth=1.1)
    fixed.legend(loc="lower right", ncols=2, fontsize=8)
    for axis in (ax, fixed):
        axis.set_xlabel("Environment steps (thousands)")
        axis.xaxis.set_major_locator(MultipleLocator(20))
    save(fig, "01-learning-and-checkpoints")


def frontier(points):
    """Return exact nondominated points for minimum water and maximum biomass."""
    ordered = points.sort_values(["total_irrigation_mm", "final_biomass_t_ha"], ascending=[True, False])
    biomass = ordered.final_biomass_t_ha
    return ordered.loc[biomass.gt(biomass.cummax().shift(fill_value=-np.inf))]


def tradeoff():
    heuristics = csv(VERIFICATION, "comparison_by_season.csv")
    means = heuristics.groupby("policy")[["total_irrigation_mm", "final_biomass_t_ha"]].mean()
    ppo = checkpoints(SCREEN).loc[lambda x: x.checkpoint_timestep.eq(102400)]
    points = ppo.groupby("experiment_id")[list(means.columns)].mean()
    combined = pd.concat([means, points])
    fig, (full, close) = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
    title(fig, "PPO saves water against the fixed schedule and overlaps the threshold rule")
    curve = frontier(combined)
    full.plot(curve.total_irrigation_mm, curve.final_biomass_t_ha, ":", color=GRASS, lw=1.5, label="Observed frontier")
    for name, (x, y) in means.iterrows():
        full.scatter(x, y, marker="D", color=GOLD, zorder=3)
        offsets = {"no_irrigation": (7, 0), "excessive": (-7, 8),
                   "fixed_schedule": (12, -19), "moisture_threshold": (58, -40)}
        offset = offsets[name]
        full.annotate(name.replace("_", " ").capitalize(), (x, y), xytext=offset, textcoords="offset points",
                      ha="right" if name == "excessive" else "left", fontsize=8.5,
                      arrowprops={"arrowstyle": "-", "color": GOLD} if offset[1] < 0 else None)
    full.scatter(points.total_irrigation_mm, points.final_biomass_t_ha, color=MOSS, s=16, alpha=0.75, label="PPO configurations")
    full.set_title("Three-season means")
    full.set_xlim(-75, 2125)
    full.set_ylim(0.13, 4.02)
    full.legend(loc="lower left", fontsize=8)
    for season, color in zip(SEASONS, [TERRACOTTA, GOLD, BLUE]):
        match = ppo.loc[ppo.season.eq(season)].set_index("experiment_id")
        threshold = heuristics.query("policy == 'moisture_threshold' and season == @season").iloc[0]
        close.scatter(match.total_irrigation_mm, match.final_biomass_t_ha, s=22, color=color, alpha=0.52)
        close.scatter(threshold.total_irrigation_mm, threshold.final_biomass_t_ha,
                      marker="D", color=color, s=43, edgecolor=CREAM, linewidth=0.6, label=season)
        ctrl = match.loc["Control"]
        close.scatter(ctrl.total_irrigation_mm, ctrl.final_biomass_t_ha,
                      marker="o", color=color, edgecolor=GREEN, s=52, linewidth=1, zorder=4)
    close.set_title("Threshold and PPO by matched season")
    close.legend(loc="lower left", fontsize=8)
    close.text(0.98, 0.04, "Diamond  Threshold\nOutlined circle  PPO control", transform=close.transAxes,
               ha="right", va="bottom", fontsize=8)
    for axis in (full, close):
        axis.set_xlabel("Applied irrigation (mm/season)")
        axis.set_ylabel("Final dry biomass (t/ha)")
    save(fig, "02-water-and-biomass")


def screen():
    data = checkpoints(SCREEN).loc[lambda x: x.checkpoint_timestep.eq(102400)]
    measures = ["total_irrigation_mm", "water_stress_days", "common_reference_return"]
    labels = ["Irrigation (mm)", "Stress (days)", "Reference return (points)"]
    means = data.groupby("experiment_id")[measures].mean()
    deltas = means.drop("Control").subtract(means.loc["Control"])
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.6), sharey=True, layout="constrained")
    title(fig, "Changing one PPO setting shifted the water–stress trade-off")
    names = ["Water 0.2", "Water 0.3", "Water 0.5", "Gamma 0.95", "Gamma 0.999", "Entropy 0.001", "Entropy 0.01"]
    for axis, metric, label in zip(axes, measures, labels):
        axis.barh(names, deltas[metric], color=[MOSS] * 3 + [BLUE] * 2 + [TERRACOTTA] * 2)
        axis.axvline(0, color=GREEN, linewidth=0.85)
        axis.set_xlabel(f"Change vs control\n{label}")
        axis.yaxis.grid(False)
    axes[0].invert_yaxis()
    save(fig, "03-controlled-effects")


def seasonal_decisions():
    daily = csv(CONTROL / "analysis", "evaluation_daily_derived.csv")
    final = daily.loc[daily.checkpoint_timestep.eq(102400)]
    fig, axes = plt.subplots(3, 3, figsize=(11.6, 6.05), sharex=True, sharey="row", layout="constrained")
    title(fig, "The final PPO schedule varies with the season")
    for col, (season, data) in enumerate(final.groupby("season")):
        water, moisture, biomass = axes[:, col]
        rain = data.precipitation_mm
        water.set_title(f"{season} · {rain.sum():.1f} mm rain")
        water.bar(data.day, data.actual_irrigation_mm, color=MOSS, width=0.9)
        water.bar(data.day, -rain, color=BLUE, width=0.9)
        water.axhline(0, color=GREEN, linewidth=0.65)
        water.set_ylim(-30, 21)
        water.set_yticks([-20, 0, 20])
        moisture.plot(data.day, data.soil_water_fraction_input, color=GREEN, linewidth=1.2)
        moisture.axhline(0.7, color=GOLD, linestyle="--", linewidth=0.8)
        moisture.set_ylim(0.62, 1.025)
        biomass.plot(data.day, data.biomass_t_ha, color=TERRACOTTA, linewidth=1.5)
        biomass.set_xlabel("Growing day")
        for axis in (water, moisture, biomass):
            for boundary in (34.5, 67.5):
                axis.axvline(boundary, color=GRASS, linestyle=":", linewidth=0.8)
            axis.set_xlim(0, 101)
    for axis, label in zip(axes[:, 0], ["Water (mm/day)", "Available water\n(fraction)", "Dry biomass (t/ha)"]):
        axis.set_ylabel(label)
    axes[0, 2].legend(handles=[Line2D([], [], lw=4, color=MOSS, label="Irrigation"),
                              Line2D([], [], lw=4, color=BLUE, label="Rain")], fontsize=8)
    save(fig, "04-seasonal-decisions")


def seed_comparison():
    data = checkpoints(SEEDS)
    curves = data.groupby(["experiment_id", "training_seed", "checkpoint_timestep"])[OUTCOMES].mean()
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.1), sharex="row", sharey="row", layout="constrained")
    title(fig, "Discount stability varies by seed while water penalties raise stress")
    for col, seed in enumerate([42, 123, 456]):
        upper, lower = axes[:, col]
        upper.set_title(f"Training seed {seed}")
        for identifier in ("Control", "E2B"):
            line = curves.loc[identifier, seed].common_reference_return
            upper.plot(line.index / 1000, line, "o-", ms=3, lw=1.55,
                       color=PALETTE[identifier], label=SHORT[identifier])
        upper.set_xlabel("Environment steps (thousands)")
        endpoint = curves.xs((seed, 102400), level=("training_seed", "checkpoint_timestep"))
        ref = endpoint.loc["Control"]
        for identifier in ("E1B", "E1C"):
            delta = endpoint.loc[identifier] - ref
            lower.plot([0, delta.total_irrigation_mm], [0, delta.water_stress_days], "o-",
                       color=PALETTE[identifier], lw=1.5, ms=4, label=SHORT[identifier])
        lower.set_xlabel("Irrigation change (mm)")
        lower.set_xlim(-19, 1)
        lower.set_ylim(-2, 46)
    axes[0, 0].set_ylabel("Reference return (points)")
    axes[1, 0].set_ylabel("Stress change (days)")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    axes[1, 0].legend(loc="upper right", fontsize=8)
    save(fig, "05-seed-reliability")


def continuation():
    data = checkpoints(EXTENDED)
    outcomes = data.groupby(["experiment_id", "checkpoint_timestep"])[OUTCOMES].mean()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, layout="constrained")
    title(fig, "Another 102,400 resumed steps yielded limited gains")
    labels = ["Reference return (points)", "Applied irrigation (mm)", "Depletion stress (days)"]
    for axis, metric, label in zip(axes, OUTCOMES, labels):
        for identifier, color in PALETTE.items():
            line = outcomes.loc[identifier, metric].loc[102400:]
            axis.plot(line.index / 1000, line, "o-", color=color, ms=3, lw=1.4, label=SHORT[identifier])
        axis.set_xlabel("Cumulative steps (thousands)")
        axis.set_ylabel(label)
        axis.xaxis.set_major_locator(MultipleLocator(25))
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=9, loc="outside lower center", ncols=4)
    save(fig, "06-resumed-training")


if __name__ == "__main__":
    (REPORT / "figures").mkdir(parents=True, exist_ok=True)
    for plot in (progress, tradeoff, screen, seasonal_decisions, seed_comparison, continuation):
        plot()
