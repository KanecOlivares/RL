"""Common-reward scoring, learning stability, and matched outcomes for Stage 3.4."""
import numpy as np
import pandas as pd

from src.analysis.integrity import close
from src.analysis.learning import OUTCOMES
from src.analysis.statistics import describe, differences, safe_ratio

REFERENCE_COMPONENTS = ['reference_growth_reward', 'reference_irrigation_penalty',
                        'reference_stress_penalty', 'common_reference_return']
METRICS = [*OUTCOMES, 'common_reference_return', 'mean_action', 'action_std',
           'lower_saturation_fraction', 'upper_saturation_fraction']
PHYSICAL_METRICS = [*OUTCOMES[1:8], 'biomass_per_irrigation']
MATCHED_METRICS = ['common_reference_return', *PHYSICAL_METRICS]


def reference_rewards(daily, environment):
    """Recompute the original undiscounted objective from physical daily logs."""
    reward = environment['reward']
    stress = ((1 - daily.soil_water_fraction - reward['stress_threshold']) /
              (1 - reward['stress_threshold'])).clip(0, 1)
    growth = daily.biomass_change_t_ha * reward['growth_weight'] / reward['biomass_scale_t_ha']
    irrigation = daily.actual_irrigation_mm * reward['irrigation_weight'] / environment['max_irrigation_mm']
    penalty = stress * reward['stress_weight']
    return pd.DataFrame(dict(reference_growth_reward=growth, reference_irrigation_penalty=irrigation,
                             reference_stress_penalty=penalty, common_reference_return=growth - irrigation - penalty))


def scored_episodes(episodes, daily, keys, native, reference):
    scored = daily.join(reference_rewards(daily, reference))
    sums = scored.groupby(keys, sort=False)[REFERENCE_COMPONENTS].sum().reset_index()
    result = episodes.merge(sums, on=keys, how='left', validate='one_to_one')
    coefficient_delta = (native['reward']['irrigation_weight'] - reference['reward']['irrigation_weight'])
    expected_delta = result.total_irrigation_mm * coefficient_delta / native['max_irrigation_mm']
    if result[REFERENCE_COMPONENTS].isna().any().any() or not close(
        result.common_reference_return - result.total_reward, expected_delta
    ):
        raise ValueError('Native and common-reference returns do not reconcile')
    return result, scored


def matched_comparison(values, reference, *, keys, metrics=MATCHED_METRICS):
    """Reject incomplete held-fixed panels instead of silently dropping seasons."""
    if values.duplicated([*keys, 'experiment_id']).any() or reference.duplicated(keys).any():
        raise ValueError('Comparison requires one row per experiment and matching weather key')
    expected = set(reference[keys].itertuples(index=False, name=None))
    for _, group in values.groupby('experiment_id', sort=False):
        if set(group[keys].itertuples(index=False, name=None)) != expected:
            raise ValueError('Comparison requires matching weather seasons and checkpoint panels')
    return differences(values, keys, reference, metrics, 'experiment_id')


def stability(evaluations):
    means = evaluations.groupby(['experiment_id', 'checkpoint_timestep'], sort=False)[METRICS].mean().reset_index()
    grouped = pd.concat([evaluations, means.assign(season='mean')], ignore_index=True)
    summaries, changes = [], []
    for (experiment_id, season), panel in grouped.groupby(['experiment_id', 'season'], sort=False):
        panel = panel.sort_values('checkpoint_timestep').reset_index(drop=True)
        for basis in ['total_reward', 'common_reference_return']:
            metric = panel[basis].to_numpy()
            steps = panel.checkpoint_timestep.to_numpy()
            best = int(metric.argmax())
            peak_so_far = np.maximum.accumulate(metric)
            drawdowns = peak_so_far - metric
            trough = int(drawdowns.argmax())
            preceding_peak = int(metric[:trough + 1].argmax())
            recovered = np.flatnonzero(metric[trough + 1:] >= metric[preceding_peak])
            recovery = int(steps[trough + 1 + recovered[0]]) if len(recovered) else None
            if drawdowns[trough] <= 0:
                recovery = None
            deltas = np.diff(metric)
            worst = int(deltas.argmin()) + 1
            has_regression = deltas[worst - 1] < 0
            summaries.append(dict(experiment_id=experiment_id, season=season, reward_basis=basis,
                maximum_return=float(metric[best]), maximum_timestep=int(steps[best]), final_return=float(metric[-1]),
                checkpoint_return_sd=float(metric.std(ddof=1)), adjacent_regressions=int((deltas < -1e-9).sum()),
                largest_adjacent_regression=max(0., -float(deltas[worst - 1])),
                adjacent_from_timestep=int(steps[worst - 1]) if has_regression else None,
                adjacent_to_timestep=int(steps[worst]) if has_regression else None,
                max_drawdown=float(drawdowns[trough]),
                drawdown_peak_timestep=int(steps[preceding_peak]) if drawdowns[trough] > 0 else None,
                drawdown_trough_timestep=int(steps[trough]) if drawdowns[trough] > 0 else None,
                drawdown_recovery_timestep=recovery,
                steps_to_drawdown_recovery=recovery - int(steps[trough]) if recovery is not None else None,
                final_return_minus_drawdown_peak=float(metric[-1] - metric[preceding_peak]) if drawdowns[trough] > 0 else None,
                **{key + '_change_at_largest_regression': (
                    float(panel[key].iloc[worst] - panel[key].iloc[worst - 1]) if has_regression else None
                ) for key in ['total_irrigation_mm', 'final_biomass_t_ha', 'water_stress_days', 'total_drainage_mm']}))
            changes.extend(dict(experiment_id=experiment_id, season=season, reward_basis=basis,
                previous_timestep=int(steps[i-1]), checkpoint_timestep=int(steps[i]), return_change=float(deltas[i-1]),
                drawdown=float(drawdowns[i]),
                **{key + '_change': float(panel[key].iloc[i] - panel[key].iloc[i-1])
                   for key in ['total_irrigation_mm', 'final_biomass_t_ha', 'water_stress_days', 'total_drainage_mm']})
                for i in range(1, len(panel)))
    return pd.DataFrame(summaries), pd.DataFrame(changes)


def pareto_labels(panel):
    irrigation = panel.total_irrigation_mm.to_numpy()
    biomass = panel.final_biomass_t_ha.to_numpy()
    lower = irrigation[:, None] < irrigation
    higher = biomass[:, None] > biomass
    dominates = ((lower | (irrigation[:, None] == irrigation)) &
                 (higher | (biomass[:, None] == biomass)) & (lower | higher))
    return ['|'.join(panel.experiment_id[mask]) for mask in dominates.T]


def water_tradeoffs(finals, heuristic, threshold):
    if not 0 < threshold <= 1:
        raise ValueError('Biomass retention must be in (0, 1]')
    inputs = pd.concat([finals, heuristic], ignore_index=True)
    columns = ['total_irrigation_mm', 'final_biomass_t_ha', 'water_stress_days', 'total_drainage_mm',
               'biomass_per_irrigation', 'common_reference_return']
    means = inputs.groupby('experiment_id', sort=False)[columns].mean().reset_index().assign(season='mean')
    inputs = pd.concat([inputs[['experiment_id', 'season', *columns]], means], ignore_index=True)
    reference = inputs[inputs.experiment_id.eq('moisture_threshold')][
        ['season', 'final_biomass_t_ha', 'total_irrigation_mm']
    ].rename(columns={'final_biomass_t_ha': 'threshold_biomass_t_ha',
                      'total_irrigation_mm': 'threshold_irrigation_mm'})
    result = inputs.merge(reference, on='season', validate='many_to_one')
    result['biomass_difference_t_ha'] = result.final_biomass_t_ha - result.threshold_biomass_t_ha
    result['irrigation_difference_mm'] = result.total_irrigation_mm - result.threshold_irrigation_mm
    result['biomass_retention_fraction'] = safe_ratio(result.final_biomass_t_ha, result.threshold_biomass_t_ha)
    result['biomass_retention_threshold'] = threshold
    result['meets_retention_threshold'] = result.biomass_retention_fraction >= threshold
    result['less_water_meets_retention'] = result.meets_retention_threshold & (result.irrigation_difference_mm < 0)
    result['dominated_by'] = ''
    for _, panel in result.groupby('season', sort=False):
        result.loc[panel.index, 'dominated_by'] = pareto_labels(panel)
    result['pareto_efficient'] = result.dominated_by.eq('')
    by_season = result[result.season.ne('mean')].groupby('experiment_id').meets_retention_threshold.all()
    result['meets_retention_in_every_season'] = result.experiment_id.map(by_season)
    return result


def stochastic_comparison(stochastic, deterministic):
    identity = ['checkpoint_timestep', 'season']
    metrics = ['total_reward', 'total_irrigation_mm', 'final_biomass_t_ha', 'water_stress_days',
               'total_drainage_mm', 'mean_action', 'action_std',
               'lower_saturation_fraction', 'upper_saturation_fraction']
    selected = deterministic[deterministic.checkpoint_timestep.isin(stochastic.checkpoint_timestep)]
    reference = selected[identity + metrics].melt(identity, var_name='metric', value_name='deterministic')
    summary = describe(stochastic, identity, metrics).merge(reference, on=[*identity, 'metric'], validate='one_to_one')
    summary['stochastic_mean_minus_deterministic'] = summary['mean'] - summary['deterministic']
    return summary
