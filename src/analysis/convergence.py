"""Empirical checkpoint stability on fixed inputs and matched weather."""
import numpy as np
import pandas as pd

from src.analysis.behavior import stage
from src.analysis.sensitivity import BEFORE

INTERVAL = 10_240
WINDOW = 4
NEAR_ZERO = 1e-9
LIMITS = dict(performance=.01, irrigation=.05, biomass=.01, policy=.5, trajectory=.5)
OUTCOMES = dict(performance='common_reference_return', irrigation='total_irrigation_mm',
                biomass='final_biomass_t_ha')


def reference_panel(daily, maturity):
    """Sample observed moisture ranks and weather extremes within every season and stage."""
    daily = daily.assign(stage=stage(daily.day - 1, maturity))
    rows = []
    moisture, temperature, rain, et = BEFORE[0], *BEFORE[3:]
    for _, group in daily.groupby(['season', 'stage'], observed=True, sort=True):
        group = group.sort_values(['checkpoint_timestep', 'day'])
        chosen = {}
        for column, quantiles in [(moisture, (0, .25, .5, .75, 1)), (rain, (0, 1)),
                                  (temperature, (0, 1)), (et, (0, 1))]:
            for q in quantiles:
                index = (group[column] - group[column].quantile(q)).abs().idxmin()
                chosen.setdefault(index, []).append(f'{column}:{q:g}')
        for index, reasons in chosen.items():
            row = group.loc[index]
            rows.append(dict(reference_id=f'{row.season}_{row.checkpoint_timestep}_{row.day}',
                             reference_season=row.season, stage=row.stage,
                             source_run_id=row.run_id, source_checkpoint=int(row.checkpoint_timestep),
                             source_day=int(row.day), source_date=row.date, selection='|'.join(reasons),
                             moisture_band='low' if row[moisture] <= group[moisture].quantile(.33) else
                             'high' if row[moisture] >= group[moisture].quantile(.67) else 'middle',
                             recent_weather='rain' if row[rain] > 0 else 'dry',
                             **{column: row[column] for column in BEFORE}))
    result = pd.DataFrame(rows)
    if result.reference_id.duplicated().any() or len(result.groupby(['reference_season', 'stage'])) != 9:
        raise ValueError('Expected unique shared observations across three seasons and each growing stage')
    return result


def difference_stats(values):
    values = pd.Series(values, dtype=float)
    return dict(n=len(values), mae_mm=values.mean(), median_mm=values.median(),
                p90_mm=values.quantile(.90), p95_mm=values.quantile(.95),
                max_mm=values.max())


def policy_difference(left, right):
    if set(left.reference_id) != set(right.reference_id):
        raise ValueError('Policies must be compared on the same frozen observations')
    pairs = left.merge(right[['reference_id', 'predicted_irrigation_mm', *BEFORE]],
                       on='reference_id', validate='one_to_one', suffixes=('', '_right'))
    if not np.array_equal(pairs[BEFORE].to_numpy(dtype=np.float32),
                          pairs[[f'{column}_right' for column in BEFORE]].to_numpy(dtype=np.float32)):
        raise ValueError('Observation vectors must agree for every reference identifier')
    pairs['difference'] = (pairs.predicted_irrigation_mm - pairs.predicted_irrigation_mm_right).abs()
    rows = [dict(stratum='all', level='mean', **difference_stats(pairs.difference))]
    for column in ['reference_season', 'stage', 'moisture_band', 'recent_weather']:
        rows.extend(dict(stratum=column, level=value, **difference_stats(group.difference))
                    for value, group in pairs.groupby(column, observed=True))
    return rows


def trajectory_difference(left, right):
    keys = ['season', 'date']
    pairs = left[keys + ['actual_irrigation_mm']].merge(
        right[keys + ['actual_irrigation_mm']], on=keys, how='outer', indicator=True,
        suffixes=('_left', '_right'), validate='one_to_one')
    rows = []
    for season, group in [*pairs.groupby('season'), ('mean', pairs)]:
        matched = group[group._merge.eq('both')]
        rows.append(dict(season=season, left_only_days=int(group._merge.eq('left_only').sum()),
                         right_only_days=int(group._merge.eq('right_only').sum()),
                         **difference_stats((matched.actual_irrigation_mm_left -
                                             matched.actual_irrigation_mm_right).abs())))
    return rows


def relative_range(values):
    values = np.asarray(values, dtype=float)
    if not values.size or not np.isfinite(values).all():
        return np.nan, 'missing'
    spread, denominator = np.ptp(values), abs(values.mean())
    if denominator <= NEAR_ZERO:
        return (0., 'near_zero_flat') if spread <= NEAR_ZERO else (np.nan, 'near_zero_nonflat')
    return spread / denominator, 'defined'


def convergence_windows(episodes, policy, trajectory, *, boundary=None):
    rows = []
    metrics = list(OUTCOMES.values())
    means = episodes.groupby('checkpoint_timestep', as_index=False)[metrics].mean().assign(season='mean')
    for season, group in pd.concat([episodes, means], ignore_index=True).groupby('season'):
        group = group.set_index('checkpoint_timestep').sort_index()
        for end in group.index[WINDOW - 1:]:
            steps = list(range(end - (WINDOW - 1) * INTERVAL, end + 1, INTERVAL))
            if not set(steps).issubset(group.index):
                continue
            values = {name: relative_range(group.loc[steps, col]) for name, col in OUTCOMES.items()}
            for name, transitions in [('policy', policy), ('trajectory', trajectory)]:
                moves = transitions[transitions.season.eq(season) &
                                    transitions.checkpoint_timestep.isin(steps[1:])]
                status = 'defined'
                if len(moves) != WINDOW - 1 or not np.isfinite(moves.mae_mm).all():
                    status = 'missing'
                elif name == 'trajectory' and moves[['left_only_days', 'right_only_days']].to_numpy().any():
                    status = 'unmatched_days'
                values[name] = moves.mae_mm.max(), status
            for metric, (value, status) in values.items():
                limit = LIMITS[metric]
                passes = value < limit if metric in ('policy', 'trajectory') else value <= limit
                rows.append(dict(season=season, criterion=metric, start_timestep=steps[0], end_timestep=end,
                                 crosses_resumption=boundary is not None and steps[0] <= boundary < end,
                                 value=value, tolerance=limit, status=status,
                                 passes=bool(passes and status in ('defined', 'near_zero_flat'))))
    return pd.DataFrame(rows)


def convergence_summary(windows):
    rows = []
    for (season, criterion), group in windows.groupby(['season', 'criterion']):
        group = group.sort_values('end_timestep')
        passed = group[group.passes]
        first = passed.iloc[0] if not passed.empty else None
        subsequent = group.iloc[0:0] if first is None else group[group.end_timestep.gt(first.end_timestep)]
        last_failure = group[~group.passes].end_timestep.max()
        sustained = group[group.end_timestep.gt(last_failure)] if pd.notna(last_failure) else group
        regressions = group.loc[group.passes.shift(fill_value=False) & ~group.passes, 'end_timestep']
        rows.append(dict(season=season, criterion=criterion,
                         first_pass_start=None if first is None else first.start_timestep,
                         first_pass_end=None if first is None else first.end_timestep,
                         subsequent_windows=len(subsequent),
                         persists_after_first=bool(len(subsequent) and subsequent.passes.all()),
                         regression_ends='|'.join(map(str, regressions)),
                         sustained_start=None if len(sustained) < 2 else sustained.start_timestep.iloc[0],
                         sustained_first_pass_end=None if len(sustained) < 2 else sustained.end_timestep.iloc[0],
                         final_end=group.end_timestep.iloc[-1], final_pass=bool(group.passes.iloc[-1]),
                         windows_passing=len(passed), final_passing_streak=len(sustained)))
    return pd.DataFrame(rows)
