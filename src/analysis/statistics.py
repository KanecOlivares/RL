"""Descriptive statistics with explicit denominators and replication units."""
import numpy as np
import pandas as pd

DESCRIPTORS = ('count', 'mean', 'median', 'std', 'min', 'q1', 'q3', 'max')


def safe_ratio(numerator, denominator):
    """Return NaN for undefined ratios, including zero irrigation."""
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan),
                     where=np.isfinite(denominator) & (denominator != 0))


def periods(timesteps, start, end, count=5):
    if type(count) is not int or count < 1 or end - start < count:
        raise ValueError('Need positive, nonempty training periods')
    edges = start + np.arange(count + 1, dtype=np.int64) * (end - start) // count
    result = pd.cut(timesteps, edges, labels=range(1, count + 1), right=True)
    return result, edges.tolist()


def describe(frame, groups, metrics):
    long = frame.melt(id_vars=groups, value_vars=metrics, var_name='metric', value_name='_measurement')
    long['_measurement'] = pd.to_numeric(long['_measurement']).astype(float)
    grouped = long.groupby([*groups, 'metric'], observed=True, dropna=False)['_measurement']
    result = grouped.agg(['count', 'mean', 'median', 'std', 'min', 'max'])
    result['q1'] = grouped.quantile(.25)
    result['q3'] = grouped.quantile(.75)
    return result[list(DESCRIPTORS)].reset_index()


def rolling(series, window):
    if window < 1:
        raise ValueError('Rolling window must be positive')
    grouped = series.rolling(window, min_periods=window)
    return pd.DataFrame({'rolling_mean': grouped.mean(), 'rolling_std': grouped.std()})


def correlation(x, y):
    x, y = np.asarray(x), np.asarray(y)
    keep = np.isfinite(x) & np.isfinite(y)
    x = pd.Series(x[keep], dtype=float)
    y = pd.Series(y[keep], dtype=float)
    if len(x) < 2:
        return dict(count=len(x), pearson=np.nan, spearman=np.nan, status='insufficient_pairs')
    if x.nunique() < 2 or y.nunique() < 2:
        return dict(count=len(x), pearson=np.nan, spearman=np.nan, status='constant_input')
    return dict(count=len(x), pearson=x.corr(y), spearman=x.rank().corr(y.rank()), status='defined')


def differences(frame, identity, reference, metrics, value_column):
    """Compare matched rows. Percent changes use strictly positive references."""
    merged = frame.merge(reference, on=identity, suffixes=('', '_reference'), validate='many_to_one')
    columns = [*identity, value_column, f'{value_column}_reference']
    rows = []
    for metric in metrics:
        result = merged[columns].copy()
        result['metric'] = metric
        result['value'] = merged[metric]
        result['reference'] = merged[f'{metric}_reference']
        result['absolute_change'] = result.value - result.reference
        result['percentage_change'] = 100 * safe_ratio(
            result.absolute_change, result.reference.where(result.reference > 0))
        rows.append(result)
    return pd.concat(rows, ignore_index=True)


def aggregate_experiments(episodes, metrics):
    """Report weather variability per run and seed variability per configuration.

    Use matching season sets and one run per configuration and training seed.
    """
    identity = ['configuration', 'run_id', 'training_seed', 'checkpoint_timestep', 'season']
    if episodes[identity].isna().any().any() or episodes.duplicated(identity).any():
        raise ValueError('Expected unique checkpoint-season observations per experiment')
    groups = identity[:4]
    by_season = describe(episodes, groups, metrics)
    # Form separate complete-season panels for each metric.
    rows = []
    for metric in metrics:
        available = episodes.dropna(subset=[metric])
        panel = available.groupby(groups, as_index=False).agg(
            value=(metric, 'mean'), season_panel=('season', lambda values: '|'.join(sorted(values))))
        if panel.duplicated(['configuration', 'training_seed', 'checkpoint_timestep']).any():
            raise ValueError('Expected one experiment per configuration and training seed')
        across = describe(panel, ['configuration', 'checkpoint_timestep', 'season_panel'], ['value'])
        rows.append(across.assign(metric=metric))
    by_seed = pd.concat(rows, ignore_index=True).rename(columns={'count': 'training_seed_count',
                                                                'std': 'training_seed_std'})
    return by_season, by_seed
