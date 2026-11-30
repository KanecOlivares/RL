"""Audit an existing experiment and regenerate learning and behavior analyses."""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.analysis.behavior import behavior_inputs, behavior_tables, temporal_tables
from src.analysis.checkpoints import discover_checkpoints, load_evaluations, read_json, write_json
from src.analysis.integrity import PPO_FIELDS, audit
from src.analysis.learning import checkpoint_tables, diagnostic_comparison, training_tables, with_efficiency
from src.analysis.plotting import behavior_plots, evaluation_plots, learning_plots
from src.analysis.sensitivity import sensitivity

BASELINE_STEPS = [0, 20480, 51200, 81920, 102400]


def records(frame):
    return json.loads(frame.to_json(orient='records', double_precision=12))


def summary(manifest, tables, ppo, edges, integrity, diagnostic):
    aggregates = tables['checkpoint_aggregate']
    returns = aggregates[aggregates.metric == 'total_reward']
    steps = aggregates.checkpoint_timestep.unique()
    periods = tables['training_period_statistics']
    optimization = ppo[list(PPO_FIELDS)].agg(['min', 'max']).T
    optimization['first'] = ppo[list(PPO_FIELDS)].iloc[0]
    optimization['last'] = ppo[list(PPO_FIELDS)].iloc[-1]
    return {
        'run_id': manifest['run_id'], 'training_seed': manifest['seed'], 'training_seed_count': 1,
        'cross_seed_variability': None, 'integrity_passed': integrity['passed'],
        'training': {key: manifest.get(key) for key in (
            'actual_timesteps', 'optimization_cycles', 'training_wall_seconds', 'completed_episodes',
            'incomplete_episode', 'sampled_episodes_by_season', 'failures')},
        'training_period_edges': edges,
        'training_period_means': records(periods[periods.season.eq('all')][['period', 'metric', 'count', 'mean']]),
        'optimization_metrics': records(optimization.rename_axis('metric').reset_index()),
        'evaluation_episodes': integrity['evaluation_episodes'],
        'best_observed_mean_checkpoint_return': records(returns.nlargest(1, 'mean'))[0],
        'first_and_last_checkpoint_means': records(aggregates[
            aggregates.checkpoint_timestep.isin([min(steps), max(steps)])][
                ['checkpoint_timestep', 'metric', 'count', 'mean', 'std']]),
        'evaluation_terminations': records(tables['checkpoint_evaluation'].groupby(
            ['checkpoint_timestep', 'termination_reason']).size().rename('count').reset_index()),
        'season_matched_transitions': {
            key: int(tables['checkpoint_transitions'][key].sum()) for key in (
                'higher_return_lower_biomass', 'higher_return_more_drainage',
                'higher_return_more_stress_days')
        },
        'diagnostic_compatibility': diagnostic,
    }


def analyze(run, *, evaluation=None, window=50, grid_size=50, bins=10, plot_steps=None, skip_plots=False):
    run = Path(run)
    analysis = run / 'analysis'
    analysis.mkdir(exist_ok=True)
    manifest = read_json(run / 'manifest.json')
    try:
        daily = pd.read_csv(run / 'logs/daily_trajectories.csv')
        episodes = pd.read_csv(run / 'logs/episode_metrics.csv')
        ppo = pd.read_csv(run / 'logs/ppo_metrics.csv')
        batch, evaluated, evaluation_daily = load_evaluations(run, evaluation)
        integrity = audit(run, manifest, daily, episodes, ppo, evaluation_daily, evaluated)
    except (KeyError, OSError, TypeError, ValueError) as error:
        write_json(analysis / 'data_integrity.json', dict(passed=False, discrepancies=[str(error)]))
        raise
    integrity['evaluation_batch'] = batch.name
    write_json(analysis / 'data_integrity.json', integrity)
    if not integrity['passed']:
        raise ValueError(f"Data integrity checks failed: {', '.join(integrity['discrepancies'])}")

    daily, episodes, edges, tables = training_tables(daily, episodes, manifest, window)
    evaluated = with_efficiency(evaluated).assign(training_seed=manifest['seed'])
    tables.update(checkpoint_tables(evaluated))
    diagnostics, compatibility = diagnostic_comparison(manifest, evaluated)
    tables.update(diagnostics)
    environment = manifest['environment']
    maximum, maturity = environment['max_irrigation_mm'], environment['crop_parameters']['MaturityCD']
    train = behavior_inputs(daily, maximum, maturity)
    fixed = behavior_inputs(evaluation_daily, maximum, maturity)
    tables.update(behavior_tables(train, fixed, maximum, bins))
    temporal, tables['temporal_behavior'] = temporal_tables(fixed)
    tables['evaluation_daily_derived'] = temporal
    checkpoints = discover_checkpoints(run)
    refs, predictions, measures = sensitivity(checkpoints, daily, evaluation_daily, manifest, grid_size)
    tables.update(sensitivity_references=refs, policy_sensitivity=predictions, sensitivity_summary=measures)

    if plot_steps is None:
        steps = list(checkpoints)
        plot_steps = BASELINE_STEPS if set(BASELINE_STEPS) <= set(steps) else steps
    if not set(plot_steps) <= set(checkpoints):
        raise ValueError('Plot selection contains an unknown checkpoint timestep')
    for name, frame in tables.items():
        frame.to_csv(analysis / f'{name}.csv', index=False)
    write_json(analysis / 'analysis_summary.json',
               summary(manifest, tables, ppo, edges, integrity, compatibility) | {
                   'rolling_window': window, 'sensitivity_grid_size': grid_size,
                   'observation_bin_count': bins, 'plotted_checkpoints': plot_steps,
                   'evaluation_batch': batch.name,
               })
    if not skip_plots:
        name, plots = manifest['run_id'], run / 'plots'
        learning_plots(episodes, ppo, plots, name, window)
        evaluation_plots(evaluated, tables['checkpoint_aggregate'],
                         tables.get('diagnostic_baselines', pd.DataFrame()), plots, name)
        behavior_plots(train, fixed, temporal, tables, plot_steps, plots, name)
    return analysis


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--evaluation', type=Path, help='Use a specific completed evaluation batch')
    parser.add_argument('--rolling-window', type=int, default=50)
    parser.add_argument('--grid-size', type=int, default=50)
    parser.add_argument('--bins', type=int, default=10)
    parser.add_argument('--plot-checkpoints', type=int, nargs='+')
    parser.add_argument('--skip-plots', action='store_true')
    args = parser.parse_args()
    print(analyze(args.run, evaluation=args.evaluation, window=args.rolling_window, grid_size=args.grid_size,
                  bins=args.bins, plot_steps=args.plot_checkpoints, skip_plots=args.skip_plots))
