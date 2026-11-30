"""Assemble reusable Stage 3.4 tables from archived run and evaluation inputs."""
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.utils import set_random_seed

from src.agents.ppo import new_directory
from src.analysis.behavior import behavior_inputs, behavior_tables, temporal_tables
from src.analysis.checkpoints import discover_checkpoints, load_evaluation_panel, load_evaluations, read_json, write_json
from src.analysis.controlled import (
    EXPERIMENT_IDS, SENSITIVITY_STEPS, STEPS, STOCHASTIC_SEEDS, STOCHASTIC_STEPS, VARIANTS, repo_path, verify_run,
)
from src.analysis.controlled_metrics import (
    METRICS, matched_comparison, scored_episodes, stability, stochastic_comparison, water_tradeoffs,
)
from src.analysis.integrity import audit, policy_fingerprint, trajectory_checks
from src.analysis.learning import diagnostic_comparison, training_tables, with_efficiency
from src.analysis.sensitivity import BEFORE, sensitivity, sensitivity_grids
from src.analysis.statistics import describe
from src.environment.weather import ROOT

ACTION_FLAGS = ['clipped', 'lower_saturation', 'upper_saturation', 'zero_irrigation', 'maximum_irrigation']


def suite_inputs(suite):
    archive = Path(suite) / 'suite.json'
    ledger = read_json(archive)
    control = (ROOT / ledger['control'], ROOT / ledger['control_evaluation'])
    if all((path / 'manifest.json').is_file() for path in control):
        runs, missing = {'Control': control}, {}
    else:
        runs, missing = {}, {'Control': {'status': 'missing', 'run': ledger['control'],
                                         'evaluation': ledger['control_evaluation']}}
    for name in VARIANTS:
        record = ledger['variants'].get(name, {'status': 'missing'})
        if record['status'] == 'complete' and all(
            record.get(key) and (ROOT / record[key] / 'manifest.json').is_file() for key in ('run', 'evaluation')
        ):
            runs[name] = (ROOT / record['run'], ROOT / record['evaluation'])
        else:
            missing[name] = record
    stochastic = ledger['stochastic']
    if (stochastic['status'] != 'complete' or not stochastic.get('evaluation') or
        not (ROOT / stochastic['evaluation'] / 'manifest.json').is_file()):
        missing['baseline_stochastic'] = stochastic
    return ledger, runs, missing


def raw_hashes(runs, stochastic):
    sources = {file for run, batch in runs.values() for file in (
        run / 'manifest.json', run / 'config.yaml',
        *(p for directory in (run / 'logs', run / 'checkpoints', batch) for p in directory.rglob('*') if p.is_file()),
    )}
    sources.update(path for path in stochastic.rglob('*') if path.is_file())
    result = {}
    for file in sorted(sources):
        with file.open('rb') as stream:
            result[repo_path(file)] = file_digest(stream, 'sha256').hexdigest()
    return result


def replay_policy_actions(checkpoints, days, *, deterministic):
    """Verify recorded actions against fixed checkpoints on recorded observations."""
    for step, frame in days.groupby('checkpoint_timestep', sort=False):
        model = PPO.load(checkpoints[step], device='cpu')
        if deterministic:
            actions, _ = model.predict(frame[BEFORE].to_numpy(dtype=np.float32), deterministic=True)
            if not np.allclose(actions.ravel(), frame.executed_action, rtol=1e-5, atol=3e-6):
                return False
            continue
        for (season, seed), group in frame.groupby(['season', 'evaluation_seed'], sort=False):
            set_random_seed(int(seed))
            observations = group[BEFORE].to_numpy(dtype=np.float32)
            predictions = [model.predict(obs, deterministic=False)[0][0] for obs in observations]
            if not np.allclose(predictions, group.executed_action, rtol=1e-5, atol=3e-6):
                return False
    return True


def load_verified_inputs(run, batch, control, experiment_id, initial_policy):
    manifest, protocol = verify_run(run, control, experiment_id)
    daily = pd.read_csv(run / 'logs/daily_trajectories.csv')
    episodes = pd.read_csv(run / 'logs/episode_metrics.csv')
    ppo = pd.read_csv(run / 'logs/ppo_metrics.csv')
    _, evaluated, fixed = load_evaluations(run, batch)
    checkpoints = discover_checkpoints(run)
    integrity = audit(run, manifest, daily, episodes, ppo, fixed, evaluated,
                      unique_policies=True, initial_policy=initial_policy)
    integrity['checks'].update({f'protocol_{key}': valid for key, valid in protocol.items()})
    integrity['checks']['deterministic_actions_match_frozen_policy'] = replay_policy_actions(
        checkpoints, fixed, deterministic=True)
    return manifest, daily, episodes, ppo, evaluated, fixed, checkpoints, integrity


def stochastic_outputs(run, batch, manifest, deterministic, reference):
    _, episodes, daily = load_evaluation_panel(run, batch, steps=STOCHASTIC_STEPS,
                                               seeds=STOCHASTIC_SEEDS, mode='stochastic')
    checks = {}
    for seed in STOCHASTIC_SEEDS:
        audits = trajectory_checks(daily[daily.evaluation_seed.eq(seed)],
                                  episodes[episodes.evaluation_seed.eq(seed)], manifest | {'seed': seed},
                                  keys=('checkpoint_timestep', 'season'), training=False)
        checks.update({f'seed_{seed}_{name}': valid for name, valid in audits.items()})
    checks['seeded_actions_match_frozen_policy'] = replay_policy_actions(
        discover_checkpoints(run), daily, deterministic=False)
    keys = ['checkpoint_timestep', 'season', 'evaluation_seed']
    scores, _ = scored_episodes(episodes, daily, keys, manifest['environment'], reference)
    checks['reference_return_reconciles'] = True
    maximum = reference['max_irrigation_mm']
    maturity = reference['crop_parameters']['MaturityCD']
    actions = behavior_inputs(daily, maximum, maturity)
    fields = ['executed_action', 'actual_irrigation_mm', *ACTION_FLAGS]
    groups = ['mode', 'checkpoint_timestep', 'season']
    return {
        'stochastic_diagnostics': stochastic_comparison(scores, deterministic),
        'stochastic_evaluation': with_efficiency(scores),
        'stochastic_action_statistics': describe(actions.assign(mode='stochastic'), groups, fields),
    }, {name: bool(passed) for name, passed in checks.items()}


def final_summary(experiment_id, manifest, evaluated, ppo, train):
    _, section, variable, value = VARIANTS.get(experiment_id, ('control', None, None, None))
    stats = {}
    final = evaluated[evaluated.checkpoint_timestep.eq(STEPS[-1])]
    for metric in METRICS:
        stats[f'final_mean_{metric}'] = final[metric].mean()
        stats[f'final_season_sd_{metric}'] = final[metric].std()
    return dict(experiment_id=experiment_id, experiment_name=manifest['experiment_name'], run_id=manifest['run_id'],
                independent_variable=f'{section}.{variable}' if section else None, experimental_value=value,
                training_seed=manifest['seed'], actual_timesteps=manifest['actual_timesteps'],
                training_wall_seconds=manifest['training_wall_seconds'],
                completed_episodes=manifest['completed_episodes'], optimization_cycles=manifest['optimization_cycles'],
                incomplete_episodes=int(manifest['incomplete_episode'] is not None), evaluation_episodes=len(evaluated),
                final_action_distribution_sd=ppo['train/std'].iloc[-1],
                final_period_raw_clipping=train.loc[train.period.eq(5), 'clipped'].mean(), **stats)


def experiment_outputs(inputs, experiment_id, reference, references, grids, raw_bounds):
    manifest, daily, episodes, ppo, evaluated, fixed, checkpoints, _ = inputs
    native = manifest['environment']
    keys = ['checkpoint_timestep', 'season']
    training_scores, _ = scored_episodes(episodes, daily, ['episode_id'], native, reference)
    evaluation_scores, fixed = scored_episodes(evaluated, fixed, keys, native, reference)
    evaluated = with_efficiency(evaluation_scores).assign(training_seed=manifest['seed'])
    daily, training, _, tables = training_tables(daily, training_scores, manifest, window=50)
    training['reference_return_rolling_mean'] = training.common_reference_return.rolling(50).mean()
    training['reference_return_rolling_sd'] = training.common_reference_return.rolling(50).std()
    tables['training_episodes'] = training
    tables['training_period_statistics'] = pd.concat([
        tables['training_period_statistics'],
        describe(training.assign(season='all'), ['period', 'season'], ['common_reference_return']),
        describe(training, ['period', 'season'], ['common_reference_return']),
    ], ignore_index=True)
    maximum, maturity = native['max_irrigation_mm'], native['crop_parameters']['MaturityCD']
    train = behavior_inputs(daily, maximum, maturity)
    fixed = behavior_inputs(fixed, maximum, maturity)
    tables.update(behavior_tables(train, fixed, maximum, raw_bounds=raw_bounds))
    temporal, timing = temporal_tables(fixed)
    temporal['cumulative_common_reference_return'] = temporal.groupby(keys).common_reference_return.cumsum()
    _, predictions, measures = sensitivity(
        {step: checkpoints[step] for step in SENSITIVITY_STEPS}, daily, fixed, manifest,
        references=references, grids=grids)
    tables.update(checkpoint_evaluation=evaluated, ppo_metrics=ppo.assign(entropy=-ppo['train/entropy_loss']),
                  temporal_behavior=timing, evaluation_daily=temporal,
                  policy_sensitivity=predictions, sensitivity_summary=measures)
    return {name: table.assign(experiment_id=experiment_id) for name, table in tables.items()}, (
        final_summary(experiment_id, manifest, evaluated, ppo, train))


def compare_suite(suite, output, *, threshold=.99, plots=True):
    suite = Path(suite).resolve()
    ledger, runs, missing = suite_inputs(suite)
    result = new_directory(output, 'stage_3_4')
    integrity_path = result / 'data_integrity.json'
    verification = {'passed': False, 'missing_or_incomplete': missing, 'experiments': {}}
    if missing:
        write_json(integrity_path, verification)
        raise ValueError(f'Incomplete Stage 3.4 inputs in {suite}: {", ".join(missing)}')

    started = perf_counter()
    stochastic = ROOT / ledger['stochastic']['evaluation']
    original = raw_hashes(runs, stochastic)
    control, _ = runs['Control']
    control_manifest = read_json(control / 'manifest.json')
    reference = control_manifest['environment']
    _, control_weights, _ = load_from_zip_file(discover_checkpoints(control)[0], device='cpu')
    fingerprint = policy_fingerprint(control_weights['policy'])
    references = pd.read_csv(control / 'analysis/sensitivity_references.csv')
    archived_grids = pd.read_csv(control / 'analysis/policy_sensitivity.csv', usecols=[
        'checkpoint_timestep', 'reference_id', 'observation', 'normalized_input'])
    first_grid = archived_grids[archived_grids.checkpoint_timestep.eq(0) &
                                archived_grids.reference_id.eq(references.reference_id.iloc[0])]
    grids = {feature: group.normalized_input.to_numpy(np.float32)
             for feature, group in first_grid.groupby('observation', sort=False)}
    if len(grids) != len(BEFORE) or not all(len(values) == 50 for values in grids.values()):
        raise ValueError('Archived baseline sensitivity grids must have six sets of 50 inputs')
    ranges = [pd.read_csv(run / 'logs/daily_trajectories.csv', usecols=['raw_action']).raw_action.agg(['min', 'max'])
              for run, _ in runs.values()]
    raw_bounds = (min(-1, *(row['min'] for row in ranges)), max(1, *(row['max'] for row in ranges)))
    summaries, per_run = [], []
    for experiment_id, (run, batch) in runs.items():
        try:
            inputs = load_verified_inputs(run, batch, control, experiment_id, fingerprint)
            report = inputs[-1]
            verification['experiments'][experiment_id] = report
            if experiment_id == 'Control':
                original_grids = sensitivity_grids(inputs[1], 50)
                report['checks']['archived_sensitivity_grids'] = all(
                    np.array_equal(values, original_grids[feature]) for feature, values in grids.items())
            if all(report['checks'].values()):
                outputs, summary = experiment_outputs(inputs, experiment_id, reference, references, grids, raw_bounds)
                report['checks']['native_and_reference_return_reconciliation'] = True
                per_run.append(outputs)
                summaries.append(summary)
            report['discrepancies'] = [key for key, value in report['checks'].items() if not value]
            report['passed'] = not report['discrepancies']
        except (ValueError, KeyError, OSError, RuntimeError) as error:
            verification['experiments'].setdefault(experiment_id, {}).update(passed=False, error=str(error))
        print(f"{experiment_id} analysis: {verification['experiments'][experiment_id]['passed']}", flush=True)
    if len(summaries) != len(EXPERIMENT_IDS):
        write_json(integrity_path, verification)
        raise ValueError(f'Run audits failed. See {integrity_path}')

    # All tables share the same schema across configurations.
    tables = {}
    for name in per_run[0]:
        pieces = [item[name] for item in per_run]
        if name == 'action_statistics':
            # Include an explicitly undefined clipping row for deterministic rollouts.
            tables['behavior_comparisons'] = pd.concat(pieces, ignore_index=True)
        else:
            tables[name] = pd.concat(pieces, ignore_index=True)
    evaluated = tables['checkpoint_evaluation']
    deterministic = evaluated[evaluated.experiment_id.eq('Control')]
    diagnostics, compatibility = diagnostic_comparison(control_manifest, deterministic)
    if not compatibility['compatible']:
        verification['heuristic_compatibility'] = compatibility
        write_json(integrity_path, verification)
        raise ValueError(f'Archived diagnostic policies are incompatible. See {integrity_path}')
    heuristic = diagnostics['diagnostic_baselines'].rename(columns={'policy': 'experiment_id'})
    heuristic['common_reference_return'] = heuristic.total_reward
    final = evaluated[evaluated.checkpoint_timestep.eq(STEPS[-1])]
    baseline_final = final[final.experiment_id.eq('Control')]
    # Keep the Control-to-heuristic rows to contextualize variant gains.
    matched = [matched_comparison(final[final.experiment_id.ne('Control')], baseline_final, keys=['season'])]
    for policy in ('moisture_threshold', 'fixed_schedule'):
        matched.append(matched_comparison(final, heuristic[heuristic.experiment_id.eq(policy)], keys=['season']))
    tables.update(experiment_summary=pd.DataFrame(summaries), heuristic_baselines=heuristic,
                  season_matched_comparisons=pd.concat(matched, ignore_index=True),
                  checkpoint_comparisons=matched_comparison(evaluated[evaluated.experiment_id.ne('Control')],
                                                            deterministic, keys=['checkpoint_timestep', 'season']),
                  checkpoint_aggregate=describe(evaluated, ['experiment_id', 'checkpoint_timestep'], METRICS),
                  reward_tradeoffs=water_tradeoffs(final, heuristic, threshold),
                  sensitivity_references=references)
    tables['learning_stability'], tables['checkpoint_transitions'] = stability(evaluated)
    diagnostic_tables, stochastic_checks = stochastic_outputs(control, stochastic, control_manifest,
                                                               deterministic, reference)
    tables.update(diagnostic_tables)
    stochastic_actions = tables['stochastic_action_statistics']
    det_actions = tables['behavior_comparisons']
    det_actions = det_actions[det_actions.experiment_id.eq('Control') & det_actions.source.eq('evaluation') &
                              det_actions.checkpoint_timestep.isin(STOCHASTIC_STEPS) & det_actions.season.notna()]
    shared_fields = ['executed_action', 'actual_irrigation_mm', *ACTION_FLAGS]
    det_actions = det_actions[det_actions.metric.isin(shared_fields)].assign(mode='deterministic')
    tables['stochastic_action_statistics'] = pd.concat(
        [stochastic_actions, det_actions[stochastic_actions.columns]], ignore_index=True)
    preservation = original == raw_hashes(runs, stochastic)
    verification.update(raw_files_unchanged=preservation, raw_files_checked=len(original),
                        heuristic_compatibility=compatibility, stochastic_checks=stochastic_checks,
                        passed=preservation and all(stochastic_checks.values()))
    write_json(integrity_path, verification)
    if not verification['passed']:
        raise ValueError(f'Stochastic or preservation checks failed. See {integrity_path}')
    for name, table in tables.items():
        table.to_csv(result / f'{name}.csv', index=False)
    summary_columns = ['experiment_id', 'final_mean_total_reward', 'final_mean_common_reference_return',
                       'final_mean_total_irrigation_mm', 'final_mean_final_biomass_t_ha']
    summary_rows = tables['experiment_summary'][summary_columns].to_dict('records')
    write_json(result / 'analysis_summary.json', {
        'training_seeds': [42], 'cross_seed_variability': None, 'new_training_runs': len(VARIANTS),
        'deterministic_episodes_new': int(len(evaluated) - len(deterministic)),
        'deterministic_episodes_reused': len(deterministic), 'stochastic_episodes': len(tables['stochastic_evaluation']),
        'biomass_screening_fraction': threshold, 'final_configuration_means': summary_rows,
    })
    if plots:
        from src.analysis.controlled_plotting import plot_comparison
        plot_comparison(tables, result / 'plots')
    write_json(result / 'manifest.json', {
        'suite': repo_path(suite), 'suite_id': ledger['suite_id'], 'comparison_id': result.name,
        'runs': {name: {'run': repo_path(path), 'evaluation': repo_path(batch)}
                 for name, (path, batch) in runs.items()},
        'baseline_stochastic_evaluation': repo_path(stochastic),
        'common_reference_reward': reference['reward'], 'analysis_wall_seconds': perf_counter() - started,
        'plots': plots, 'biomass_screening_fraction': threshold,
    })
    return result
