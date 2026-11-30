"""Build Stage 3.4b and 3.5 comparisons from the follow-up suite ledger."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from scripts.evaluate_checkpoints import evaluate_panel
from scripts.run_ppo_followup import one_thread, snapshot
from src.agents.metrics import OBSERVATIONS
from src.agents.ppo import new_directory
from src.analysis.checkpoints import discover_checkpoints, read_json, write_json
from src.analysis.controlled import SEASONS, STOCHASTIC_SEEDS, repo_path
from src.analysis.controlled_comparison import replay_policy_actions
from src.analysis.controlled_metrics import MATCHED_METRICS
from src.analysis.convergence import LIMITS, NEAR_ZERO, WINDOW
from src.analysis.followup import (
    BUDGET, EXTENDED, RESTART_NOTE, SENSITIVITY_ARCHIVE, TRAINING_SEEDS, checkpoint_comparisons,
    checkpoint_state, evaluated_inputs, load_sensitivity_archive, predict_panel,
)
from src.analysis.followup_tables import (
    OUTCOME_METRICS, REGRESSION_LIMIT, behavioral_pairs, behavior_outputs, collect, concatenate,
    diagnostic_selection, extended_outcomes, learning_tables, matched_outcomes, matched_seed_statistics,
    seed_outcomes, seed_statistics,
)
from src.analysis.integrity import policy_fingerprint, trajectory_checks
from src.analysis.learning import diagnostic_comparison
from src.analysis.sensitivity import BEFORE, sensitivity
from src.analysis.statistics import describe, differences
from src.environment.weather import ROOT

GROUPS = ['experiment_id', 'training_seed']


def diagnostic_batch(run, steps, output):
    batch = evaluate_panel(run, steps=steps, seeds=STOCHASTIC_SEEDS, deterministic=False, output=output)
    return repo_path(batch)


def diagnostic_tables(suite, tasks, reference, run_diagnostics):
    ledger_path = suite / 'stochastic_diagnostics.json'
    ledger = read_json(ledger_path) if ledger_path.exists() else {}
    missing = {key: task for key, task in tasks.items() if key not in ledger}
    if run_diagnostics and missing:
        # Spawned workers inherit thread limits before numerical libraries are initialized.
        from scripts.run_ppo_followup import limit_threads
        limit_threads()
        with ProcessPoolExecutor(max_workers=3, mp_context=get_context('spawn'), initializer=one_thread) as pool:
            futures = {pool.submit(diagnostic_batch, task['run'], task['selection']['checkpoints'],
                                   suite / 'stochastic_rollouts' / key): key
                       for key, task in missing.items()}
            for future in as_completed(futures):
                key = futures[future]
                try:
                    ledger[key] = dict(status='complete', evaluation=future.result())
                except Exception as error:
                    ledger[key] = dict(status='failed', error=str(error))
                write_json(ledger_path, ledger)
                print(f"Stochastic diagnostic {key}: {ledger[key]['status']}", flush=True)
    result = {}
    fields = ['common_reference_return', 'total_irrigation_mm', 'final_biomass_t_ha',
              'water_stress_days', 'total_drainage_mm']
    for key, task in tasks.items():
        record = ledger.get(key, {'status': 'not_run'})
        if record['status'] != 'complete':
            continue
        scores, daily = evaluated_inputs(task['run'], ROOT / record['evaluation'], reference,
                                        steps=task['selection']['checkpoints'], seeds=STOCHASTIC_SEEDS,
                                        mode='stochastic')
        manifest = read_json(task['run'] / 'manifest.json')
        for seed in STOCHASTIC_SEEDS:
            checks = trajectory_checks(daily[daily.evaluation_seed.eq(seed)], scores[scores.evaluation_seed.eq(seed)],
                manifest | {'seed': seed}, keys=('checkpoint_timestep', 'season'), training=False)
            if not all(checks.values()):
                raise ValueError(f'Stochastic trajectory audit failed for {key}, evaluation seed {seed}: {checks}')
        if not replay_policy_actions(discover_checkpoints(task['run']), daily, deterministic=False):
            raise ValueError(f'Stochastic replay did not match stored actions for {key}')
        keys = ['checkpoint_timestep', 'season']
        baseline = task['deterministic'][keys + fields].melt(keys, var_name='metric', value_name='deterministic')
        stats = describe(scores, keys, fields).merge(baseline, on=[*keys, 'metric'], validate='one_to_one')
        stats['stochastic_mean_minus_deterministic'] = stats['mean'] - stats.deterministic
        result[key] = dict(stochastic_evaluation=scores, stochastic_comparison=stats)
    return result, {key: task['selection'] | ledger.get(key, {'status': 'not_run'}) for key, task in tasks.items()}


def study_runs(ledger, originals, archive_output, reference, panel, sensitivity_archive):
    maturity = reference['crop_parameters']['MaturityCD']
    maximum = reference['max_irrigation_mm']
    archived_predictions = pd.read_csv(archive_output / 'checkpoint_policy_predictions.csv')
    refs, _, grids = load_sensitivity_archive(sensitivity_archive)
    curves = pd.read_csv(archive_output / 'policy_sensitivity.csv', dtype={'normalized_input': np.float32})
    convergence, reproducibility, tasks, initials = {}, {}, {}, []

    def process(key, seed, run, episodes, daily, predictions, responses, *, continuation, batch_status):
        boundary = BUDGET if continuation else None
        tables = convergence if continuation else reproducibility
        part = checkpoint_comparisons(episodes, daily, predictions, boundary=boundary)
        part.update(checkpoint_evaluation=episodes, checkpoint_policy_predictions=predictions,
                    policy_sensitivity=responses, evaluation_daily=daily)
        part.update(behavior_outputs(daily, maximum, maturity))
        collect(tables, part, experiment_id=key, training_seed=seed, continuation_completed=batch_status)
        if not continuation:
            _, weights = checkpoint_state(discover_checkpoints(run)[0])
            initials.append(dict(experiment_id=key, training_seed=seed, run_id=run.name,
                                 policy_sha256=policy_fingerprint(weights['policy'])))
        if seed != 42 or (continuation and batch_status):
            _, transitions = learning_tables(episodes.assign(experiment_id=key, training_seed=seed))
            selection = diagnostic_selection(transitions, continuation=continuation)
            if selection is not None:
                tasks[f'{key}_{seed}'] = dict(run=run, selection=selection, deterministic=episodes,
                                              experiment_id=key, training_seed=seed, continuation=continuation)

    for key, (run, batch) in originals.items():
        episodes, daily = evaluated_inputs(run, batch, reference)
        predictions = archived_predictions[archived_predictions.experiment_id.eq(key)]
        archived_curves = curves[curves.experiment_id.eq(key) & curves.run_id.eq(run.name)]
        archived_final = archived_curves[archived_curves.checkpoint_timestep.eq(BUDGET)]
        if len(archived_final) != len(refs) * len(OBSERVATIONS) * 50:
            raise ValueError(f'Archived final sensitivity grid is incomplete for {run.name}')
        process(key, 42, run, episodes, daily, predictions, archived_final,
                continuation=False, batch_status=False)
        job = ledger['jobs'][f'{key}_42']
        continuation = job['status'] == 'complete'
        if continuation:
            resumed, evaluated = ROOT / job['run'], ROOT / job['evaluation']
            more_episodes, more_daily = evaluated_inputs(resumed, evaluated, reference, steps=EXTENDED)
            inventory = discover_checkpoints(resumed)
            more_predictions = predict_panel(resumed, {step: inventory[step] for step in EXTENDED}, panel, maximum)
            manifest = read_json(resumed / 'manifest.json')
            _, new_curves, _ = sensitivity({step: inventory[step] for step in (153_600, 204_800)},
                None, None, manifest, references=refs, grids=grids)
            episodes = pd.concat([episodes, more_episodes], ignore_index=True)
            daily = pd.concat([daily, more_daily], ignore_index=True)
            predictions = pd.concat([predictions, more_predictions], ignore_index=True)
            archived_curves = pd.concat([archived_curves, new_curves], ignore_index=True)
            run = resumed
        process(key, 42, run, episodes, daily, predictions, archived_curves,
                continuation=True, batch_status=continuation)

    for job in ledger['jobs'].values():
        if job['kind'] != 'independent' or job['status'] != 'complete':
            continue
        key, seed = job['experiment_id'], job['training_seed']
        run, batch = ROOT / job['run'], ROOT / job['evaluation']
        episodes, daily = evaluated_inputs(run, batch, reference)
        inventory = discover_checkpoints(run)
        predictions = predict_panel(run, inventory, panel, maximum)
        manifest = read_json(run / 'manifest.json')
        _, responses, _ = sensitivity({BUDGET: inventory[BUDGET]}, None, None, manifest, references=refs, grids=grids)
        process(key, seed, run, episodes, daily, predictions, responses, continuation=False, batch_status=False)

    initials = pd.DataFrame(initials)
    hashes = initials.groupby('training_seed').policy_sha256.agg(set)
    if any(len(group) != 1 for group in hashes) or len(set().union(*hashes)) != len(hashes):
        raise ValueError('Initialization must match across configurations and differ across seeds')
    references = dict(reference_observations=panel, sensitivity_references=refs,
                      sensitivity_grids=pd.DataFrame([dict(observation=feature, normalized_input=float(value))
                                                      for feature, values in grids.items() for value in values]))
    return convergence, reproducibility, tasks, initials, references


def prepare_reproducibility(tables, control_manifest):
    episodes = tables['checkpoint_evaluation']
    final, seasons, progress = seed_outcomes(episodes)
    statistics = seed_statistics(final, ['experiment_id'], OUTCOME_METRICS)
    matched = matched_outcomes(seasons, MATCHED_METRICS)
    matched_seeds, matched_stats = matched_seed_statistics(matched)
    learning, transitions = learning_tables(episodes)
    learning = learning.merge(tables['convergence_summary'].query("criterion == 'performance'")[
        [*GROUPS, 'season', 'first_pass_end', 'sustained_first_pass_end', 'final_pass']],
        on=[*GROUPS, 'season'], validate='many_to_one')
    common = learning[learning.reward_basis.eq('common_reference_return')]
    matched_learning = matched_outcomes(common, [
        'max_drawdown', 'largest_adjacent_regression', 'final_return', 'drawdown_recovery_timestep',
        'steps_to_drawdown_recovery', 'first_pass_end', 'sustained_first_pass_end'])
    matched_learning_seeds, matched_learning_stats = matched_seed_statistics(
        matched_learning[matched_learning.season.ne('mean')])
    predicted = tables['checkpoint_policy_predictions']
    final_predictions = predicted[predicted.checkpoint_timestep.eq(BUDGET)]
    daily = tables['evaluation_daily']
    final_daily = daily[daily.checkpoint_timestep.eq(BUDGET)]
    pairs = behavioral_pairs(final_predictions, final_daily, tables['policy_sensitivity'])
    diagnostics, checks = diagnostic_comparison(control_manifest, episodes[episodes.experiment_id.eq('Control') &
                                                                         episodes.training_seed.eq(42)])
    if not checks['compatible']:
        raise ValueError('Archived Stage 1 diagnostic policies are incompatible')
    threshold = diagnostics['diagnostic_baselines'].query("policy == 'moisture_threshold'")[
        ['season', 'total_irrigation_mm', 'final_biomass_t_ha']]
    threshold = threshold.merge(seasons[['training_seed']].drop_duplicates(), how='cross')
    by_threshold = differences(seasons, ['training_seed', 'season'],
                               threshold.assign(experiment_id='moisture_threshold'),
                               ['total_irrigation_mm', 'final_biomass_t_ha'], 'experiment_id')
    tables.update(seed_level_results=final, season_level_results=seasons, seed_learning_curves=progress,
        cross_seed_statistics=statistics,
        cross_seed_season_statistics=seed_statistics(seasons, ['experiment_id', 'season'], OUTCOME_METRICS),
        checkpoint_seed_statistics=seed_statistics(progress, ['experiment_id', 'checkpoint_timestep'], OUTCOME_METRICS),
        matched_configuration_differences=matched, matched_seed_differences=matched_seeds,
        matched_seed_statistics=matched_stats, learning_stability=learning, learning_transitions=transitions,
        matched_learning_stability=matched_learning, matched_learning_seed_differences=matched_learning_seeds,
        matched_learning_seed_statistics=matched_learning_stats, matched_threshold_outcomes=by_threshold,
        heuristic_baselines=diagnostics['diagnostic_baselines'], cross_seed_policy_predictions=final_predictions,
        **pairs)


def records(table):
    """Serialize pandas missing values as JSON null."""
    return json.loads(table.to_json(orient='records', double_precision=12))


def analyze(suite, *, output, sensitivity_archive, plots=True, run_diagnostics=False):
    start = perf_counter()
    torch.set_num_threads(1)
    ledger = read_json(suite / 'suite.json')
    if 'source_files_unchanged' not in ledger or not ledger['source_files_unchanged']:
        raise ValueError('Expected a completed suite with preserved source files')
    originals = {key: (ROOT / item['run'], ROOT / item['evaluation']) for key, item in ledger['originals'].items()}
    original_snapshot = read_json(suite / 'original_file_sha256.json')
    if snapshot(run for run, _ in originals.values()) != original_snapshot:
        raise ValueError('Archived source files differ from the suite snapshot')
    paths = [ROOT / job['run'] for job in ledger['jobs'].values() if job['status'] == 'complete']
    for job in ledger['jobs'].values():
        if job['status'] == 'complete' and not read_json(ROOT / job['audit'])['passed']:
            raise ValueError(f"Run did not pass data integrity checks: {job['run']}")
    before = snapshot(paths)
    panel_path = ROOT / ledger['reference_observations']
    if sha256(panel_path.read_bytes()).hexdigest() != ledger['reference_observations_sha256']:
        raise ValueError('Frozen observation panel differs from the suite snapshot')
    panel = pd.read_csv(panel_path)
    control = read_json(originals['Control'][0] / 'manifest.json')
    reference = control['environment']
    convergence, reproducibility, tasks, initials, references = study_runs(
        ledger, originals, ROOT / ledger['archive_analysis'], reference, panel, sensitivity_archive)
    diagnostics, selections = diagnostic_tables(suite, tasks, reference, run_diagnostics)
    for key, tables in diagnostics.items():
        task = tasks[key]
        target = convergence if task['continuation'] else reproducibility
        collect(target, tables, experiment_id=task['experiment_id'], training_seed=task['training_seed'])
    convergence = {name: concatenate(parts) for name, parts in convergence.items()} | references
    reproducibility = {name: concatenate(parts) for name, parts in reproducibility.items()} | references
    initial = pd.concat([tables['evaluation_daily'].query('day == 1') for tables in (convergence, reproducibility)])
    if not initial.groupby('season')[BEFORE].nunique(dropna=False).eq(1).all().all():
        raise ValueError('Initial fixed-evaluation states differ within a training season')
    curves = convergence['checkpoint_evaluation']
    convergence['learning_stability'], convergence['learning_transitions'] = learning_tables(curves)
    convergence['extended_training_comparison'], convergence['extended_training_differences'] = extended_outcomes(curves)
    prepare_reproducibility(reproducibility, control)
    reproducibility['initial_policy_fingerprints'] = initials
    if snapshot(paths) != before or snapshot(run for run, _ in originals.values()) != original_snapshot:
        raise ValueError('Raw experiment files changed during analysis')

    results = []
    for prefix, tables, is_continuation in [('stage_3_4b', convergence, True), ('stage_3_5', reproducibility, False)]:
        result = new_directory(output, prefix)
        results.append(result)
        for name, table in tables.items():
            table.to_csv(result / f'{name}.csv', index=False)
        stage_diagnostics = {key: row for key, row in selections.items() if tasks[key]['continuation'] == is_continuation}
        summary = dict(
            successful_jobs=[key for key, job in ledger['jobs'].items() if job['status'] == 'complete' and
                             (job['kind'] == 'continuation') == is_continuation],
            failed_jobs={key: job for key, job in ledger['jobs'].items() if job['status'] != 'complete' and
                         (job['kind'] == 'continuation') == is_continuation},
            deterministic_evaluation_rows=len(tables['checkpoint_evaluation']),
            diagnostic_selection_rule=f'Worst adjacent common-return loss of at least {REGRESSION_LIMIT:g} in any '
                                      'training season or their mean per new run, plus available neighbors.',
            stochastic_evaluation_seeds=STOCHASTIC_SEEDS, stochastic_diagnostics=stage_diagnostics,
            archived_files_unchanged=len(original_snapshot), new_raw_files_unchanged=len(before),
            training_seasons=SEASONS, matched_initial_evaluation_states=True,
        )
        if is_continuation:
            aggregate = tables['convergence_summary'].query("season == 'mean'")
            summary.update(resumption_boundary=BUDGET, continuation_caveat=RESTART_NOTE,
                           window_checkpoints=WINDOW, tolerances=LIMITS, near_zero_tolerance=NEAR_ZERO,
                           aggregate_stability=records(aggregate), representative_outcomes=records(
                               tables['extended_training_comparison'].query("season == 'mean'")))
        else:
            common = tables['learning_stability'].query("season == 'mean' and reward_basis == 'common_reference_return'")
            summary.update(primary_budget=BUDGET, expected_training_seeds=TRAINING_SEEDS,
                           observed_training_seeds={key: sorted(map(int, group.training_seed.unique()))
                               for key, group in initials.groupby('experiment_id')},
                           independent_initialization_verified=True,
                           final_seed_results=records(tables['seed_level_results']),
                           seed_learning_stability=records(common))
        write_json(result / ('analysis_summary.json' if is_continuation else 'reproducibility_summary.json'), summary)
        if plots:
            from src.analysis.followup_plotting import plot_convergence, plot_reproducibility
            (plot_convergence if is_continuation else plot_reproducibility)(tables, result / 'plots')
        write_json(result / 'manifest.json', dict(comparison_id=result.name, suite=repo_path(suite),
            sensitivity_archive=repo_path(sensitivity_archive), frozen_panel=repo_path(panel_path),
            frozen_panel_sha256=ledger['reference_observations_sha256'], source_runs=ledger['originals'],
            source_archive_analysis=ledger['archive_analysis'], reference_reward=reference['reward'],
            plots=plots, elapsed_analysis_seconds=perf_counter() - start))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/comparisons')
    parser.add_argument('--sensitivity-archive', type=Path, default=SENSITIVITY_ARCHIVE)
    parser.add_argument('--run-diagnostics', action='store_true')
    parser.add_argument('--skip-plots', action='store_true')
    args = parser.parse_args()
    for comparison in analyze(args.suite, output=args.output, sensitivity_archive=args.sensitivity_archive,
                              plots=not args.skip_plots, run_diagnostics=args.run_diagnostics):
        print(comparison)
