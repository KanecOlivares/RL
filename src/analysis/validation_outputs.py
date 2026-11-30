"""Audit and analyze the Stage 3.6 validation archive without simulator execution."""
from datetime import datetime, timezone
import json
from time import perf_counter

import numpy as np
import pandas as pd

from scripts.validate_environment import POLICIES
from src.agents.metrics import DAILY_FIELDS
from src.analysis.checkpoints import read_json, write_json
from src.analysis.controlled import SEASONS, repo_path
from src.analysis.controlled_comparison import replay_policy_actions
from src.analysis.controlled_metrics import MATCHED_METRICS, METRICS, scored_episodes
from src.analysis.followup_tables import behavior_outputs, seed_statistics
from src.analysis.integrity import trajectory_checks
from src.analysis.learning import with_efficiency
from src.analysis.sensitivity import BEFORE
from src.analysis.statistics import differences, safe_ratio
from src.analysis.validation import (
    BUDGET, CONFIGURATIONS, SEASON, InvalidBiomassReference, digest, load_protocol,
    rank_configurations, retention_and_eligibility,
)
from src.environment.weather import ROOT

VALIDATION_METRICS = [*METRICS, 'zero_irrigation_decisions', 'zero_irrigation_fraction', 'biomass_retention_percent']
DEVELOPMENT_METRICS = ['total_irrigation_mm', 'final_biomass_t_ha', 'water_stress_days', 'total_drainage_mm',
                       'common_reference_return', 'total_precipitation_mm']
BENCHMARKS = ('moisture_threshold', 'fixed_schedule')
IDENTITY = ['experiment_id', 'training_seed']


def records(table):
    return json.loads(table.to_json(orient='records', double_precision=15))


def verify_hashes(files):
    return [name for name, expected in files.items()
            if not (ROOT / name).is_file() or digest(ROOT / name) != expected]


def read_rollout(result, policy, item, candidate, environment, reference, seed):
    directory = result / 'validation_rollouts' / item['directory']
    if set(item['sha256']) != {'manifest.json', 'episode_metrics.csv', 'daily_trajectories.csv'}:
        raise ValueError('Expected complete raw validation files')
    if any(digest(directory / file) != sha for file, sha in item['sha256'].items()):
        raise ValueError('Raw validation files differ from the evaluation ledger')
    manifest = read_json(directory / 'manifest.json')
    if (manifest['experiment_id'], manifest['season'], manifest['split'], manifest['mode'], manifest['seed'],
        manifest['environment']) != (policy, SEASON, 'validation', 'deterministic', seed, environment):
        raise ValueError('Validation rollout metadata differs from frozen protocol')
    daily = pd.read_csv(directory / 'daily_trajectories.csv')
    episode = pd.read_csv(directory / 'episode_metrics.csv')
    if (len(episode) != 1 or not episode.season.eq(SEASON).all() or
        episode.iloc[0].termination_reason != manifest['termination_reason'] or
        len(daily) != manifest['episode_days']):
        raise ValueError('Validation episode summary disagrees with rollout metadata')
    checks = trajectory_checks(daily, episode, dict(seed=seed, environment=environment), training=False,
                               split='validation', seasons=(SEASON,))
    if candidate:
        checkpoint = ROOT / candidate['checkpoint']
        checks['archived_policy_unchanged'] = (
            manifest['policy_sha256_before'] == manifest['policy_sha256_after'] == candidate['policy_sha256'] and
            digest(checkpoint) == candidate['checkpoint_sha256'])
        checks['checkpoint_identity'] = (manifest['checkpoint_timestep'] == BUDGET and
            repo_path(manifest['checkpoint']) == candidate['checkpoint'] and manifest['model_id'] == checkpoint.stem)
        checks['deterministic_action_replay'] = replay_policy_actions(
            {BUDGET: checkpoint}, daily.assign(checkpoint_timestep=BUDGET), deterministic=True)
    else:
        expected = [POLICIES[policy](obs, day) for day, obs in enumerate(daily[BEFORE].to_numpy(np.float32))]
        checks['unchanged_diagnostic_policy'] = bool(np.allclose(expected, daily.requested_irrigation_mm))
    checks = {key: bool(value) for key, value in checks.items()}
    if not all(checks.values()):
        return None, None, checks
    episode, daily = scored_episodes(episode, daily, ['episode_id'], environment, reference)
    zeros = daily.requested_irrigation_mm.eq(0)
    episode = with_efficiency(episode).assign(zero_irrigation_decisions=int(zeros.sum()),
        zero_irrigation_fraction=float(zeros.mean()), rollout_directory=repo_path(directory))
    checks.update(native_and_common_reference_rewards=True, raw_rollout_matches_saved_hashes=True)
    return episode, daily, checks


def collect_results(result, inputs, protocol):
    ledger = read_json(result / 'evaluation_ledger.json')
    candidates = {item['policy_id']: item for item in inputs['candidates']}
    if set(ledger) != set(candidates) | set(protocol['diagnostics']):
        raise ValueError('Validation ledger must contain exactly the frozen evaluation panel')
    episodes, trajectories, behaviors, audits = [], [], {}, {}
    reference = inputs['environment']
    for key, item in ledger.items():
        candidate = candidates.get(key)
        environment = reference if candidate is None else inputs['native_environments'][candidate['experiment_id']]
        seed = protocol['evaluation_seed']
        identity = dict(policy_id=key, experiment_id=key if candidate is None else candidate['experiment_id'],
                        training_seed=None if candidate is None else candidate['training_seed'],
                        checkpoint_timestep=None if candidate is None else BUDGET,
                        season=SEASON, evaluation_seed=seed)
        audit = dict(status=item['status'], passed=False)
        audits[key] = audit
        if item['status'] == 'complete':
            try:
                ep, days, checks = read_rollout(result, key, item, candidate, environment, reference, seed)
                audit.update(checks=checks, passed=all(checks.values()))
            except (ValueError, KeyError, OSError, RuntimeError) as error:
                audit['error'] = str(error)
        elif 'error' in item:
            audit['error'] = item['error']
        if not audit['passed']:
            episodes.append(pd.DataFrame([identity | {'valid_episode': False, **dict.fromkeys(
                set(VALIDATION_METRICS + ['episode_days']), np.nan)}]))
            continue
        episodes.append(ep.assign(**identity, valid_episode=True))
        trajectories.append(days.assign(**identity))
        tables = behavior_outputs(days.assign(checkpoint_timestep=BUDGET), reference['max_irrigation_mm'],
                                  reference['crop_parameters']['MaturityCD'])
        for name, frame in tables.items():
            behaviors.setdefault(name, []).append(frame.assign(**identity))
    return (pd.concat(episodes, ignore_index=True), pd.concat(trajectories, ignore_index=True)
            if trajectories else pd.DataFrame(columns=DAILY_FIELDS), {name: pd.concat(items, ignore_index=True)
            for name, items in behaviors.items()}, audits)


def against_heuristics(ppo, diagnostics):
    parts = []
    for key in BENCHMARKS:
        benchmark = diagnostics[diagnostics.experiment_id.eq(key)]
        if not benchmark.empty and not ppo.empty:
            reference = benchmark.drop(columns='training_seed').merge(
                ppo[['training_seed']].drop_duplicates(), how='cross')
            parts.append(differences(ppo, ['season', 'training_seed'], reference, MATCHED_METRICS, 'experiment_id'))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def compare_development(ppo, timing, development):
    archived = pd.read_csv(development / 'season_level_results.csv')
    archived = archived[archived.experiment_id.isin(CONFIGURATIONS)]
    keys = [*IDENTITY, 'checkpoint_timestep']
    actual = archived.groupby(keys).season.agg(set)
    if (len(actual) != 9 or not actual.map(lambda seasons: seasons == set(SEASONS)).all() or
        archived.duplicated([*keys, 'season']).any() or not archived.checkpoint_timestep.eq(BUDGET).all()):
        raise ValueError('Expected exactly three matched development seasons for each of nine policies')
    development_mean = archived.groupby(keys, as_index=False)[DEVELOPMENT_METRICS].mean().assign(season='train_mean')
    comparisons = []
    for baseline in [development_mean, *(group for _, group in archived.groupby('season'))]:
        comparisons.append(differences(ppo, keys, baseline, DEVELOPMENT_METRICS, 'season'))
    timing_comparison = pd.DataFrame()
    if timing is not None:
        original = pd.read_csv(development / 'irrigation_timing.csv')
        original = original[original.experiment_id.isin(CONFIGURATIONS) & original.checkpoint_timestep.eq(BUDGET)]
        timing_keys = [*keys, 'stage']
        means = original.groupby(timing_keys, as_index=False).irrigation_mean_mm.mean().assign(season='train_mean')
        timing_comparison = differences(timing[timing.training_seed.notna()], timing_keys, means,
                                        ['irrigation_mean_mm'], 'season')
    return pd.concat(comparisons, ignore_index=True), timing_comparison


def weather_by_season(daily, development):
    archived = pd.read_csv(development / 'evaluation_daily.csv', usecols=['season', 'date', 'checkpoint_timestep',
        'experiment_id', 'training_seed', 'precipitation_mm', 'reference_et_mm', 'obs_after_mean_temperature_scaled'])
    archived = archived[archived.checkpoint_timestep.eq(BUDGET) & archived.experiment_id.eq('Control') &
                        archived.training_seed.eq(42)]
    fields = ['season', 'date', 'precipitation_mm', 'reference_et_mm', 'obs_after_mean_temperature_scaled']
    sample = pd.concat([archived[fields], daily[fields]], ignore_index=True).drop_duplicates()
    if sample.duplicated(['season', 'date']).any():
        raise ValueError('Policies experienced different weather on identical dates')
    return sample.assign(mean_temperature_c=40 * sample.obs_after_mean_temperature_scaled,
                         rainy_day=sample.precipitation_mm.gt(0)).groupby('season', as_index=False).agg(
        first_date=('date', 'min'), last_date=('date', 'max'), days=('date', 'size'),
        precipitation_mm=('precipitation_mm', 'sum'), rainy_days=('rainy_day', 'sum'),
        reference_et_mm=('reference_et_mm', 'sum'), mean_temperature_c=('mean_temperature_c', 'mean'))


def selection_result(winners, inputs, protocol, results, ranking, decisions, selection_path):
    timestamp = datetime.now(timezone.utc).isoformat()
    if selection_path.exists():
        timestamp = read_json(selection_path)['selected_at_utc']
    frozen = dict(protocol_version=protocol['version'], protocol_sha256=inputs['protocol_sha256'],
        validation_season=SEASON, selected_at_utc=timestamp, git_commit=inputs['git_commit'],
        common_reference_reward=protocol['common_reference_reward'], selection_criteria=protocol,
        eligibility_results=records(ranking), tie_breaking=decisions,
        known_limitations=['One validation weather season', 'Three independent training seeds',
            'Simulated dry biomass', 'Depletion proxy is a simplified stress measure'])
    if len(winners) != 1:
        frozen.update(status='unresolved_tie' if len(winners) else 'no_eligible_configuration',
                      selected_configuration=None, tied_configurations=winners)
        return frozen
    winner, = winners
    members = [item for item in inputs['candidates'] if item['experiment_id'] == winner]
    policies = results[results.experiment_id.eq(winner)]
    threshold = results[results.experiment_id.eq(protocol['biomass_reference'])].iloc[0]
    frozen.update(status='selected', selected_configuration=winner, training_timesteps=BUDGET,
        training_seeds=protocol['training_seeds'], checkpoints=members,
        weather_dataset_sha256=inputs['environment']['weather_sha256'],
        environment_configuration_sha256=inputs['control_file_sha256']['configs/environment.yaml'],
        environment_control_sha256=inputs['control_file_sha256'],
        mean_validation_irrigation_mm=float(policies.total_irrigation_mm.mean()),
        individual_seed_validation_metrics=records(policies),
        mean_irrigation_difference_vs_threshold_mm=float(policies.total_irrigation_mm.mean() -
                                                        threshold.total_irrigation_mm),
        every_seed_saves_water_vs_threshold=bool(policies.total_irrigation_mm.lt(threshold.total_irrigation_mm).all()),
        mean_stress_difference_vs_threshold_days=float(policies.water_stress_days.mean() - threshold.water_stress_days),
        mean_drainage_difference_vs_threshold_mm=float(policies.total_drainage_mm.mean() - threshold.total_drainage_mm),
        rationale='Every seed met the biomass requirement. The configuration ranked first under the frozen rules.')
    return frozen


def analyze_validation(result, *, plots=True):
    started = perf_counter()
    inputs = read_json(result / 'frozen_inputs.json')
    protocol_path = result / 'selection_protocol.yaml'
    protocol = load_protocol(protocol_path)
    if digest(protocol_path) != inputs['protocol_sha256']:
        raise ValueError('Selection protocol differs from its pre-rollout fingerprint')
    archive = read_json(result / 'archived_file_sha256.json')
    protected = archive | inputs['control_file_sha256']
    changed = verify_hashes(protected)
    if changed:
        write_json(result / 'data_integrity.json', dict(passed=False, changed_protected_files=changed))
        raise ValueError('Archived experimental inputs changed since the protocol was frozen')
    episodes, daily, tables, audits = collect_results(result, inputs, protocol)
    execution = read_json(result / 'execution.json')
    selection_path = result / 'selected_configuration.json'
    common_start = None if daily.empty else bool(daily[daily.day.eq(1)][BEFORE].nunique(dropna=False).eq(1).all())
    if common_start is False:
        raise ValueError('Validation policies must begin at the same recorded initial observation')
    try:
        retention, eligibility = retention_and_eligibility(episodes, protocol)
    except InvalidBiomassReference as error:
        selection = dict(status='invalid_biomass_reference', selected_configuration=None, rationale=str(error),
                         protocol_sha256=inputs['protocol_sha256'], validation_season=SEASON,
                         selected_at_utc=read_json(selection_path)['selected_at_utc'] if selection_path.exists()
                         else datetime.now(timezone.utc).isoformat())
        retention, ranking = pd.DataFrame(), pd.DataFrame()
        episodes['biomass_retention_percent'] = np.nan
    else:
        ranking, decisions = rank_configurations(eligibility, protocol['irrigation_tie_absolute_tolerance_mm'])
        episodes = episodes.merge(retention[['policy_id', 'biomass_retention_percent']], on='policy_id',
                                  how='left', validate='one_to_one')
        winners = ranking.loc[ranking['rank'].eq(1), 'experiment_id'].tolist()
        selection = selection_result(winners, inputs, protocol, episodes, ranking, decisions, selection_path)
        tables['eligibility_results'] = eligibility

    valid = episodes[episodes.valid_episode]
    ppo = valid[valid.training_seed.notna()]
    diagnostics = valid[valid.training_seed.isna()]
    control = ppo[ppo.experiment_id.eq('Control')]
    matched = differences(ppo[ppo.experiment_id.ne('Control')], ['training_seed', 'season'], control,
                          MATCHED_METRICS, 'experiment_id')
    development = ROOT / inputs['development_comparison']
    dev, timing = compare_development(ppo, tables.get('irrigation_timing'), development)
    tables.update(validation_policy_results=episodes, validation_daily=daily,
        validation_configuration_statistics=seed_statistics(ppo, ['experiment_id'], VALIDATION_METRICS),
        biomass_retention=retention, matched_configuration_comparisons=matched,
        heuristic_comparisons=against_heuristics(ppo, diagnostics), development_validation_comparison=dev,
        development_validation_timing=timing, model_selection_ranking=ranking,
        weather_by_season=weather_by_season(daily, development))
    changed = verify_hashes(protected)
    integrity = dict(passed=not changed and all(item['passed'] for item in audits.values()),
        archived_files_checked=len(archive), archived_files_unchanged=not changed, changed_protected_files=changed,
        archived_policy_rollout_manifests_checked=inputs['archived_rollout_manifests_checked'],
        common_initial_observations=common_start, validation_season=SEASON, rollouts=audits)
    write_json(result / 'data_integrity.json', integrity)
    if changed:
        raise ValueError('Protected artifacts changed during validation analysis')
    if selection_path.exists() and read_json(selection_path) != selection:
        raise ValueError('Regeneration disagrees with the immutable selected configuration manifest')
    if not selection_path.exists():
        with selection_path.open('x') as stream:
            json.dump(selection, stream, indent=2, allow_nan=False)
            stream.write('\n')
    for name, table in tables.items():
        table.to_csv(result / f'{name}.csv', index=False)
    if plots and not valid.empty:
        from src.analysis.validation_plotting import plot_validation
        plot_validation(tables, result / 'plots', protocol)
    write_json(result / 'analysis_summary.json', dict(validation_season=SEASON, n_valid_ppo=len(ppo),
        n_valid_diagnostics=len(diagnostics), selection=selection['status'],
        selected_configuration=selection['selected_configuration'], checks_passed=integrity['passed'],
        eligible_configurations=ranking.loc[ranking.eligible, 'experiment_id'].tolist() if not ranking.empty else [],
        ranking=records(ranking), weather=records(tables['weather_by_season'])))
    write_json(result / 'manifest.json', dict(study_id=result.name, validation_season=SEASON,
        frozen_inputs=repo_path(result / 'frozen_inputs.json'), selection_protocol=repo_path(protocol_path),
        selection_protocol_sha256=inputs['protocol_sha256'], development_comparison=inputs['development_comparison'],
        selected_configuration_manifest=repo_path(selection_path), task_runtime=execution,
        analysis_wall_seconds=perf_counter() - started, plots=plots))
    return result
