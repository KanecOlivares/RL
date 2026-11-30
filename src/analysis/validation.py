"""Stage 3.6 source verification, seed-level eligibility and ranking."""
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.agents.ppo import load_config
from src.analysis.checkpoints import assert_current_environment, discover_checkpoints, read_json
from src.analysis.controlled import SEASONS, repo_path, verify_run
from src.analysis.followup import BUDGET, TRAINING_SEEDS, checkpoint_state, verify_followup
from src.analysis.integrity import policy_fingerprint
from src.environment import IrrigationEnv
from src.environment.weather import ROOT, SPLITS

SEASON = '2024-2025'
PROTOCOL = ROOT / 'configs/experiments/stage_3_6_validation.yaml'
DEVELOPMENT = ROOT / 'results/comparisons/stage_3_5_20261130T031014Z_417ttv9h'
REGISTRY = ROOT / 'docs/reports/research-analysis/06-experiment-registry.md'
CONFIGURATIONS = ('Control', 'E1B', 'E1C')
POLICY_NAMES = dict(Control='Control', E1B='Irrigation 0.3', E1C='Irrigation 0.5',
                    no_irrigation='No irrigation', excessive='Excessive irrigation',
                    fixed_schedule='Fixed schedule', moisture_threshold='Moisture threshold')


class InvalidBiomassReference(ValueError):
    """The primary benchmark cannot define a retention denominator."""


def digest(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def validation_only(season):
    if season != SEASON or SPLITS['validation'] != [int(SEASON[:4])]:
        raise ValueError(f'Stage 3.6 requires the designated validation season {SEASON}')


def load_protocol(path=PROTOCOL):
    protocol = yaml.safe_load(Path(path).read_text())
    validation_only(protocol['validation_season'])
    if (tuple(protocol['configurations']) != CONFIGURATIONS or tuple(protocol['training_seeds']) != TRAINING_SEEDS or
        protocol['training_timesteps'] != BUDGET or protocol['mode'] != 'deterministic' or
        protocol['minimum_biomass_retention_percent'] != 95.0):
        raise ValueError('Protocol differs from the Stage 3.6 specification')
    return protocol


def verify_candidate(run, experiment_id, seed, protocol, control, parent):
    manifest = read_json(run / 'manifest.json')
    if (manifest['resumed_from'] is not None or manifest['seed'] != seed or
        manifest['starting_timestep'] != 0 or manifest['ending_timestep'] != BUDGET or
        manifest['actual_timesteps'] != BUDGET):
        raise ValueError(f'Stage 3.6 requires an independent {BUDGET:,}-step run at seed {seed}: {run}')
    if seed == 42:
        verify_run(run, control, experiment_id)
    else:
        verify_followup(run, parent, seed, continuation=False)
    config = load_config(run / 'config.yaml')
    target = protocol['configurations'][experiment_id]
    target_reward = protocol['common_reference_reward'] | {'irrigation_weight': target['irrigation_weight']}
    checkpoint = discover_checkpoints(run)[BUDGET]
    if (checkpoint.name != 'model_102400_steps.zip' or
        config['agent']['gamma'] != target['gamma'] or config['agent']['ent_coef'] != target['ent_coef'] or
        manifest['environment']['reward'] != target_reward):
        raise ValueError(f'Unexpected configuration or numbered checkpoint for {run}')
    data, weights = checkpoint_state(checkpoint)
    optimizer = weights['policy.optimizer']['state']
    batches = config['agent']['n_steps'] // config['agent']['batch_size']
    checkpoint_reward = data.get('experiment_reward_config')
    # The original control predates checkpoint reward metadata. Its independently
    # verified run configuration and manifest establish the default reward.
    if checkpoint_reward is None and (experiment_id, seed) == ('Control', 42):
        checkpoint_reward = protocol['common_reference_reward']
    if (data['num_timesteps'] != BUDGET or data['seed'] != seed or data['_n_updates'] != 1000 or
        data['experiment_agent_config'] != config['agent'] or not optimizer or
        checkpoint_reward != manifest['environment']['reward'] or
        any(int(state['step']) != data['_n_updates'] * batches for state in optimizer.values())):
        raise ValueError(f'Checkpoint contents fail the Stage 3.6 audit: {checkpoint}')
    return dict(policy_id=f'{experiment_id}_{seed}', experiment_id=experiment_id, training_seed=seed,
                run=repo_path(run), checkpoint=repo_path(checkpoint), checkpoint_sha256=digest(checkpoint),
                policy_sha256=policy_fingerprint(weights['policy']), effective_training_configuration=config,
                reward_provenance='checkpoint' if 'experiment_reward_config' in data else 'verified_run_manifest')


def candidate_inputs(development, protocol):
    previous = read_json(development / 'manifest.json')
    suite_path = ROOT / previous['suite'] / 'suite.json'
    suite = read_json(suite_path)
    finals = pd.read_csv(development / 'season_level_results.csv')
    control = ROOT / suite['originals']['Control']['run']
    registry = REGISTRY.read_text()
    candidates = []
    for key in CONFIGURATIONS:
        parent = ROOT / suite['originals'][key]['run']
        for seed in TRAINING_SEEDS:
            source = suite['originals'][key] if seed == 42 else suite['jobs'][f'{key}_{seed}']
            run = ROOT / source['run']
            if seed != 42 and (source['status'] != 'complete' or not read_json(ROOT / source['audit'])['passed']):
                raise ValueError(f'Missing archived audit for {run}')
            if f'/results/experiments/{run.name}/manifest.json' not in registry:
                raise ValueError(f'Run is absent from the Stage 3 research registry: {run}')
            panel = finals[finals.experiment_id.eq(key) & finals.training_seed.eq(seed)]
            if (len(panel) != len(SEASONS) or set(panel.season) != set(SEASONS) or
                not panel.run_id.eq(run.name).all() or not panel.checkpoint_timestep.eq(BUDGET).all()):
                raise ValueError(f'Stage 3.5 development outcomes differ from the archived checkpoint: {run}')
            candidate = verify_candidate(run, key, seed, protocol, control, parent)
            candidates.append(candidate | {'archived_evaluation': source['evaluation']})
    return candidates, suite_path


def assert_validation_environment(manifest):
    validation_only(SEASON)
    env = IrrigationEnv(split='validation', reward_config=manifest['environment']['reward'])
    try:
        if tuple(env.seasons) != (SEASON,):
            raise ValueError('Expected exactly one complete designated validation season')
        assert_current_environment(manifest, env, split='validation')
    finally:
        env.close()


def retention_and_eligibility(results, protocol):
    threshold = results.loc[results.experiment_id.eq(protocol['biomass_reference']) & results.valid_episode,
                            'final_biomass_t_ha']
    if len(threshold) != 1 or not np.isfinite(threshold.iloc[0]) or threshold.iloc[0] <= 0:
        raise InvalidBiomassReference('Moisture-threshold biomass must be valid, finite, and positive')
    baseline = float(threshold.iloc[0])
    seeds = results[results.training_seed.notna()].copy()
    if seeds.duplicated(['experiment_id', 'training_seed']).any():
        raise ValueError('Expected one validation episode per configuration and training seed')
    seeds['threshold_biomass_t_ha'] = baseline
    seeds['biomass_retention_percent'] = 100 * seeds.final_biomass_t_ha.where(seeds.valid_episode) / baseline
    seeds['retention_pass'] = seeds.biomass_retention_percent.ge(protocol['minimum_biomass_retention_percent'])
    rows = []
    for key in CONFIGURATIONS:
        group = seeds[seeds.experiment_id.eq(key)]
        valid = group[group.valid_episode]
        complete = set(valid.training_seed) == set(TRAINING_SEEDS)
        eligible = complete and bool(valid.retention_pass.all())
        rows.append(dict(experiment_id=key, expected_seeds=len(TRAINING_SEEDS), valid_seeds=len(valid),
                         qualifying_seeds=int(valid.retention_pass.sum()), eligible=eligible,
                         eligibility_reason='eligible' if eligible else 'biomass_below_minimum' if complete else
                         'incomplete_or_invalid_seed_evaluation',
                         mean_biomass_retention_percent=valid.biomass_retention_percent.mean(),
                         minimum_biomass_retention_percent=valid.biomass_retention_percent.min(),
                         mean_irrigation_mm=valid.total_irrigation_mm.mean(),
                         irrigation_sample_sd_mm=valid.total_irrigation_mm.std(),
                         mean_common_reference_return=valid.common_reference_return.mean()))
    return seeds, pd.DataFrame(rows)


def rank_configurations(eligibility, tolerance):
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Irrigation tie tolerance must be finite and nonnegative')
    ranking = eligibility.copy()
    ranking['rank'] = pd.Series(index=ranking.index, dtype='Int64')
    candidates = ranking[ranking.eligible].sort_values('mean_irrigation_mm')
    rules = [('minimum_biomass_retention_percent', False), ('mean_common_reference_return', False),
             ('irrigation_sample_sd_mm', True)]
    if not np.isfinite(candidates[['mean_irrigation_mm', *(key for key, _ in rules)]].to_numpy()).all():
        raise ValueError('Eligible configurations require finite ranking metrics')
    rank, decisions = 1, []
    while not candidates.empty:
        best = candidates.mean_irrigation_mm.iloc[0]
        tied = candidates[candidates.mean_irrigation_mm.le(best + tolerance)]
        candidates = candidates.drop(index=tied.index)
        if len(tied) > 1:
            decisions.append(dict(rule='mean_irrigation_within_tolerance', candidates=tied.experiment_id.tolist()))
        while not tied.empty:
            finalists = tied
            for key, lower_is_better in rules:
                if len(finalists) < 2:
                    break
                value = finalists[key].min() if lower_is_better else finalists[key].max()
                finalists = finalists[finalists[key].eq(value)]
                decisions.append(dict(rule=key, remaining=finalists.experiment_id.tolist()))
            if len(finalists) > 1 and finalists.experiment_id.eq('Control').any():
                finalists = finalists[finalists.experiment_id.eq('Control')]
                decisions.append(dict(rule='prefer_original_control', remaining=['Control']))
            ranking.loc[finalists.index, 'rank'] = rank
            rank += len(finalists)
            tied = tied.drop(index=finalists.index)
    return ranking.sort_values(['rank', 'experiment_id']), decisions
