"""Audit raw experiment tables and the recorded training control."""
from hashlib import sha256

import numpy as np
import pandas as pd
from stable_baselines3.common.save_util import load_from_zip_file
import torch
import yaml

from src.agents.metrics import DAILY_FIELDS, EPISODE_FIELDS, OBSERVATIONS, summarize_episode
from src.agents.ppo import load_config
from src.analysis.checkpoints import discover_checkpoints, training_seasons
from src.environment.weather import ROOT

PPO_FIELDS = ('train/policy_gradient_loss', 'train/value_loss', 'train/entropy_loss',
              'train/std', 'train/approx_kl', 'train/clip_fraction', 'train/explained_variance',
              'train/learning_rate', 'train/n_updates', 'time/iterations',
              'time/total_timesteps', 'time/time_elapsed', 'time/fps')


def validate_columns(frame, required, name):
    missing = sorted(set(required) - set(frame.columns))
    if missing or frame.empty:
        raise ValueError(f'{name}: missing columns {missing}' if missing else f'{name}: empty table')


def close(a, b):
    return np.allclose(a, b, rtol=1e-6, atol=1e-7, equal_nan=True)


def policy_fingerprint(weights):
    fingerprint = sha256()
    for key, tensor in sorted(weights.items()):
        fingerprint.update(key.encode())
        fingerprint.update(tensor.detach().cpu().numpy().tobytes())
    return fingerprint.hexdigest()


def checkpoint_audit(run, manifest, config, ppo, *, unique_policies=False, initial_policy=None):
    inventory = discover_checkpoints(run)
    start, end = (manifest[key] for key in ('starting_timestep', 'ending_timestep'))
    rollout = config['agent']['n_steps']
    interval = config['training']['checkpoint_freq']
    expected = [start] + [step for step in range(start + rollout, end + 1, rollout)
                          if step // interval > (step - rollout) // interval]
    if expected[-1] != end:
        expected.append(end)
    checks = {'checkpoint_schedule': list(inventory) == expected}
    logged_epochs = ppo.set_index('time/total_timesteps')['train/n_updates']
    updates, fingerprints = {}, set()
    last_policy = None
    for step, file in inventory.items():
        data, weights, _ = load_from_zip_file(file, device='cpu')
        updates[str(step)] = data['_n_updates']
        expected_epochs = logged_epochs.get(step)
        if step == start:
            expected_epochs = data['_n_updates'] if manifest['resumed_from'] else 0
        optimizer = weights['policy.optimizer']['state']
        # Default PPO uses full epochs, with fixed minibatches that divide the rollout.
        full_epochs = (config['agent']['target_kl'] is None and
                       rollout % config['agent']['batch_size'] == 0)
        optimizer_ok = expected_epochs is not None and (
            not optimizer if expected_epochs == 0 else bool(optimizer) and
            (not full_epochs or
             all(int(state['step']) == expected_epochs * (rollout // config['agent']['batch_size'])
                 for state in optimizer.values())))
        checks[f'checkpoint_{step}_post_update'] = (
            data['num_timesteps'] == step and data['_n_updates'] == expected_epochs and optimizer_ok)
        if unique_policies:
            checks[f'checkpoint_{step}_effective_settings'] = (
                data['experiment_agent_config'] == config['agent'] and data['seed'] == manifest['seed'] and
                data.get('experiment_reward_config', manifest['environment']['reward']) == manifest['environment']['reward']
            )
        last_policy = weights['policy']
        fingerprint = policy_fingerprint(last_policy)
        fingerprints.add(fingerprint)
        if step == start and initial_policy is not None:
            checks['initial_policy_matches_control'] = fingerprint == initial_policy
    final = run / 'checkpoints/final_model.zip'
    if final.exists() and inventory.get(end) != final and max(inventory) == end:
        data, weights, _ = load_from_zip_file(final, device='cpu')
        policy = weights['policy']
        checks['final_alias_matches_numbered_policy'] = (
            data['num_timesteps'] == end and policy.keys() == last_policy.keys() and
            all(torch.equal(policy[key], last_policy[key]) for key in policy))
    if unique_policies or manifest['experiment_name'] == 'ppo_baseline_v1':
        checks['unique_checkpoint_policies'] = len(fingerprints) == len(inventory) == 11
    return checks, updates


def trajectory_checks(daily, episodes, manifest, *, keys=('episode_id',), training=True,
                      split='train', seasons=None):
    validate_columns(daily, DAILY_FIELDS, 'daily trajectories')
    validate_columns(episodes, EPISODE_FIELDS, 'episode summaries')
    checks = {}
    raw_optional = [] if training else ['training_timestep', 'raw_action']
    numbers = set(DAILY_FIELDS) - {'season', 'split', 'date', 'termination_reason', 'terminated',
                                  'truncated', *raw_optional}
    checks['finite_daily_measurements'] = bool(np.isfinite(daily[list(numbers)].to_numpy(dtype=float)).all())
    action = daily.executed_action
    maximum = manifest['environment']['max_irrigation_mm']
    checks['bounded_actions'] = bool(action.between(-1, 1).all())
    checks['requested_irrigation_action_mapping'] = close(daily.requested_irrigation_mm, (action + 1) * maximum / 2)
    if training:
        checks['raw_action_clipping'] = close(daily.raw_action.clip(-1, 1), action)
    if seasons is None:
        seasons = manifest['training_seasons']
    split_label = 'training' if split == 'train' else split
    checks[f'{split_label}_seasons_only'] = bool(daily.season.isin(seasons).all() and daily.split.eq(split).all())
    checks['reward_recombination'] = close(
        daily.total_reward, daily.growth_reward - daily.irrigation_penalty - daily.stress_penalty)
    reward = manifest['environment']['reward']
    expected_stress = ((1 - daily.soil_water_fraction - reward['stress_threshold']) /
                       (1 - reward['stress_threshold'])).clip(0, 1)
    checks['reward_coefficients'] = (
        close(daily.water_stress, expected_stress) and
        close(daily.stress_penalty, expected_stress * reward['stress_weight']) and
        close(daily.irrigation_penalty, daily.actual_irrigation_mm * reward['irrigation_weight'] / maximum) and
        close(daily.growth_reward, daily.biomass_change_t_ha * reward['growth_weight'] / reward['biomass_scale_t_ha']))
    dates = pd.to_datetime(daily.date)
    weather_path = ROOT / manifest['environment']['weather']
    checks['weather_hash'] = sha256(weather_path.read_bytes()).hexdigest() == manifest['environment']['weather_sha256']
    weather = pd.read_csv(weather_path, index_col='Date', parse_dates=['Date'])
    weather_columns = ('mean_temperature_scaled', 'precipitation_scaled', 'reference_et_scaled')
    for prefix, offset in [('before', 1), ('after', 0)]:
        aligned = weather.reindex(dates - pd.Timedelta(days=offset))
        values = np.column_stack(((aligned.MinTemp + aligned.MaxTemp) / 80,
                                  aligned.Precipitation / 20, aligned.ReferenceET / 10))
        checks[f'{prefix}_weather_date_alignment'] = bool(np.isfinite(values).all() and close(
            daily[[f'obs_{prefix}_{name}' for name in weather_columns]], values))
    current = weather.reindex(dates)
    checks['physical_weather_date_alignment'] = (
        close(daily.precipitation_mm, current.Precipitation) and close(daily.reference_et_mm, current.ReferenceET))
    begins = pd.to_datetime(daily.season.str[:4] + '-11-01')
    checks['simulation_calendar'] = bool((dates == begins + pd.to_timedelta(daily.day - 1, unit='D')).all())
    before = [f'obs_before_{name}' for name in OBSERVATIONS]
    after = [f'obs_after_{name}' for name in OBSERVATIONS]
    for prefix in ('before', 'after'):
        bounded = daily[[f'obs_{prefix}_{name}' for name in OBSERVATIONS[:3]]]
        checks[f'{prefix}_bounded_observations'] = bool(((bounded >= 0) & (bounded <= 1)).all().all())
    checks['observation_day_and_state_alignment'] = (
        close(daily.obs_before_elapsed_fraction, (daily.day - 1) / 120) and
        close(daily.obs_after_elapsed_fraction, daily.day / 120) and
        close(daily.obs_after_soil_water_fraction, daily.soil_water_fraction) and
        close(daily.obs_after_canopy_cover, daily.canopy_cover))
    same_episode = daily[list(keys)].eq(daily[list(keys)].shift()).all(axis=1).to_numpy()
    checks['observation_continuity'] = close(daily[before].to_numpy()[same_episode],
                                            daily[after].shift().to_numpy()[same_episode])

    reconstructed, incomplete = [], []
    sequence_ok = True
    for _, days in daily.groupby(list(keys), sort=False):
        first, last = days.iloc[0], days.iloc[-1]
        boundaries = days.terminated | days.truncated
        complete = bool(boundaries.iloc[-1])
        sequence_ok &= (np.array_equal(days.day, np.arange(1, len(days) + 1)) and
                        days.season.nunique() == 1 and not boundaries.iloc[:-1].any() and
                        not (days.terminated & days.truncated).any() and
                        days.termination_reason.notna().equals(boundaries))
        stats = summarize_episode(days.to_dict('records'), manifest['seed'])
        if complete:
            reconstructed.append(stats | {key: first[key] for key in keys})
        else:
            incomplete.append(dict(episode_id=int(first.episode_id), season=first.season,
                                   start_timestep=int(first.training_timestep),
                                   end_timestep=int(last.training_timestep), episode_days=len(days),
                                   status='incomplete_at_training_end') if training else {})
    checks['episode_boundaries'] = bool(sequence_ok)
    expected = pd.DataFrame(reconstructed, columns=list(dict.fromkeys([*EPISODE_FIELDS, *keys])))
    columns = list(dict.fromkeys([*EPISODE_FIELDS, *keys]))
    try:
        pd.testing.assert_frame_equal(expected[columns].reset_index(drop=True),
                                      episodes[columns].reset_index(drop=True),
                                      check_dtype=False, rtol=1e-6, atol=1e-7)
        checks['episode_reconstruction'] = True
    except AssertionError:
        checks['episode_reconstruction'] = False
    checks['incomplete_episode_record'] = incomplete == (
        [manifest['incomplete_episode']] if training and manifest['incomplete_episode'] else [])
    return checks


def audit(run, manifest, daily, episodes, ppo, evaluation_daily, evaluation_episodes,
          *, unique_policies=False, initial_policy=None):
    config = yaml.safe_load((run / 'config.yaml').read_text())
    validate_columns(ppo, PPO_FIELDS, 'PPO metrics')
    start, end = (manifest[key] for key in ('starting_timestep', 'ending_timestep'))
    rollout = config['agent']['n_steps']
    cycles = manifest['optimization_cycles']
    epoch_counts = ppo['train/n_updates']
    checks = {
        'daily_timestep_sequence': len(daily) == manifest['actual_timesteps'] and
        np.array_equal(daily.training_timestep, np.arange(start + 1, end + 1)),
        'episode_id_sequence': np.array_equal(daily.episode_id.to_numpy(), daily.day.eq(1).cumsum().to_numpy()),
        'completed_episode_count': len(episodes) == manifest['completed_episodes'],
        'finite_ppo_measurements': bool(np.isfinite(
            ppo[[field for field in PPO_FIELDS if field != 'train/explained_variance']]).all().all()
            and not np.isinf(ppo['train/explained_variance']).any()),
        'ppo_cycle_and_epoch_sequence': np.array_equal(ppo['time/iterations'], np.arange(1, cycles + 1)) and
        np.array_equal(ppo['time/total_timesteps'], np.arange(start + rollout, end + 1, rollout)) and
        epoch_counts.iloc[-1] == manifest['cumulative_optimization_epochs'] and
        bool(epoch_counts.diff().iloc[1:].between(1, config['agent']['n_epochs']).all()),
        'effective_configuration': config['agent'] == manifest['effective_ppo'] and
        config['experiment']['seed'] == manifest['seed'] and
        config['experiment']['device'] == manifest['effective_device'] and
        config['training']['total_timesteps'] == manifest['requested_timesteps'] and
        all(config['environment'][key] == manifest['environment'][key] for key in ('split', 'n_envs')),
        'tensorboard_events': not config['logging']['tensorboard'] or
        any((run / 'logs/tensorboard').glob('events.out.tfevents.*')),
    }
    if 'completed_episodes_by_season' in manifest:
        checks['completed_season_counts'] = episodes.season.value_counts().to_dict() == manifest['completed_episodes_by_season']
        sampled = daily.drop_duplicates('episode_id').season.value_counts().to_dict()
        checks['sampled_season_counts'] = sampled == manifest['sampled_episodes_by_season']
    training_seasons(manifest)
    if manifest['experiment_name'] == 'ppo_baseline_v1':
        baseline = load_config(ROOT / 'configs/experiments/ppo_baseline_v1.yaml')
        original = load_config()
        smoke_path = ROOT / 'results/experiments/ppo_baseline_20261129T213445Z_cq46iv0e/config.yaml'
        smoke = yaml.safe_load(smoke_path.read_text())
        checks['baseline_controls_and_budget'] = (
            baseline['agent'] == original['agent'] and config['agent'] == smoke['agent'] and
            all(config[key] == baseline[key] for key in ('training', 'environment', 'logging', 'experiment')) and
            config['experiment'] == {'name': 'ppo_baseline_v1', 'seed': 42, 'device': 'cpu'} and
            config['training'] == {'total_timesteps': 102400, 'checkpoint_freq': 10240} and
            np.array_equal(epoch_counts, np.arange(1, 101) * 10) and
            start == 0 and end == 102400 and cycles == 100 and manifest['resumed_from'] is None)
    checks.update(trajectory_checks(daily, episodes, manifest))
    checks.update({f'evaluation_{name}': passed for name, passed in trajectory_checks(
        evaluation_daily, evaluation_episodes, manifest, keys=('checkpoint_timestep', 'season'), training=False).items()})
    initial = evaluation_daily[evaluation_daily.day == 1]
    checks['evaluation_fixed_initial_states'] = bool(initial.groupby('season')[[
        f'obs_before_{name}' for name in OBSERVATIONS]].nunique().eq(1).all().all())
    checkpoint_checks, updates = checkpoint_audit(
        run, manifest, config, ppo, unique_policies=unique_policies, initial_policy=initial_policy)
    checks.update(checkpoint_checks)
    checks = {key: bool(value) for key, value in checks.items()}
    return dict(passed=all(checks.values()), checks=checks,
                discrepancies=[key for key, value in checks.items() if not value],
                training_days=len(daily), completed_episodes=len(episodes),
                incomplete_episode=manifest['incomplete_episode'], evaluation_days=len(evaluation_daily),
                evaluation_episodes=len(evaluation_episodes), checkpoint_optimization_epochs=updates)
