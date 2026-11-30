import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from stable_baselines3 import PPO

from scripts.evaluate import evaluate
from scripts.train import train
from src.agents.metrics import DAILY_FIELDS, EPISODE_FIELDS
from src.agents.ppo import load_config, make_model
from src.environment import IrrigationEnv
from src.environment.weather import complete_seasons

SEASON = '2021-2022'


def test_config_model_and_splits(tmp_path):
    config = load_config(timesteps=32, seed=7)
    assert config['training']['total_timesteps'] == 32
    assert config['experiment']['seed'] == 7
    env = IrrigationEnv()
    try:
        available, excluded = complete_seasons(env.weather)
        assert available == {
            'train': [SEASON, '2022-2023', '2023-2024'],
            'validation': ['2024-2025'], 'test': ['2025-2026'],
        }
        assert list(env.seasons) == available['train']
        assert '2020-2021' in excluded
        model = make_model(config, env)
        assert model.policy.activation_fn is torch.nn.Tanh
        assert model.policy.net_arch == {'pi': [64, 64], 'vf': [64, 64]}
        obs, _ = env.reset(seed=7, options={'season': SEASON})
        action, _ = model.predict(obs, deterministic=True)
        assert action.shape == (1,) and env.action_space.contains(action)
        checkpoint = tmp_path / 'untrained.zip'
        model.save(checkpoint)
        restored = PPO.load(checkpoint, device='cpu')
        np.testing.assert_array_equal(restored.predict(obs, deterministic=True)[0], action)
        obs, reward, _, _, _ = env.step(action)
        assert env.observation_space.contains(obs) and np.isfinite(obs).all() and np.isfinite(reward)
    finally:
        env.close()

    config['environment']['split'] = 'validation'
    path = tmp_path / 'invalid.yaml'
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='train split'):
        load_config(path)


@pytest.fixture(scope='module')
def short_run(tmp_path_factory):
    directory = tmp_path_factory.mktemp('ppo')
    config = load_config(timesteps=16)
    config['agent'].update(n_steps=8, batch_size=4, n_epochs=2)
    config['training']['checkpoint_freq'] = 8
    config['logging']['tensorboard'] = False
    path = directory / 'config.yaml'
    path.write_text(yaml.safe_dump(config))
    # Force true Gymnasium truncations so the VecEnv auto-reset path is exercised.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr('scripts.train.IrrigationEnv',
                      lambda **kwargs: IrrigationEnv(max_episode_days=3, **kwargs))
        run = train(path, output=directory)
    return run


def test_updates_checkpoints_and_logging(short_run):
    initial, first, last = (
        PPO.load(short_run / 'checkpoints' / f'model_{step:06d}_steps.zip', device='cpu')
        for step in (0, 8, 16)
    )
    final = PPO.load(short_run / 'checkpoints/final_model.zip')
    assert [model.num_timesteps for model in (initial, first, last, final)] == [0, 8, 16, 16]

    for before, after in ((initial, first), (first, last)):
        pairs = zip(before.policy.parameters(), after.policy.parameters(), strict=True)
        assert any(not torch.equal(a, b) for a, b in pairs)
    for model in (initial, first, last, final):
        assert all(torch.isfinite(param).all() for param in model.policy.parameters())
    obs = np.array([0.6, 0.2, 0.4, 0.3, 0, 0.3], dtype=np.float32)
    np.testing.assert_array_equal(last.predict(obs, deterministic=True)[0],
                                  final.predict(obs, deterministic=True)[0])
    for saved, restored in zip(last.policy.parameters(), final.policy.parameters(), strict=True):
        torch.testing.assert_close(saved, restored, rtol=0, atol=0)

    manifest = json.loads((short_run / 'manifest.json').read_text())
    assert manifest['optimization_cycles'] == 2 and manifest['completed_episodes'] == 5
    assert manifest['incomplete_episode']['episode_days'] == 1
    assert manifest['incomplete_episode']['episode_id'] == 6
    ppo = pd.read_csv(short_run / 'logs/ppo_metrics.csv')
    assert list(ppo['time/total_timesteps']) == [8, 16]
    assert list(ppo['train/n_updates']) == [2, 4]
    assert np.isfinite(ppo.select_dtypes('number')).all().all()
    daily = pd.read_csv(short_run / 'logs/daily_trajectories.csv')
    episodes = pd.read_csv(short_run / 'logs/episode_metrics.csv')
    assert tuple(daily.columns) == DAILY_FIELDS and tuple(episodes.columns) == EPISODE_FIELDS
    assert list(daily.training_timestep) == list(range(1, 17))
    assert set(daily.season) <= set(manifest['training_seasons'])
    assert np.isfinite(daily.select_dtypes('number')).all().all()
    assert daily.executed_action.between(-1, 1).all()
    np.testing.assert_allclose(daily.executed_action, daily.raw_action.clip(-1, 1))
    np.testing.assert_allclose(daily.requested_irrigation_mm, (daily.executed_action + 1) * 10)
    np.testing.assert_allclose(daily.total_reward, daily.growth_reward - daily.irrigation_penalty - daily.stress_penalty)
    terminal = daily[daily.truncated]
    assert len(terminal) == 5 and not daily.terminated.any()
    np.testing.assert_allclose(terminal.obs_after_elapsed_fraction, 3 / 120)
    np.testing.assert_allclose(daily[daily.day == 1].obs_before_elapsed_fraction, 0)
    for episode in episodes.itertuples():
        days = daily[daily.episode_id == episode.episode_id]
        assert episode.total_reward == pytest.approx(days.total_reward.sum())
        assert episode.total_irrigation_mm == pytest.approx(days.actual_irrigation_mm.sum())
        assert episode.lower_saturation_fraction == pytest.approx((days.executed_action <= -0.95).mean())
        assert episode.upper_saturation_fraction == pytest.approx((days.executed_action >= 0.95).mean())


def test_resume_and_evaluation(short_run, tmp_path):
    checkpoint = short_run / 'checkpoints/final_model.zip'
    before = checkpoint.read_bytes()
    resumed = train(short_run / 'config.yaml', timesteps=8, resume=checkpoint, output=tmp_path,
                    parent_experiment_id=short_run.name)
    manifest = json.loads((resumed / 'manifest.json').read_text())
    assert manifest['starting_timestep'] == 16 and manifest['ending_timestep'] == 24
    assert manifest['actual_timesteps'] == 8
    assert manifest['cumulative_optimization_epochs'] == 6
    assert manifest['parent_experiment_id'] == short_run.name
    assert manifest['resumed_from'] == str(checkpoint.resolve())
    assert (resumed / manifest['starting_checkpoint']).is_file()
    assert checkpoint.read_bytes() == before
    assert (resumed / 'checkpoints/model_000024_steps.zip').exists()

    env = IrrigationEnv()
    try:
        obs, _ = env.reset(options={'season': SEASON})
        checkpoint_model = PPO.load(checkpoint, device='cpu')
        expected, _ = checkpoint_model.predict(obs, deterministic=True)
    finally:
        env.close()
    rollout = evaluate(checkpoint, SEASON, output=tmp_path, verify_parameters=True)
    evaluation_manifest = json.loads((rollout / 'manifest.json').read_text())
    assert evaluation_manifest['policy_sha256_before'] == evaluation_manifest['policy_sha256_after']
    assert checkpoint.read_bytes() == before
    days = pd.read_csv(rollout / 'daily_trajectories.csv')
    assert days.executed_action.iloc[0] == pytest.approx(expected[0])
    assert days.season.eq(SEASON).all() and days.training_timestep.isna().all()
    assert days.terminated.iloc[-1] and days.day.iloc[-1] == 100
    assert (rollout / 'rollout.png').is_file()
    with pytest.raises(ValueError, match='development season'):
        evaluate(checkpoint, '2025-2026', output=tmp_path)
