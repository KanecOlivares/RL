"""Focused checks for reusable Stage 3 analysis and evaluation."""
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_checkpoints import evaluate_checkpoints
from src.agents.ppo import load_config, make_model, save_checkpoint
from src.analysis.checkpoints import discover_checkpoints, load_evaluations, training_seasons, write_json
from src.analysis.integrity import trajectory_checks, validate_columns
from src.analysis.sensitivity import irrigation_depth, perturb, select_references
from src.analysis.statistics import aggregate_experiments, correlation, differences, periods, rolling, safe_ratio
from src.environment import IrrigationEnv
from src.environment.weather import ROOT


def test_input_validation_and_period_edges():
    with pytest.raises(ValueError, match='missing columns'):
        validate_columns(pd.DataFrame({'step': [1]}), ['reward'], 'sample')
    with pytest.raises(ValueError, match='empty'):
        validate_columns(pd.DataFrame(columns=['reward']), ['reward'], 'sample')
    bins, edges = periods(pd.Series([0, 1, 20480, 20481, 102400, 102401]), 0, 102400)
    assert edges == [0, 20480, 40960, 61440, 81920, 102400]
    assert bins.dropna().tolist() == [1, 1, 2, 5]
    assert bins.isna().tolist() == [True, False, False, False, False, True]
    statistics = rolling(pd.Series([1., 3., 5.]), 2)
    assert np.isnan(statistics.rolling_mean.iloc[0])
    np.testing.assert_allclose(statistics.rolling_mean.iloc[1:], [2., 4.])


def test_division_and_correlations():
    np.testing.assert_allclose(safe_ratio([2, 3, 4], [1, 0, 2]), [2, np.nan, 2])
    assert correlation([0, 0], [1, 2])['status'] == 'constant_input'
    assert correlation([0, np.nan], [1, 2])['status'] == 'insufficient_pairs'
    assert correlation([1, 2, 3], [1, 4, 9])['spearman'] == pytest.approx(1)
    assert correlation(pd.Series([1, 2], index=[0, 1]),
                       pd.Series([3, 2], index=[5, 6]))['pearson'] == pytest.approx(-1)
    past = pd.DataFrame({'season': ['a', 'b', 'c'], 'step': [0, 0, 0], 'return': [-2., 0., 2.]})
    later = pd.DataFrame({'season': ['c', 'b', 'a'], 'step': [1, 1, 1], 'return': [4., 1., 0.]})
    matched = differences(later, ['season'], past, ['return'], 'step').set_index('season')
    np.testing.assert_allclose(matched.loc[['a', 'b', 'c'], 'percentage_change'], [np.nan, np.nan, 100])
    np.testing.assert_allclose(matched.loc[['a', 'b', 'c'], 'absolute_change'], [2, 1, 2])


def test_checkpoint_order_and_deduplication(tmp_path):
    folder = tmp_path / 'checkpoints'
    folder.mkdir()
    for filename in ('model_10_steps.zip', 'model_000002_steps.zip',
                     'model_02_steps.zip', 'model_000000_steps.zip', 'final_model.zip'):
        (folder / filename).write_bytes(b'checkpoint fixture')
    assert list(discover_checkpoints(tmp_path)) == [0, 2, 10]
    write_json(tmp_path / 'manifest.json', {'ending_timestep': 12})
    assert list(discover_checkpoints(tmp_path)) == [0, 2, 10, 12]
    (folder / 'model_02_steps.zip').write_bytes(b'different')
    with pytest.raises(ValueError, match='Conflicting'):
        discover_checkpoints(tmp_path)


def test_sensitivity_input_and_action_conversion():
    reference = [0.8, 0.3, 0.2, 0.5, 0.1, 0.4]
    values = np.array([0., .5, 1.], dtype=np.float32)
    for dimension in range(6):
        batch = perturb(reference, dimension, values)
        assert batch.dtype == np.float32
        np.testing.assert_array_equal(batch[:, dimension], values)
        fixed = np.arange(6) != dimension
        np.testing.assert_array_equal(batch[:, fixed],
                                      np.repeat(np.array(reference, dtype=np.float32)[None, fixed], 3, axis=0))
    np.testing.assert_allclose(irrigation_depth([-2, -1, 0, 1, 2], 20), [0, 0, 10, 20, 20])


def test_weather_and_seed_variability_are_separate():
    one = pd.DataFrame({
        'configuration': ['a', 'a'], 'run_id': ['run1', 'run1'],
        'training_seed': [42, 42], 'checkpoint_timestep': [0, 0],
        'season': ['first', 'last'], 'reward': [1., 3.],
    })
    weather, seeds = aggregate_experiments(one, ['reward'])
    assert weather.loc[0, 'std'] == pytest.approx(np.sqrt(2))
    assert seeds.loc[0, 'training_seed_count'] == 1 and np.isnan(seeds.loc[0, 'training_seed_std'])
    two = pd.concat([one, one.assign(run_id='run2', training_seed=43, reward=[5., 7.])])
    weather, seeds = aggregate_experiments(two, ['reward'])
    assert len(weather) == 2
    assert seeds.loc[0, 'training_seed_count'] == 2 and seeds.loc[0, 'training_seed_std'] == pytest.approx(np.sqrt(8))
    other_weather = two.assign(season=['a', 'b', 'x', 'y'])
    _, separate = aggregate_experiments(other_weather, ['reward'])
    assert separate.training_seed_count.tolist() == [1, 1]


@pytest.fixture
def untrained_run(tmp_path):
    env = IrrigationEnv(split='train')
    checkpoints = tmp_path / 'checkpoints'
    checkpoints.mkdir()
    try:
        save_checkpoint(make_model(load_config(), env), checkpoints)
        weather = ROOT / 'data/processed/weather.csv'
        manifest = dict(run_id=tmp_path.name, seed=42, ending_timestep=0,
                        training_seasons=list(env.seasons), environment=dict(
                            weather=str(weather.relative_to(ROOT)), weather_sha256=sha256(weather.read_bytes()).hexdigest(),
                            n_envs=1, max_episode_days=env.max_episode_days, max_irrigation_mm=env.max_irrigation_mm,
                            split='train', crop_parameters=env.crop_parameters, reward=env.reward_config,
                            soil='ClayLoam', initial_water_content='field capacity'))
        write_json(tmp_path / 'manifest.json', manifest)
    finally:
        env.close()
    return tmp_path, manifest


def hashes(directory):
    return {path.relative_to(directory): sha256(path.read_bytes()).hexdigest()
            for path in directory.rglob('*') if path.is_file()}


def test_deterministic_evaluation_split_and_immutable_raw_files(untrained_run):
    run, manifest = untrained_run
    with pytest.raises(ValueError, match='training seasons only'):
        training_seasons(manifest, ['2024-2025'])
    with pytest.raises(ValueError, match='exactly the complete training seasons'):
        training_seasons(manifest | {'training_seasons': ['2025-2026']})

    original = hashes(run)
    first = evaluate_checkpoints(run)
    first_raw = hashes(first)
    second = evaluate_checkpoints(run)
    assert first != second
    assert hashes(first) == first_raw
    assert all(sha256((run / name).read_bytes()).hexdigest() == digest for name, digest in original.items())
    _, episodes, daily = load_evaluations(run, first)
    _, repeated_episodes, repeated_daily = load_evaluations(run, second)
    assert len(episodes) == 3 and len(daily) == 300
    assert set(episodes.season) == set(manifest['training_seasons'])
    pd.testing.assert_frame_equal(episodes.drop(columns='rollout_directory'),
                                  repeated_episodes.drop(columns='rollout_directory'))
    pd.testing.assert_frame_equal(daily, repeated_daily)
    refs = select_references(daily, maturity_days=100)
    assert len(refs) == 9 and set(refs.source_day) == {18, 51, 84}
    keys = ('checkpoint_timestep', 'season')
    checks = trajectory_checks(daily, episodes, manifest, keys=keys, training=False)
    assert all(checks.values()), checks
    corrupted = daily.copy()
    corrupted.loc[0, 'total_reward'] += 1
    corrupted.loc[0, 'obs_before_precipitation_scaled'] += .25
    checks = trajectory_checks(corrupted, episodes, manifest, keys=keys, training=False)
    assert not checks['reward_recombination']
    assert not checks['episode_reconstruction']
    assert not checks['before_weather_date_alignment']
    assert hashes(first) == first_raw
