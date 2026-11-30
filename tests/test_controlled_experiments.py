"""Stage 3.4 protocol and comparison tests using lightweight fixtures."""
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.evaluate import evaluate
from scripts.evaluate_checkpoints import evaluate_panel
from scripts.train import train
from src.agents.ppo import load_config
from src.analysis.checkpoints import load_evaluation_panel, read_json, write_json
from src.analysis.controlled import CONFIG_ROOT, VARIANTS, planned_config
from src.analysis.controlled_comparison import replay_policy_actions, suite_inputs
from src.analysis.controlled_metrics import matched_comparison, scored_episodes, stability, water_tradeoffs, METRICS
from src.analysis.checkpoints import discover_checkpoints
from src.environment import IrrigationEnv


def test_plans_change_exactly_one_independent_variable(tmp_path):
    source = CONFIG_ROOT / 'ppo_baseline_v1.yaml'
    digest = sha256(source.read_bytes()).hexdigest()
    base = load_config(source)
    for name, (_, section, key, value) in VARIANTS.items():
        path, config = planned_config(name)
        assert load_config(path)[section][key] == value
        config['experiment']['name'] = base['experiment']['name']
        if section == 'reward':
            config.pop('reward')
        else:
            config[section][key] = base[section][key]
        assert config == base
    _, bad = planned_config('E2A')
    bad['agent']['ent_coef'] = .1
    path = tmp_path / 'confounded.yaml'
    path.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match='change only agent.gamma'):
        planned_config('E2A', path)
    assert sha256(source.read_bytes()).hexdigest() == digest


def test_native_evaluation_and_frozen_seeded_replay(tmp_path):
    config = load_config(timesteps=8)
    config['agent'].update(n_steps=8, batch_size=4, n_epochs=2)
    config['training']['checkpoint_freq'] = 8
    config['logging']['tensorboard'] = False
    config['reward'] = {'irrigation_weight': .3}
    source = tmp_path / 'native.yaml'
    source.write_text(yaml.safe_dump(config))
    run = train(source, output=tmp_path, plot=False)
    manifest = read_json(run / 'manifest.json')
    assert manifest['environment']['reward']['irrigation_weight'] == .3
    checkpoints = discover_checkpoints(run)
    rollout = evaluate(checkpoints[0], '2021-2022', plot=False)
    days = pd.read_csv(rollout / 'daily_trajectories.csv')
    np.testing.assert_allclose(days.irrigation_penalty, .3 * days.actual_irrigation_mm / 20)
    default_env = IrrigationEnv()
    try:
        incompatible = manifest['environment'] | {'reward': default_env.reward_config}
        with pytest.raises(ValueError, match='differs from checkpoint'):
            evaluate(checkpoints[0], '2021-2022', environment=incompatible, plot=False)
    finally:
        default_env.close()
    with pytest.raises(ValueError, match='development season'):
        evaluate(checkpoints[0], '2025-2026', plot=False)
    frozen = {key: sha256(path.read_bytes()).hexdigest() for key, path in checkpoints.items()}
    panel = evaluate_panel(run, steps=(0,), seeds=(101, 202), deterministic=False, output=tmp_path / 'stochastic')
    _, scores, actions = load_evaluation_panel(run, panel, steps=(0,), seeds=(101, 202), mode='stochastic')
    assert len(scores) == 6
    assert actions.raw_action.isna().all()
    assert replay_policy_actions(checkpoints, actions, deterministic=False)
    actions.loc[0, 'executed_action'] = 0
    assert not replay_policy_actions(checkpoints, actions, deterministic=False)
    assert frozen == {key: sha256(path.read_bytes()).hexdigest() for key, path in checkpoints.items()}


def test_reward_reconstruction_and_matched_comparison():
    reference = {'max_irrigation_mm': 20., 'reward': {
        'growth_weight': 1., 'stress_weight': .2, 'irrigation_weight': .1,
        'stress_threshold': .3, 'biomass_scale_t_ha': .1,
    }}
    native = reference | {'reward': reference['reward'] | {'irrigation_weight': .5}}
    daily = pd.DataFrame({'episode_id': [1, 1], 'actual_irrigation_mm': [20., 0.],
                          'biomass_change_t_ha': [.1, .1], 'soil_water_fraction': [1., 0.]})
    episodes = pd.DataFrame({'episode_id': [1], 'total_reward': [1.3], 'total_irrigation_mm': [20.]})
    scores, scored_daily = scored_episodes(episodes, daily, ['episode_id'], native, reference)
    assert scores.common_reference_return.iloc[0] == pytest.approx(1.7)
    np.testing.assert_allclose(scored_daily.common_reference_return, [.9, .8])
    reference_rows = pd.DataFrame({'experiment_id': ['Control', 'Control'],
                                   'season': ['dry', 'wet'], 'common_reference_return': [1, 3]})
    variant = reference_rows.iloc[::-1].assign(experiment_id='E1A', common_reference_return=[4, 2])
    matched = matched_comparison(variant, reference_rows, keys=['season'], metrics=['common_reference_return'])
    assert matched.absolute_change.tolist() == [1, 1]
    with pytest.raises(ValueError, match='matching weather seasons'):
        matched_comparison(variant.iloc[:1], reference_rows, keys=['season'], metrics=['common_reference_return'])


def test_stability_recovery_and_continuous_tradeoff():
    scores = pd.DataFrame({key: [1., 2., 1.5, 2.3] for key in METRICS}).assign(
        checkpoint_timestep=[0, 10, 20, 30], season='dry', experiment_id='Control')
    summary, transitions = stability(scores)
    first = summary.iloc[0]
    assert first.largest_adjacent_regression == first.max_drawdown == .5
    assert first.drawdown_recovery_timestep == 30
    assert transitions.return_change.iloc[1] == -.5
    columns = dict(water_stress_days=4, total_drainage_mm=1, biomass_per_irrigation=.02,
                   common_reference_return=2, season='dry')
    final = pd.DataFrame([columns | dict(experiment_id='A', final_biomass_t_ha=3.98, total_irrigation_mm=100),
                          columns | dict(experiment_id='B', final_biomass_t_ha=3.50, total_irrigation_mm=101)])
    threshold = pd.DataFrame([columns | dict(
        experiment_id='moisture_threshold', final_biomass_t_ha=4., total_irrigation_mm=200)])
    result = water_tradeoffs(final, threshold, .99).query("season == 'dry'").set_index('experiment_id')
    assert result.loc['A', 'less_water_meets_retention']
    assert result.loc['A', 'biomass_difference_t_ha'] == pytest.approx(-.02)
    assert result.loc['B', 'dominated_by'] == 'A'


def test_missing_and_failed_suite_inputs_are_identified(tmp_path):
    write_json(tmp_path / 'suite.json', {
        'control': 'control', 'control_evaluation': 'batch',
        'variants': {'E1A': {'status': 'failed', 'error': 'simulation stopped'},
                     'E1B': {'status': 'complete'}},
        'stochastic': {'status': 'pending'},
    })
    _, runs, missing = suite_inputs(tmp_path)
    assert not runs
    assert missing['Control']['status'] == 'missing'
    assert missing['E1A']['error'] == 'simulation stopped'
    assert missing['E1B']['status'] == 'complete'
    assert missing['E3A']['status'] == 'missing'
    assert missing['baseline_stochastic']['status'] == 'pending'
