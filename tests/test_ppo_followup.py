from itertools import product

import numpy as np
import pandas as pd
import pytest
import torch

from src.analysis.controlled import SEASONS
from src.analysis.convergence import (
    INTERVAL, convergence_summary, convergence_windows, policy_difference, reference_panel, relative_range,
    trajectory_difference,
)
from src.analysis.followup import BUDGET, equal_state
from src.analysis.followup_tables import (
    OUTCOME_METRICS, diagnostic_selection, matched_outcomes, seed_outcomes, seed_statistics,
)
from src.analysis.sensitivity import BEFORE


def test_relative_range_and_sustained_convergence():
    assert relative_range([-2, -2, -2, -2]) == (0., 'defined')
    assert relative_range([0, 0, 0, 0]) == (0., 'near_zero_flat')
    value, status = relative_range([1, -1, 1, -1])
    assert np.isnan(value) and status == 'near_zero_nonflat'
    assert relative_range([10, 10, 10, 12])[0] == pytest.approx(2 / 10.5)

    steps = np.arange(10) * INTERVAL
    episodes = pd.DataFrame(dict(season=SEASONS[0], checkpoint_timestep=steps, common_reference_return=10,
        total_irrigation_mm=100, final_biomass_t_ha=3))
    changes = pd.DataFrame([dict(season=season, checkpoint_timestep=step, mae_mm=.1,
                                 left_only_days=0, right_only_days=0)
                            for season, step in product([SEASONS[0], 'mean'], steps[1:])])
    changes.loc[changes.checkpoint_timestep.eq(steps[4]), 'mae_mm'] = .5
    trajectory = changes.copy()
    trajectory.loc[trajectory.checkpoint_timestep.eq(steps[-1]), 'left_only_days'] = 1
    windows = convergence_windows(episodes, changes, trajectory, boundary=steps[4])
    assert windows.query("end_timestep == @steps[4]").passes.sum() == 6
    assert windows.query("end_timestep == @steps[5]").crosses_resumption.all()
    summary = convergence_summary(windows).query("season == 'mean'").set_index('criterion')
    assert summary.loc['policy', 'first_pass_end'] == steps[3]
    assert summary.loc['policy', 'regression_ends'] == str(steps[4])
    assert summary.loc['policy', 'sustained_first_pass_end'] == steps[7]
    assert not summary.loc['trajectory', 'final_pass']


def test_frozen_panel_and_policy_prediction_pairing():
    daily = pd.DataFrame([dict(season=season, day=day, checkpoint_timestep=0, run_id='original', date=str(day),
                               **{name: day / 120 for name in BEFORE})
                          for season, day in product(SEASONS, range(1, 101))])
    panel = reference_panel(daily, 100)
    pd.testing.assert_frame_equal(panel, reference_panel(daily.sample(frac=1, random_state=42), 100))
    assert set(panel.reference_season) == set(SEASONS)
    assert set(panel.stage) == {'early', 'middle', 'late'}
    left = panel.assign(predicted_irrigation_mm=0.)
    right = panel.assign(predicted_irrigation_mm=np.arange(len(panel), dtype=float)).iloc[::-1]
    difference = policy_difference(left, right)[0]
    assert difference['max_mm'] == len(panel) - 1
    assert difference['median_mm'] == pytest.approx((len(panel) - 1) / 2)
    with pytest.raises(ValueError, match='same frozen observations'):
        policy_difference(left, right.iloc[1:])
    with pytest.raises(ValueError, match='vectors must agree'):
        policy_difference(left, right.assign(**{BEFORE[0]: -1.}))


def test_trajectory_alignment_reports_missing_days():
    left = pd.DataFrame(dict(season=SEASONS[0], date=['a', 'b', 'd'], actual_irrigation_mm=[3, 2, 7]))
    right = pd.DataFrame(dict(season=SEASONS[0], date=['c', 'a', 'b'], actual_irrigation_mm=[50, 1, 4]))
    result = trajectory_difference(left, right)[0]
    assert result['left_only_days'] == result['right_only_days'] == 1
    assert result['n'] == 2 and result['mae_mm'] == 2


def test_equal_budget_seed_statistics_and_matched_seasons():
    rows = []
    for experiment, seed, season in product(['Control', 'E2B'], [42, 123, 456], SEASONS):
        value = {42: 1, 123: 2, 456: 3}[seed] + SEASONS.index(season) + (experiment == 'E2B')
        rows.append(dict(experiment_id=experiment, training_seed=seed, season=season, checkpoint_timestep=BUDGET,
                         run_id=f'{experiment}-{seed}', **dict.fromkeys(OUTCOME_METRICS, float(value))))
    episodes = pd.DataFrame(rows)
    final, seasons, _ = seed_outcomes(episodes)
    metric = 'common_reference_return'
    stats = seed_statistics(final, ['experiment_id'], [metric]).set_index('experiment_id')
    assert stats.loc['Control', ['training_seed_count', 'mean', 'sample_sd', 'range']].tolist() == [3, 3, 1, 2]
    assert matched_outcomes(seasons, [metric]).absolute_change.eq(1).all()
    optional = seasons.assign(recovery=None)
    assert matched_outcomes(optional, ['recovery']).percentage_change.isna().all()
    with pytest.raises(ValueError, match='matching seasons'):
        seed_outcomes(episodes.iloc[:-1])
    extended = episodes.copy()
    extended.loc[0, 'checkpoint_timestep'] = 2 * BUDGET
    with pytest.raises(ValueError, match='equal'):
        seed_outcomes(extended)


def test_optimizer_state_comparison_checks_adam_moments():
    left = {'state': {0: {'step': torch.tensor(4), 'exp_avg': torch.ones(2)}}, 'param_groups': [{'lr': .001}]}
    assert equal_state(left, left)
    right = left | {'state': {0: left['state'][0] | {'exp_avg': torch.zeros(2)}}}
    assert not equal_state(left, right)


def test_stochastic_diagnostic_selection_respects_run_boundary():
    transitions = pd.DataFrame(dict(reward_basis='common_reference_return', season=SEASONS[0],
        checkpoint_timestep=[BUDGET - INTERVAL, BUDGET, BUDGET + INTERVAL, BUDGET + 2 * INTERVAL],
        return_change=[-8., 1., -3., 2.]))
    selected = diagnostic_selection(transitions, continuation=True)
    assert selected['focal_timestep'] == BUDGET + INTERVAL
    assert selected['checkpoints'] == [BUDGET, BUDGET + INTERVAL, BUDGET + 2 * INTERVAL]
    assert diagnostic_selection(transitions.iloc[-1:], continuation=True) is None
