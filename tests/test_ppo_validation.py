import json

import numpy as np
import pandas as pd
import pytest

from scripts.run_ppo_validation import diagnostic_rollout, verify_archived_scope
from src.analysis.controlled_metrics import scored_episodes
from src.analysis.followup_tables import seed_statistics
from src.analysis.learning import with_efficiency
from src.analysis.validation import (
    CONFIGURATIONS, DEVELOPMENT, SEASON, InvalidBiomassReference, candidate_inputs, digest,
    load_protocol, rank_configurations, retention_and_eligibility, validation_only, verify_candidate,
)
from src.analysis.validation_outputs import verify_hashes
from src.environment.weather import ROOT


@pytest.fixture
def protocol():
    return load_protocol()


def policy_results():
    rows = [dict(experiment_id=key, training_seed=seed, final_biomass_t_ha=3.8, valid_episode=True,
                 total_irrigation_mm=200 + offset + i, common_reference_return=35.)
            for i, key in enumerate(CONFIGURATIONS) for offset, seed in enumerate((42, 123, 456))]
    return pd.DataFrame(rows + [dict(experiment_id='moisture_threshold', training_seed=None,
                                   valid_episode=True, final_biomass_t_ha=4.)])


def test_only_designated_validation_season(tmp_path):
    validation_only(SEASON)
    for season in ('2023-2024', '2025-2026'):
        with pytest.raises(ValueError, match='designated validation season'):
            diagnostic_rollout('fixed_schedule', season, 42, None, tmp_path)
    assert not list(tmp_path.iterdir())


def test_resolve_only_independent_equal_budget_archived_checkpoints(protocol):
    candidates, suite_path = candidate_inputs(DEVELOPMENT, protocol)
    assert len(candidates) == 9
    assert {item['experiment_id'] for item in candidates} == set(CONFIGURATIONS)
    for item in candidates:
        path = ROOT / item['checkpoint']
        assert path.name == 'model_102400_steps.zip'
        assert item['checkpoint_sha256'] == digest(path)
        assert 'continuation' not in item['run']
        assert item['effective_training_configuration']['training']['total_timesteps'] == 102400
    suite = json.loads(suite_path.read_text())
    control = ROOT / suite['originals']['Control']['run']
    resumed = ROOT / suite['jobs']['Control_42']['run']
    with pytest.raises(ValueError, match='independent 102,400-step run'):
        verify_candidate(resumed, 'Control', 42, protocol, control, control)


def test_retention_eligibility_checks_every_seed(protocol):
    rows = policy_results()
    rows.loc[rows.experiment_id.eq('E1B'), 'final_biomass_t_ha'] = [3.79, 4.2, 4.2]
    rows.loc[rows.experiment_id.eq('E1C') & rows.training_seed.eq(123), 'valid_episode'] = False
    retention, eligibility = retention_and_eligibility(rows, protocol)
    assert retention.query("experiment_id == 'Control'").biomass_retention_percent.tolist() == [95.] * 3
    reasons = eligibility.set_index('experiment_id').eligibility_reason.to_dict()
    assert reasons == dict(Control='eligible', E1B='biomass_below_minimum', E1C='incomplete_or_invalid_seed_evaluation')
    ranking, _ = rank_configurations(eligibility, protocol['irrigation_tie_absolute_tolerance_mm'])
    assert ranking.loc[ranking['rank'].eq(1), 'experiment_id'].tolist() == ['Control']


def test_no_eligible_and_invalid_threshold(protocol):
    rows = policy_results()
    rows.loc[rows.training_seed.notna(), 'final_biomass_t_ha'] = 3.7
    _, eligibility = retention_and_eligibility(rows, protocol)
    ranking, decisions = rank_configurations(eligibility, 1e-9)
    assert ranking['rank'].isna().all() and decisions == []
    for invalid in (0, np.nan, -1):
        changed = rows.copy()
        changed.loc[changed.experiment_id.eq('moisture_threshold'), 'final_biomass_t_ha'] = invalid
        with pytest.raises(InvalidBiomassReference):
            retention_and_eligibility(changed, protocol)


@pytest.mark.parametrize(('column', 'improved'), [
    ('minimum_biomass_retention_percent', 99.1), ('mean_common_reference_return', 35.1),
    ('irrigation_sample_sd_mm', .9),
])
def test_tie_breakers_in_order(column, improved):
    frame = pd.DataFrame(dict(experiment_id=['Control', 'E1B', 'E1C'], eligible=True,
        mean_irrigation_mm=[200., 200., 200. + .1e-9], minimum_biomass_retention_percent=99.,
        mean_common_reference_return=35., irrigation_sample_sd_mm=1.))
    ranking, decisions = rank_configurations(frame, 1e-9)
    assert ranking.experiment_id.iloc[0] == 'Control'
    assert any(item['rule'] == 'prefer_original_control' for item in decisions)
    frame.loc[frame.experiment_id.eq('E1C'), column] = improved
    ranking, decisions = rank_configurations(frame, 1e-9)
    assert ranking.experiment_id.iloc[0] == 'E1C'
    assert decisions[0]['rule'] == 'mean_irrigation_within_tolerance'
    assert any(item['rule'] == column for item in decisions)


def test_exact_variant_tie_without_control_is_unresolved():
    frame = pd.DataFrame(dict(experiment_id=['Control', 'E1B', 'E1C'], eligible=True,
        mean_irrigation_mm=[201., 200., 200.], minimum_biomass_retention_percent=99.,
        mean_common_reference_return=35., irrigation_sample_sd_mm=1.))
    ranking, _ = rank_configurations(frame, 1e-9)
    assert set(ranking.loc[ranking['rank'].eq(1), 'experiment_id']) == {'E1B', 'E1C'}


def test_seed_statistics_reference_reward_and_zero_efficiency(protocol):
    native = dict(max_irrigation_mm=20, reward=protocol['common_reference_reward'] | {'irrigation_weight': .5})
    reference = native | {'reward': protocol['common_reference_reward']}
    episodes = pd.DataFrame(dict(episode_id=[1, 2, 3], final_biomass_t_ha=1.,
                                 total_irrigation_mm=[0., 10., 20.], total_reward=[10., 9.75, 9.5]))
    days = episodes[['episode_id', 'total_irrigation_mm']].rename(columns={'total_irrigation_mm': 'actual_irrigation_mm'})
    days = days.assign(soil_water_fraction=.9, biomass_change_t_ha=1.)
    scored, _ = scored_episodes(episodes, days, ['episode_id'], native, reference)
    scored = with_efficiency(scored)
    assert scored.common_reference_return.tolist() == pytest.approx([10., 9.95, 9.9])
    assert np.isnan(scored.biomass_per_irrigation.iloc[0])
    stats = seed_statistics(scored.assign(experiment_id='E1C'), ['experiment_id'], ['total_irrigation_mm'])
    assert stats[['training_seed_count', 'mean', 'median', 'sample_sd', 'min', 'max', 'range']].iloc[0].tolist() == [
        3, 10, 10, 10, 0, 20, 20]


def test_archived_provenance_and_changes(tmp_path):
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(dict(split='train', season='2023-2024', episode_days=100)))
    frozen = {str(manifest): digest(manifest)}
    assert verify_archived_scope([tmp_path]) == 1
    assert verify_hashes(frozen) == []
    manifest.write_text(json.dumps(dict(split='validation', season=SEASON, episode_days=100)))
    assert verify_hashes(frozen) == [str(manifest)]
    with pytest.raises(ValueError, match='prior policy rollout'):
        verify_archived_scope([tmp_path])
