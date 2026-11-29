import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env as gym_check
from stable_baselines3.common.env_checker import check_env as sb3_check
from src.environment import IrrigationEnv
from src.environment.irrigation_env import reward_components
from src.environment.weather import ROOT, RAW, preprocess, complete_seasons, validate_weather

SEASON = {'season': '2021-2022'}


def test_checkers():
    env = IrrigationEnv()
    gym_check(env, skip_render_check=True)
    sb3_check(env)
    env.close()


@pytest.mark.parametrize('action,mm', [(-1, 0), (0, 10), (1, 20)])
def test_actions_and_daily_observations(action, mm):
    env = IrrigationEnv()
    obs, info = env.reset(seed=2, options=SEASON)
    assert obs.shape == (6,) and obs.dtype == np.float32 and obs[0] == 1
    assert info['date'] == '2021-10-31' and info['biomass_t_ha'] == 0
    for day in range(1, 4):
        obs, reward, _, _, info = env.step([action])
        assert env.observation_space.contains(obs)
        assert info['requested_irrigation_mm'] == mm
        assert info['actual_irrigation_mm'] == mm
        assert info['cumulative_irrigation_mm'] == mm * day
        assert info['day'] == day
        assert info['date'] == f'2021-11-{day:02}'
        assert obs[1] == np.float32(day / 120)
        date = pd.Timestamp(info['date'])
        w = env.weather.set_index('Date').loc[date]
        np.testing.assert_allclose(obs[3:], [(w.MinTemp+w.MaxTemp)/80, w.Precipitation/20, w.ReferenceET/10])
        assert np.isfinite(reward)


@pytest.mark.parametrize('action', [[], [0, 1], [[0]], [np.nan], [np.inf], [1.01], [-1.01], 0])
def test_invalid_actions(action):
    env = IrrigationEnv()
    env.reset(options=SEASON)
    with pytest.raises(ValueError):
        env.step(action)
    assert env.day == 0


def test_reward_formula_and_configuration():
    env = IrrigationEnv(reward_config={'growth_weight': 2.0})
    c = reward_components(.05, 10, .35, 20, env.reward_config)
    assert c['growth_reward'] == pytest.approx(1)
    assert c['irrigation_penalty'] == pytest.approx(.05)
    assert c['water_stress'] == pytest.approx(.5)
    assert c['stress_penalty'] == pytest.approx(.1)
    assert c['total_reward'] == pytest.approx(.85)
    for kw in [{'stress_threshold': 1}, {'biomass_scale_t_ha': 0}, {'growth_weight': np.nan}]:
        with pytest.raises(ValueError):
            IrrigationEnv(reward_config=kw)


@pytest.mark.parametrize('action', [-1, 0, 1])
def test_full_episode_and_repeatability(action):
    a, b = IrrigationEnv(), IrrigationEnv()
    np.testing.assert_array_equal(a.reset(seed=12)[0], b.reset(seed=12)[0])
    for day in range(120):
        oa, ra, ta, xa, ia = a.step([action])
        ob, rb, tb, xb, ib = b.step([action])
        np.testing.assert_array_equal(oa, ob)
        assert (ra, ta, xa, ia) == (rb, tb, xb, ib)
        assert np.isfinite(oa).all() and np.isfinite(ra)
        assert a.observation_space.contains(oa)
        assert ra == pytest.approx(ia['growth_reward'] - ia['irrigation_penalty'] - ia['stress_penalty'])
        if ta or xa:
            break
    assert ta or xa
    assert ta and not xa  # default crop naturally completes within the time limit
    assert ia['termination_reason'] in ('maturity', 'crop_dead', 'harvest')
    with pytest.raises(RuntimeError):
        a.step([action])
    obs, info = a.reset(seed=12)
    assert obs[0] == 1 and obs[1] == 0 and info['cumulative_irrigation_mm'] == 0
    assert info['biomass_t_ha'] == 0


def test_time_limit_and_close():
    e = IrrigationEnv(max_episode_days=3, max_irrigation_mm=12)
    with pytest.raises(RuntimeError):
        e.step([0])
    e.reset(options=SEASON)
    for _ in range(3):
        _, _, terminated, truncated, info = e.step([1])
    assert not terminated and truncated and info['termination_reason'] == 'time_limit'
    assert info['actual_irrigation_mm'] == 12
    e.close()
    with pytest.raises(RuntimeError):
        e.step([0])
    e.reset(options=SEASON)


def test_splits_and_seed_selection():
    envs = [IrrigationEnv(split=s) for s in ['train', 'validation', 'test']]
    sets = [set(e.seasons) for e in envs]
    assert all(not sets[i] & sets[j] for i in range(3) for j in range(i))
    assert sets[0] == {'2021-2022', '2022-2023', '2023-2024'}
    # Do not simulate held-out seasons during environment development.
    for season in ['2020-2021', '2024-2025', '2025-2026']:
        with pytest.raises(ValueError):
            envs[0].reset(options={'season': season})
    for seed in range(5):
        _, info = envs[0].reset(seed=seed)
        assert info['season'] in sets[0]


def test_no_future_weather_leakage(tmp_path):
    a = IrrigationEnv()
    weather = a.weather.copy()
    weather.loc[weather.Date >= '2021-11-02', ['MinTemp', 'MaxTemp', 'Precipitation', 'ReferenceET']] = [5, 35, 5, 8]
    path = tmp_path / 'weather.csv'
    weather.to_csv(path, index=False)
    b = IrrigationEnv(weather_path=path)
    np.testing.assert_array_equal(a.reset(options=SEASON)[0], b.reset(options=SEASON)[0])
    np.testing.assert_array_equal(a.step([0])[0], b.step([0])[0])
    assert not np.array_equal(a.step([0])[0], b.step([0])[0])


def test_irrigation_changes_state():
    a, b = IrrigationEnv(), IrrigationEnv()
    a.reset(options=SEASON)
    b.reset(options=SEASON)
    for _ in range(10):
        dry = a.step([-1])[-1]
        wet = b.step([1])[-1]
    assert wet['soil_water_fraction'] > dry['soil_water_fraction']
    assert wet['drainage_mm'] > dry['drainage_mm']


def test_preprocessing_and_quality(tmp_path):
    original = RAW.read_bytes()
    report = preprocess(output=tmp_path)
    assert RAW.read_bytes() == original
    assert report['rows_raw'] == 2523 and report['rows_processed'] == 2518
    assert report['excluded_seasons']['2020-2021'] == ['2020-12-02']
    w = validate_weather(pd.read_csv(tmp_path / 'weather.csv'))
    assert complete_seasons(w)[0] == report['seasons']
    assert w.Date.is_monotonic_increasing
    with pytest.raises(ValueError):
        validate_weather(pd.concat([w, w.iloc[[0]]]))
    w.loc[0, 'MinTemp'] = np.nan
    with pytest.raises(ValueError):
        validate_weather(w)


def test_zero_et_and_duplicates(tmp_path):
    raw = pd.read_csv(RAW, skipinitialspace=True)
    raw.loc[0, 'eto_pen_mon'] = 0
    path = tmp_path / 'raw.csv'
    raw.to_csv(path, index=False)
    report = preprocess(path, tmp_path / 'out')
    assert report['et_floor_dates'] == ['2020-01-01']
    assert pd.read_csv(tmp_path / 'out/weather.csv').ReferenceET.iloc[0] == .1
    pd.concat([raw, raw.iloc[[0]]]).to_csv(path, index=False)
    with pytest.raises(ValueError):
        preprocess(path, tmp_path / 'out')


def test_full_120_day_truncation(tmp_path):
    import yaml
    config = yaml.safe_load((ROOT / 'configs/crop.yaml').read_text())
    config['parameters'].update(MaturityCD=150, SenescenceCD=140, YldFormCD=130)
    path = tmp_path / 'crop.yaml'
    path.write_text(yaml.safe_dump(config))
    e = IrrigationEnv(crop_config_path=path)
    e.reset(options=SEASON)
    for day in range(120):
        _, _, terminated, truncated, info = e.step([0])
        if terminated or truncated:
            break
    assert info['day'] == 120
    assert truncated and not terminated
    assert info['termination_reason'] == 'time_limit'
