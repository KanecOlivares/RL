"""Daily irrigation control without future weather in observations."""
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import yaml
from .aquacrop_adapter import AquaCropAdapter
from .weather import ROOT, validate_weather, complete_seasons


def reward_components(change, actual, fraction, maximum, config):
    stress = float(np.clip(((1 - fraction) - config['stress_threshold']) /
                           (1 - config['stress_threshold']), 0, 1))
    growth = config['growth_weight'] * change / config['biomass_scale_t_ha']
    irrigation = config['irrigation_weight'] * actual / maximum
    penalty = config['stress_weight'] * stress
    return dict(growth_reward=float(growth), irrigation_penalty=float(irrigation),
                stress_penalty=float(penalty), water_stress=stress,
                total_reward=float(growth - irrigation - penalty))


class IrrigationEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, weather_path=None, split='train', config_path=None,
                 crop_config_path=None, max_irrigation_mm=None, max_episode_days=None,
                 reward_config=None):
        super().__init__()
        config = yaml.safe_load(Path(config_path or ROOT / 'configs/environment.yaml').read_text())
        self.max_irrigation_mm = float(max_irrigation_mm if max_irrigation_mm is not None
                                       else config['max_irrigation_mm'])
        self.max_episode_days = max_episode_days if max_episode_days is not None else config['max_episode_days']
        if not isinstance(self.max_episode_days, int) or not 1 <= self.max_episode_days <= 120:
            raise ValueError('max_episode_days must be an integer between 1 and 120')
        if not np.isfinite(self.max_irrigation_mm) or self.max_irrigation_mm <= 0:
            raise ValueError('max_irrigation_mm must be finite and positive')
        self.reward_config = config['reward'] | (reward_config or {})
        if set(self.reward_config) != {'growth_weight', 'irrigation_weight', 'stress_weight',
                                      'biomass_scale_t_ha', 'stress_threshold'}:
            raise ValueError('Unknown reward configuration key')
        if not all(np.isfinite(v) and v >= 0 for v in self.reward_config.values()):
            raise ValueError('Reward configuration must be finite and nonnegative')
        if self.reward_config['biomass_scale_t_ha'] <= 0 or self.reward_config['stress_threshold'] >= 1:
            raise ValueError('Biomass scale must be positive and stress threshold below 1')
        self.crop_parameters = yaml.safe_load(Path(crop_config_path or ROOT / 'configs/crop.yaml').read_text())['parameters']
        self.weather = validate_weather(pd.read_csv(weather_path or ROOT / 'data/processed/weather.csv'))
        available, self.excluded_seasons = complete_seasons(self.weather)
        if split not in available or not available[split]:
            raise ValueError(f'No complete seasons for split {split!r}')
        self.split, self.seasons = split, tuple(available[split])
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, -np.inf, 0, 0], dtype=np.float32),
            high=np.array([1, 1, 1, np.inf, np.inf, np.inf], dtype=np.float32),
            dtype=np.float32)
        self.adapter = None
        self.done = True

    def _observation(self, state, weather):
        obs = np.array([state['soil_water_fraction'], self.day / 120,
            state['canopy_cover'], (weather.MinTemp + weather.MaxTemp) / 80,
            weather.Precipitation / 20, weather.ReferenceET / 10], dtype=np.float32)
        if not np.isfinite(obs).all() or not self.observation_space.contains(obs):
            raise RuntimeError(f'Invalid simulator observation: {obs}')
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if set(options) - {'season'}:
            raise ValueError('Only the season reset option is supported')
        season = options.get('season')
        if season is None:
            season = str(self.np_random.choice(self.seasons))
        if season not in self.seasons:
            raise ValueError(f'Season {season!r} is unavailable in {self.split}: {self.seasons}')
        self.season = season
        self.start = pd.Timestamp(int(season[:4]), 11, 1)
        self.adapter = AquaCropAdapter(self.weather, self.start, self.max_episode_days,
                                      self.crop_parameters, self.max_irrigation_mm)
        self.day, self.cumulative_irrigation_mm, self.biomass = 0, 0.0, 0.0
        self.done = False
        self.season_weather = self.weather.set_index('Date')
        weather = self.season_weather.loc[self.start - pd.Timedelta(days=1)]
        state = self.adapter.state()
        info = self._info(state, weather, self.start - pd.Timedelta(days=1), 0, 0, 0, 0, None)
        return self._observation(state, weather), info

    def _info(self, state, weather, date, requested, actual, change, drainage, reason):
        return state | dict(date=date.strftime('%Y-%m-%d'), season=self.season, split=self.split,
            day=self.day, requested_irrigation_mm=requested, actual_irrigation_mm=actual,
            cumulative_irrigation_mm=self.cumulative_irrigation_mm,
            precipitation_mm=float(weather.Precipitation), reference_et_mm=float(weather.ReferenceET),
            biomass_change_t_ha=change, drainage_mm=drainage, termination_reason=reason,
            **reward_components(change, actual, state['soil_water_fraction'],
                                self.max_irrigation_mm, self.reward_config))

    def step(self, action):
        if self.done or self.adapter is None:
            raise RuntimeError('Call reset before stepping a new or completed episode')
        action = np.asarray(action, dtype=float)
        if action.shape != (1,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError('Action must have shape (1,), be finite, and lie in [-1, 1]')
        requested = float((action[0] + 1) / 2 * self.max_irrigation_mm)
        date = self.start + pd.Timedelta(days=self.day)
        state = self.adapter.advance(requested)
        self.day += 1
        actual = state.pop('actual_irrigation_mm')
        drainage = state.pop('drainage_mm')
        terminated = state.pop('natural_completion')
        finished = state.pop('model_finished')
        reason = state.pop('termination_reason')
        truncated = self.day >= self.max_episode_days and not terminated
        if truncated:
            reason = 'time_limit'
        elif finished and not terminated:
            terminated, reason = True, 'simulation_complete'
        self.done = terminated or truncated
        change = state['biomass_t_ha'] - self.biomass
        self.biomass = state['biomass_t_ha']
        self.cumulative_irrigation_mm += actual
        weather = self.season_weather.loc[date]
        info = self._info(state, weather, date, requested, actual, change, drainage, reason)
        if not np.isfinite(info['total_reward']):
            raise RuntimeError('Nonfinite reward from simulator')
        return self._observation(state, weather), info['total_reward'], terminated, truncated, info

    def close(self):
        self.adapter = None
        self.done = True
