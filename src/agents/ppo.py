"""PPO configuration and checkpoint construction."""
from datetime import datetime, timezone
from inspect import signature
from pathlib import Path
from tempfile import mkdtemp

import torch.nn as nn
import yaml
from stable_baselines3 import PPO

from src.environment.weather import ROOT

DEFAULT_CONFIG = ROOT / 'configs/ppo.yaml'


def load_config(path=DEFAULT_CONFIG, *, timesteps=None, seed=None):
    config = yaml.safe_load(Path(path).read_text())
    if timesteps is not None:
        config['training']['total_timesteps'] = timesteps
    if seed is not None:
        config['experiment']['seed'] = seed

    if config['environment'] != {'split': 'train', 'n_envs': 1}:
        raise ValueError('Training requires one environment in the train split')
    agent = config['agent']
    if agent['algorithm'] != 'PPO' or agent['policy'] != 'MlpPolicy':
        raise ValueError('Stage 2 requires PPO with MlpPolicy')
    for key in ('total_timesteps', 'checkpoint_freq'):
        value = config['training'][key]
        if type(value) is not int or value <= 0:
            raise ValueError(f'{key} must be a positive integer')
    seed = config['experiment']['seed']
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32)')
    if any(type(config['logging'][key]) is not bool for key in
           ('tensorboard', 'episode_metrics', 'daily_trajectories', 'evaluation_trajectories')):
        raise ValueError('Logging flags must be booleans')
    return config


def make_model(config, env, tensorboard_log=None, resume=None):
    seed = config['experiment']['seed']
    device = config['experiment']['device']
    if resume is not None:
        model = PPO.load(resume, env=env, device=device, seed=seed,
                         tensorboard_log=tensorboard_log)
        if not hasattr(model, 'experiment_agent_config'):
            raise ValueError('Resume requires a checkpoint created by scripts/train.py')
        return model

    # Capture the SB3 constructor defaults alongside the YAML values.
    managed = {'env', 'policy', 'seed', 'device', 'tensorboard_log', '_init_setup_model'}
    defaults = {name: param.default for name, param in signature(PPO).parameters.items()
                if name not in managed and param.default is not param.empty}
    agent = defaults | config['agent']
    policy_kwargs = dict(agent['policy_kwargs'] or {})
    activation = policy_kwargs.setdefault('activation_fn', 'Tanh')
    activation_cls = getattr(nn, activation, None)
    if not isinstance(activation_cls, type) or not issubclass(activation_cls, nn.Module):
        raise ValueError(f'Unknown PyTorch activation: {activation!r}')
    agent['policy_kwargs'] = policy_kwargs

    kwargs = {key: value for key, value in agent.items() if key != 'algorithm'}
    kwargs['policy_kwargs'] = policy_kwargs | {'activation_fn': activation_cls}
    model = PPO(env=env, device=device, seed=seed, tensorboard_log=tensorboard_log, **kwargs)
    model.experiment_agent_config = agent
    return model


def new_directory(parent, name):
    if not name or Path(name).name != name or name in ('.', '..'):
        raise ValueError('Output name must be a single path component')
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return Path(mkdtemp(prefix=f'{name}_{stamp}_', dir=parent))


def save_checkpoint(model, directory):
    path = directory / f'model_{model.num_timesteps:06d}_steps.zip'
    model.save(path)
    return path
