"""Stage 3.4 protocol and verification of the single-variable control."""
from copy import deepcopy
from pathlib import Path

import yaml

from src.agents.ppo import load_config
from src.analysis.checkpoints import discover_checkpoints, read_json
from src.environment.weather import ROOT

CONTROL = ROOT / 'results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa'
CONFIG_ROOT = ROOT / 'configs/experiments'
SEASONS = ('2021-2022', '2022-2023', '2023-2024')
STEPS = tuple(range(0, 102401, 10240))
STOCHASTIC_STEPS = (20480, 30720, 40960, 102400)
STOCHASTIC_SEEDS = (101, 202, 303, 404, 505)
SENSITIVITY_STEPS = (0, 20480, 51200, 102400)
VARIANTS = {
    'E1A': ('irrigation_weight_020', 'reward', 'irrigation_weight', .2),
    'E1B': ('irrigation_weight_030', 'reward', 'irrigation_weight', .3),
    'E1C': ('irrigation_weight_050', 'reward', 'irrigation_weight', .5),
    'E2A': ('gamma_095', 'agent', 'gamma', .95),
    'E2B': ('gamma_0999', 'agent', 'gamma', .999),
    'E3A': ('entropy_0001', 'agent', 'ent_coef', .001),
    'E3B': ('entropy_001', 'agent', 'ent_coef', .01),
}
EXPERIMENT_IDS = ('Control', *VARIANTS)


def repo_path(path):
    """Use relocatable paths for artifacts stored inside the repository."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def planned_config(experiment_id, path=None):
    name, section, key, value = VARIANTS[experiment_id]
    path = path or CONFIG_ROOT / 'stage_3_4' / f'{name}.yaml'
    baseline = load_config(CONFIG_ROOT / 'ppo_baseline_v1.yaml')
    expected = deepcopy(baseline)
    expected['experiment']['name'] = f'ppo_{name}'
    expected.setdefault(section, {})[key] = value
    if load_config(path) != expected:
        raise ValueError(f'{experiment_id} must change only {section}.{key} to {value} and its name')
    return path, expected


def verify_run(run, control, experiment_id):
    run, control = Path(run), Path(control)
    manifest = read_json(run / 'manifest.json')
    baseline = read_json(control / 'manifest.json')
    config = yaml.safe_load((run / 'config.yaml').read_text())
    expected = yaml.safe_load((control / 'config.yaml').read_text())
    env = deepcopy(baseline['environment'])
    if experiment_id == 'Control':
        archived = load_config(CONFIG_ROOT / 'ppo_baseline_v1.yaml')
        if any(config[key] != archived[key] for key in ('experiment', 'environment', 'training', 'logging')) or any(
            config['agent'].get(key) != value for key, value in archived['agent'].items()
        ):
            raise ValueError('Archived control does not match the original baseline configuration')
    else:
        _, planned = planned_config(experiment_id)
        _, section, key, value = VARIANTS[experiment_id]
        expected['experiment']['name'] = planned['experiment']['name']
        expected.setdefault(section, {})[key] = value
        if section == 'reward':
            env['reward'][key] = value
    checks = {
        'effective_configuration': config == expected and config['agent'] == manifest['effective_ppo'],
        'environment_and_reward': manifest['environment'] == env,
        'control_provenance': manifest['control_file_sha256'] == baseline['control_file_sha256'] and
        manifest['dependencies'] == baseline['dependencies'],
        'experiment_identity': manifest['experiment_name'] == config['experiment']['name'] and
        manifest['run_id'] == run.name,
        'fresh_seed_42_cpu': manifest['starting_timestep'] == 0 and manifest['resumed_from'] is None and
        manifest['seed'] == 42 and manifest['effective_device'] == 'cpu',
        'fixed_budget': manifest['requested_timesteps'] == manifest['actual_timesteps'] ==
        manifest['ending_timestep'] == STEPS[-1] and manifest['optimization_cycles'] == 100 and
        manifest['cumulative_optimization_epochs'] == 1000,
        'train_split_only': tuple(manifest['training_seasons']) == SEASONS,
        'complete_checkpoint_panel': tuple(discover_checkpoints(run)) == STEPS,
    }
    failures = [key for key, ok in checks.items() if not ok]
    if failures:
        raise ValueError(f'{experiment_id} failed verification: {", ".join(failures)}')
    return manifest, checks
