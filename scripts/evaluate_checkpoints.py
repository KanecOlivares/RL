"""Evaluate numbered checkpoints deterministically on all complete training seasons."""
import argparse
from pathlib import Path

from scripts.evaluate import evaluate
from src.agents.ppo import new_directory
from src.analysis.checkpoints import discover_checkpoints, read_json, training_seasons, write_json


def evaluate_panel(run, *, steps=None, seeds=None, deterministic=True, output=None):
    run = Path(run)
    manifest = read_json(run / 'manifest.json')
    seasons = training_seasons(manifest)
    checkpoints = discover_checkpoints(run)
    steps = tuple(checkpoints) if steps is None else tuple(steps)
    seeds = (manifest['seed'],) if seeds is None else tuple(seeds)
    if not steps or len(set(steps)) != len(steps) or set(steps) - checkpoints.keys():
        raise ValueError('Evaluation requires distinct available checkpoints')
    if not seeds or len(set(seeds)) != len(seeds) or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError('Evaluation requires distinct valid seeds')
    mode = 'deterministic' if deterministic else 'stochastic'
    batch = new_directory(output or run / 'rollouts', 'checkpoints' if deterministic else 'stochastic_checkpoints')
    rollouts = []
    try:
        for step in steps:
            for season in seasons:
                for seed in seeds:
                    checkpoint = checkpoints[step]
                    rollout = evaluate(checkpoint, season, deterministic=deterministic, seed=seed,
                                       trajectories=True, output=batch, plot=False, experiment_id=manifest['run_id'],
                                       environment=manifest['environment'])
                    metadata = read_json(rollout / 'manifest.json')
                    if metadata['checkpoint_timestep'] != step:
                        raise ValueError(f'Checkpoint {checkpoint.name} contains the wrong timestep')
                    rollouts.append(dict(checkpoint_timestep=step, season=season, seed=seed, directory=rollout.name))
            label = manifest.get('experiment_name', manifest['run_id'])
            print(f'{label} · {step:,} steps · {len(seasons) * len(seeds)} {mode} rollouts', flush=True)
    except BaseException as error:
        write_json(batch / 'failure.json', dict(error=str(error), completed_rollouts=rollouts))
        raise
    write_json(batch / 'manifest.json', dict(run_id=manifest['run_id'], seed=seeds[0],
                                            mode=mode, seeds=seeds, checkpoints=steps, rollouts=rollouts))
    return batch


def evaluate_checkpoints(run):
    return evaluate_panel(run)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    args = parser.parse_args()
    print(evaluate_checkpoints(args.run))
