"""Evaluate numbered checkpoints deterministically on all complete training seasons."""
import argparse
from pathlib import Path

from scripts.evaluate import evaluate
from src.agents.ppo import new_directory
from src.analysis.checkpoints import discover_checkpoints, read_json, training_seasons, write_json


def evaluate_checkpoints(run):
    run = Path(run)
    manifest = read_json(run / 'manifest.json')
    seasons = training_seasons(manifest)
    checkpoints = discover_checkpoints(run)
    batch = new_directory(run / 'rollouts', 'checkpoints')
    rollouts = []
    try:
        for step, checkpoint in checkpoints.items():
            for season in seasons:
                rollout = evaluate(checkpoint, season, seed=manifest['seed'], trajectories=True,
                                   output=batch, plot=False, experiment_id=manifest['run_id'],
                                   environment=manifest['environment'])
                metadata = read_json(rollout / 'manifest.json')
                if metadata['checkpoint_timestep'] != step:
                    raise ValueError(f'Checkpoint {checkpoint.name} contains the wrong timestep')
                rollouts.append(dict(checkpoint_timestep=step, season=season, directory=rollout.name))
            print(f'{step:,} steps: {len(seasons)} deterministic rollouts', flush=True)
    except BaseException as error:
        write_json(batch / 'failure.json', dict(error=str(error), completed_rollouts=rollouts))
        raise
    write_json(batch / 'manifest.json', dict(run_id=manifest['run_id'], seed=manifest['seed'],
                                            rollouts=rollouts))
    return batch


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    args = parser.parse_args()
    print(evaluate_checkpoints(args.run))
