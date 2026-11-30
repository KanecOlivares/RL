"""Compare deterministic evaluations by experiment, weather season, and training seed."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import yaml

from src.agents.ppo import new_directory
from src.analysis.checkpoints import load_evaluations, read_json
from src.analysis.learning import METRICS, with_efficiency
from src.analysis.statistics import aggregate_experiments


def compare(runs, output):
    frames, definitions = [], {}
    for run in map(Path, runs):
        manifest = read_json(run / 'manifest.json')
        config = yaml.safe_load((run / 'config.yaml').read_text())
        definition = dict(ppo=config['agent'], environment=manifest['environment'],
                          environment_source=manifest.get('control_file_sha256'),
                          dependencies=manifest['dependencies'],
                          starting_timestep=manifest['starting_timestep'],
                          training_budget=manifest['requested_timesteps'], resumed=manifest['resumed_from'])
        key = sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()
        definitions[key] = definition
        _, episodes, _ = load_evaluations(run)
        frames.append(with_efficiency(episodes).assign(configuration=key, training_seed=manifest['seed']))
    episodes = pd.concat(frames, ignore_index=True)
    by_season, by_seed = aggregate_experiments(episodes, METRICS)
    directory = new_directory(output, 'experiment_comparison')
    episodes.to_csv(directory / 'checkpoint_season_rows.csv', index=False)
    by_season.to_csv(directory / 'season_variability.csv', index=False)
    by_seed.to_csv(directory / 'seed_variability.csv', index=False)
    (directory / 'configurations.json').write_text(json.dumps(definitions, indent=2) + '\n')
    return directory


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--runs', nargs='+', type=Path)
    source.add_argument('--suite', type=Path, help='Compare the archived Stage 3.4 suite')
    parser.add_argument('--output', type=Path, default=Path('results/comparisons'))
    parser.add_argument('--biomass-retention', type=float, default=.99)
    parser.add_argument('--skip-plots', action='store_true')
    args = parser.parse_args()
    if args.suite is not None:
        from src.analysis.controlled_comparison import compare_suite
        print(compare_suite(args.suite, args.output, threshold=args.biomass_retention, plots=not args.skip_plots))
    else:
        print(compare(args.runs, args.output))
