"""Run the seven Stage 3.4 variants and the baseline stochastic diagnostic."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from traceback import format_exc

from scripts.evaluate_checkpoints import evaluate_checkpoints, evaluate_panel
from scripts.train import train
from src.agents.ppo import new_directory
from src.analysis.checkpoints import read_json, write_json
from src.analysis.controlled import CONTROL, STOCHASTIC_SEEDS, STOCHASTIC_STEPS, VARIANTS, planned_config, repo_path, verify_run
from src.environment.weather import ROOT


def run_variant(experiment_id, config, control, output):
    previous = set(output.glob(f'ppo_{VARIANTS[experiment_id][0]}_*'))
    record = {'status': 'failed', 'config': repo_path(config)}
    started = perf_counter()
    try:
        run = train(config, output=output, plot=False)
        record['run'] = repo_path(run)
        verify_run(run, control, experiment_id)
        batch = evaluate_checkpoints(run)
        record.update(status='complete', evaluation=repo_path(batch))
    except Exception as error:
        record.update(error=str(error), traceback=format_exc(),
                      artifact_candidates=sorted(repo_path(path) for path in
                                                 set(output.glob(f'ppo_{VARIANTS[experiment_id][0]}_*')) - previous))
    return record | {'execution_wall_seconds': perf_counter() - started}


def run_suite(control, *, output, suites, workers):
    control, output = Path(control).resolve(), Path(output).resolve()
    verify_run(control, control, 'Control')
    configs = {experiment_id: planned_config(experiment_id)[0] for experiment_id in VARIANTS}
    control_batches = sorted((control / 'rollouts').glob('checkpoints_*/manifest.json'))
    if not control_batches or len(read_json(control_batches[-1])['rollouts']) != 33:
        raise ValueError('A complete archived deterministic control panel is required')
    suite = new_directory(suites, 'stage_3_4')
    ledger = suite / 'suite.json'
    record = {
        'suite_id': suite.name, 'started_at_utc': datetime.now(timezone.utc).isoformat(), 'workers': workers,
        'control': repo_path(control), 'control_evaluation': repo_path(control_batches[-1].parent),
        'variants': {key: {'status': 'pending', 'config': repo_path(path)} for key, path in configs.items()},
        'stochastic': {'status': 'pending', 'seeds': STOCHASTIC_SEEDS, 'checkpoints': STOCHASTIC_STEPS},
    }
    started = perf_counter()
    write_json(ledger, record)
    print(f'Suite ledger: {suite}', flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        tasks = {pool.submit(run_variant, key, path, control, output): key for key, path in configs.items()}
        # Queue the fixed-policy diagnostic independently of training RNG streams.
        diagnostic = pool.submit(evaluate_panel, control, steps=STOCHASTIC_STEPS, seeds=STOCHASTIC_SEEDS,
                                 deterministic=False, output=suite / 'rollouts')
        for task in as_completed([*tasks, diagnostic]):
            if task is diagnostic:
                try:
                    record['stochastic'].update(status='complete', evaluation=repo_path(task.result()))
                except Exception as error:
                    record['stochastic'].update(status='failed', error=str(error))
                print(f"Baseline stochastic diagnostic: {record['stochastic']['status']}", flush=True)
            else:
                key = tasks[task]
                try:
                    record['variants'][key] = task.result()
                except Exception as error:
                    record['variants'][key].update(status='failed', error=str(error))
                print(f"{key}: {record['variants'][key]['status']}", flush=True)
            write_json(ledger, record)
    record['execution_wall_seconds'] = perf_counter() - started
    record['completed_at_utc'] = datetime.now(timezone.utc).isoformat()
    write_json(ledger, record)
    return suite


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, default=CONTROL)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/experiments')
    parser.add_argument('--suites', type=Path, default=ROOT / 'results/suites')
    parser.add_argument('--workers', type=int, choices=range(1, 8), default=1)
    args = parser.parse_args()
    print(run_suite(args.control, output=args.output, suites=args.suites, workers=args.workers))
