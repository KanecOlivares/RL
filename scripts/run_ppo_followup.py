"""Run the fixed Stage 3.4b and 3.5 training budgets from a Stage 3.4 archive."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import file_digest
from multiprocessing import get_context
import os
from pathlib import Path
from time import perf_counter
from traceback import format_exc

import torch
import yaml

from scripts.evaluate_checkpoints import evaluate_panel
from scripts.train import train
from src.agents.ppo import load_config, new_directory
from src.analysis.checkpoints import discover_checkpoints, read_json, write_json
from src.analysis.controlled import repo_path
from src.analysis.followup import (
    ARCHIVE, BUDGET, EXTENDED, RESTART_NOTE, SENSITIVITY_ARCHIVE, TRAINING_SEEDS, audit_followup,
    complete_archived_sensitivity, original_inputs, prepare_archive,
)
from src.environment.weather import ROOT


def one_thread():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def limit_threads():
    for variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                     'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[variable] = '1'
    torch.set_num_threads(1)


def snapshot(paths):
    files = {file for path in paths for file in path.rglob('*') if file.is_file()}
    result = {}
    for file in sorted(files):
        with file.open('rb') as stream:
            result[repo_path(file)] = file_digest(stream, 'sha256').hexdigest()
    return result


def run_job(config, parent, seed, continuation, output, audit_path):
    name = load_config(config)['experiment']['name']
    found = set(output.glob(f'{name}_*'))
    result = {}
    start = perf_counter()
    try:
        checkpoint = discover_checkpoints(parent)[BUDGET] if continuation else None
        run = train(config, resume=checkpoint, parent_experiment_id=parent.name if continuation else None,
                    output=output, plot=False)
        result['run'] = repo_path(run)
        batch = evaluate_panel(run, steps=EXTENDED if continuation else None)
        result['evaluation'] = repo_path(batch)
        integrity = audit_followup(run, batch, parent, seed, continuation=continuation)
        write_json(audit_path, integrity)
        result['audit'] = repo_path(audit_path)
        if not integrity['passed']:
            raise ValueError(f"Run audit failed: {integrity['discrepancies']}")
        result['status'] = 'complete'
    except Exception as error:
        result.update(status='failed', error=str(error), traceback=format_exc(),
            artifact_candidates=sorted(repo_path(path) for path in set(output.glob(f'{name}_*')) - found))
    return result | {'execution_wall_seconds': perf_counter() - start}


def run_suite(archive, *, output, suites, workers, sensitivity_archive=SENSITIVITY_ARCHIVE):
    limit_threads()
    runs = original_inputs(archive)
    suite = new_directory(suites, 'stage_3_followup')
    print(f'Suite ledger: {suite}', flush=True)
    ledger_path = suite / 'suite.json'
    started = perf_counter()
    ledger = dict(suite_id=suite.name, source_suite=repo_path(archive), workers=workers,
                  thread_limit_per_worker=1, started_at_utc=datetime.now(timezone.utc).isoformat(),
                  originals={key: dict(run=repo_path(run), evaluation=repo_path(batch))
                             for key, (run, batch) in runs.items()},
                  jobs={}, continuation_caveat=RESTART_NOTE)
    write_json(ledger_path, ledger)
    before = snapshot(run for run, _ in runs.values())
    archive_output = suite / 'archive_analysis'
    archive_output.mkdir()
    panel = prepare_archive(runs, archive_output)
    complete_archived_sensitivity(runs, archive_output, sensitivity_archive)
    ledger['archive_analysis_wall_seconds'] = perf_counter() - started
    ledger.update(archive_analysis=repo_path(archive_output), reference_observations=repo_path(panel),
                  sensitivity_archive=repo_path(sensitivity_archive),
                  reference_observations_sha256=snapshot([archive_output])[repo_path(panel)])
    print('Archived checkpoint analysis complete. Starting the twelve scheduled jobs.', flush=True)
    configs, audits = suite / 'configs', suite / 'audits'
    configs.mkdir()
    audits.mkdir()
    for seed in TRAINING_SEEDS:
        continuation = seed == 42
        for key, (parent, _) in runs.items():
            config = load_config(parent / 'config.yaml', seed=seed)
            tag = 'continuation' if continuation else f'seed_{seed}'
            config['experiment']['name'] += f'_stage3_{tag}'
            job = f'{key}_{seed}'
            path = configs / f'{job}.yaml'
            path.write_text(yaml.safe_dump(config, sort_keys=False))
            ledger['jobs'][job] = dict(status='pending', experiment_id=key, training_seed=seed,
                kind='continuation' if continuation else 'independent', config=repo_path(path),
                source_configuration=repo_path(parent / 'config.yaml'))
    write_json(ledger_path, ledger)
    run_started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'), initializer=one_thread) as pool:
        futures = {
            pool.submit(run_job, ROOT / job['config'], runs[job['experiment_id']][0], job['training_seed'],
                        job['kind'] == 'continuation', output, audits / f'{key}.json'): key
            for key, job in ledger['jobs'].items()
        }
        for future in as_completed(futures):
            key = futures[future]
            try:
                ledger['jobs'][key].update(future.result())
            except Exception as error:
                ledger['jobs'][key].update(status='failed', error=str(error), traceback=format_exc())
            print(f"{key}: {ledger['jobs'][key]['status']}", flush=True)
            write_json(ledger_path, ledger)
    ledger['training_evaluation_audit_wall_seconds'] = perf_counter() - run_started
    after = snapshot(run for run, _ in runs.values())
    ledger.update(source_files_checked=len(before), source_files_unchanged=before == after,
                  execution_wall_seconds=perf_counter() - started,
                  completed_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(suite / 'original_file_sha256.json', before)
    write_json(ledger_path, ledger)
    return suite


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--sensitivity-archive', type=Path, default=SENSITIVITY_ARCHIVE)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/experiments')
    parser.add_argument('--suites', type=Path, default=ROOT / 'results/suites')
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    print(run_suite(args.archive, output=args.output.resolve(), suites=args.suites.resolve(), workers=args.workers,
                    sensitivity_archive=args.sensitivity_archive))
