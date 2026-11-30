"""Execute Stage 3.6 once or regenerate analysis from its frozen validation archive."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch

from scripts.evaluate import collect_episode, evaluate, save_rollout
from scripts.run_ppo_followup import snapshot
from scripts.train import git_commit
from scripts.validate_environment import POLICIES
from src.agents.ppo import new_directory
from src.analysis.checkpoints import read_json, write_json
from src.analysis.controlled import SEASONS, repo_path
from src.analysis.validation import (
    DEVELOPMENT, PROTOCOL, REGISTRY, SEASON, assert_validation_environment, candidate_inputs, digest,
    load_protocol, validation_only,
)
from src.environment import IrrigationEnv
from src.environment.weather import ROOT

VERIFICATION = ROOT / 'results/verification'
RESULTS = ROOT / 'results/comparisons'
DIAGNOSTIC_SOURCE = ROOT / 'scripts/validate_environment.py'


def archive_sources(development):
    paths = [ROOT / 'results' / name for name in ('experiments', 'suites', 'logs', 'plots', 'verification')]
    paths.extend(path for path in RESULTS.iterdir() if path.is_dir() and not path.name.startswith('stage_3_6_'))
    paths.append(development)
    return paths


def verify_archived_scope(paths):
    count = 0
    for path in {file for directory in paths for file in directory.rglob('manifest.json')}:
        info = read_json(path)
        if 'training_seasons' in info and set(info['training_seasons']) != set(SEASONS):
            raise ValueError(f'Unexpected archived training seasons in {path}')
        if 'split' in info and 'episode_days' in info:
            if info['split'] != 'train' or info['season'] not in SEASONS:
                raise ValueError(f'Unexpected prior policy rollout in {path}')
            count += 1
        if any(row['season'] not in SEASONS for row in info.get('rollouts', [])):
            raise ValueError(f'Unexpected prior checkpoint panel in {path}')
    baseline = read_json(VERIFICATION / 'manifest.json')
    if set(baseline['seasons']) != set(SEASONS) or baseline['held_out_seasons_simulated']:
        raise ValueError('Stage 1 diagnostic archive reports non-training rollout activity')
    return count


def diagnostic_rollout(policy, season, seed, environment, output):
    validation_only(season)
    env = IrrigationEnv(split='validation', reward_config=environment['reward'])
    try:
        rule = POLICIES[policy]
        days = collect_episode(env, season, seed, lambda obs, day: [
            2 * rule(obs, day) / env.max_irrigation_mm - 1])
    finally:
        env.close()
    metadata = dict(checkpoint=None, checkpoint_timestep=None, model_id=policy, experiment_id=policy,
                    environment=environment, season=season, split='validation', mode='deterministic', seed=seed)
    return save_rollout(days, metadata, output)


def run_validation(development, output):
    if any(output.glob('stage_3_6_validation_*/selection_protocol.yaml')):
        raise ValueError('This output already contains a frozen validation study. Use --analyze to regenerate it.')
    started = perf_counter()
    torch.set_num_threads(1)
    protocol = load_protocol()
    candidates, suite = candidate_inputs(development, protocol)
    archive = archive_sources(development)
    checked = verify_archived_scope(archive)
    archive_hashes = snapshot(archive)
    control = read_json(ROOT / candidates[0]['run'] / 'manifest.json')
    native_environments = {}
    for candidate in candidates:
        manifest = read_json(ROOT / candidate['run'] / 'manifest.json')
        environment = manifest['environment']
        key = candidate['experiment_id']
        if key not in native_environments:
            assert_validation_environment(manifest)
        native_environments[key] = environment
    reference = control['environment']
    verification = read_json(VERIFICATION / 'manifest.json')
    if (digest(DIAGNOSTIC_SOURCE) != verification['sha256'][repo_path(DIAGNOSTIC_SOURCE)] or
        tuple(POLICIES) != tuple(protocol['diagnostics']) or
        reference['reward'] != protocol['common_reference_reward'] or
        verification['packages']['aquacrop'] != control['dependencies']['aquacrop']):
        raise ValueError('Validation diagnostic rules or reward differ from the archived protocol')
    control_hashes = control['control_file_sha256'] | {
        reference['weather']: reference['weather_sha256'], repo_path(DIAGNOSTIC_SOURCE): digest(DIAGNOSTIC_SOURCE),
        repo_path(REGISTRY): digest(REGISTRY), repo_path(PROTOCOL): digest(PROTOCOL),
    }
    result = new_directory(output, 'stage_3_6_validation')
    print(f'Stage 3.6 directory: {result}', flush=True)
    protocol_path = result / 'selection_protocol.yaml'
    with protocol_path.open('xb') as stream:
        stream.write(PROTOCOL.read_bytes())
    write_json(result / 'archived_file_sha256.json', archive_hashes)
    inputs = dict(protocol_sha256=digest(protocol_path), frozen_at_utc=datetime.now(timezone.utc).isoformat(),
                  study_id=result.name, source_suite=repo_path(suite), development_comparison=repo_path(development),
                  archived_rollout_manifests_checked=checked, source_registry=repo_path(REGISTRY), candidates=candidates,
                  environment=reference, native_environments=native_environments, control_file_sha256=control_hashes,
                  git_commit=git_commit())
    write_json(result / 'frozen_inputs.json', inputs)

    season, seed = protocol['validation_season'], protocol['evaluation_seed']
    policies = {item['policy_id']: item for item in candidates}
    ledger = {policy: {'status': 'pending'} for policy in [*policies, *POLICIES]}
    ledger_path = result / 'evaluation_ledger.json'
    write_json(ledger_path, ledger)
    rollout_started = perf_counter()
    for key, record in ledger.items():
        try:
            if key in policies:
                candidate = policies[key]
                checkpoint = ROOT / candidate['checkpoint']
                if digest(checkpoint) != candidate['checkpoint_sha256']:
                    raise ValueError('Checkpoint file differs from the frozen input')
                rollout = evaluate(checkpoint, season, seed=seed, trajectories=True, plot=False,
                    experiment_id=key, environment=native_environments[candidate['experiment_id']],
                    verify_parameters=True, output=result / 'validation_rollouts')
            else:
                rollout = diagnostic_rollout(key, season, seed, reference, result / 'validation_rollouts')
            record.update(status='complete', directory=rollout.name,
                          sha256={file.name: digest(file) for file in rollout.iterdir() if file.is_file()})
        except Exception as error:
            record.update(status='failed', error=f'{type(error).__name__}: {error}')
        write_json(ledger_path, ledger)
        print(f"{key}: {record['status']}", flush=True)
    write_json(result / 'execution.json', dict(rollout_wall_seconds=perf_counter() - rollout_started,
        runtime_before_analysis_seconds=perf_counter() - started, evaluated_at_utc=datetime.now(timezone.utc).isoformat()))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', type=Path, default=DEVELOPMENT)
    parser.add_argument('--output', type=Path, default=RESULTS)
    parser.add_argument('--analyze', type=Path, help='Regenerate derived files from a completed validation directory')
    parser.add_argument('--skip-plots', action='store_true')
    args = parser.parse_args()
    from src.analysis.validation_outputs import analyze_validation
    result = args.analyze or run_validation(args.development.resolve(), args.output.resolve())
    print(analyze_validation(result, plots=not args.skip_plots))
