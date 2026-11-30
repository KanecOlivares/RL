"""Vary one observation at a time without stepping the simulator."""
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from src.agents.metrics import OBSERVATIONS
from src.analysis.behavior import FEATURES, stage
from src.analysis.statistics import correlation

BEFORE = [f'obs_before_{feature}' for feature in OBSERVATIONS]


def perturb(reference, dimension, values):
    values = np.asarray(values, dtype=np.float32)
    batch = np.repeat(np.asarray(reference, dtype=np.float32)[None, :], len(values), axis=0)
    batch[:, dimension] = values
    return batch


def irrigation_depth(action, maximum):
    return (np.clip(np.asarray(action, dtype=float), -1, 1) + 1) * maximum / 2


def select_references(evaluation, maturity_days):
    first = evaluation.checkpoint_timestep.min()
    selected = evaluation[evaluation.checkpoint_timestep == first].copy()
    selected['stage'] = stage(selected.day - 1, maturity_days)
    target = {phase: fraction * maturity_days for phase, fraction in
              [('early', 1/6), ('middle', 1/2), ('late', 5/6)]}
    rows = []
    for (season, phase), group in selected.groupby(['season', 'stage'], observed=True):
        day = group.assign(distance=(group.day - 1 - target[phase]).abs()).sort_values(['distance', 'day']).iloc[0]
        rows.append(dict(reference_id=f'{season}_{phase}', reference_season=season, stage=phase,
                         source_checkpoint=int(first), source_model_id=day.model_id, source_day=int(day.day),
                         source_episode_id=int(day.episode_id), source_date=day.date,
                         source_evaluation_seed=int(day.evaluation_seed),
                         **{column: float(day[column]) for column in BEFORE}))
    references = pd.DataFrame(rows)
    if len(references) != 3 * selected.season.nunique():
        raise ValueError('The earliest checkpoint requires a recorded state in each stage of each season')
    return references


def sensitivity_grids(training, grid_size):
    if grid_size < 2:
        raise ValueError('Sensitivity grid must contain at least two points')
    grids = {}
    for i, (feature, column) in enumerate(zip(OBSERVATIONS, BEFORE, strict=True)):
        bounds = (0, 1) if i < 3 else (training[column].min(), training[column].max())
        grids[feature] = np.linspace(*bounds, grid_size, dtype=np.float32)
    return grids


def sensitivity(checkpoints, training, evaluation, manifest, grid_size=50, *, references=None, grids=None):
    environment = manifest['environment']
    maximum = environment['max_irrigation_mm']
    if references is None:
        references = select_references(evaluation, environment['crop_parameters']['MaturityCD'])
    if grids is None:
        grids = sensitivity_grids(training, grid_size)
    rows, summaries = [], []
    for checkpoint, path in checkpoints.items():
        model = PPO.load(path, device='cpu')
        for ref in references.to_dict('records'):
            vector = np.array([ref[column] for column in BEFORE], dtype=np.float32)
            reference_action = float(model.predict(vector, deterministic=True)[0][0])
            for dimension, feature in enumerate(OBSERVATIONS):
                values = grids[feature]
                inputs = perturb(vector, dimension, values)
                if not all(model.observation_space.contains(row) for row in inputs):
                    raise ValueError(f'Sensitivity grid exceeds observation bounds for {feature}')
                actions = model.predict(inputs, deterministic=True)[0].ravel()
                depth = irrigation_depth(actions, maximum)
                depth_difference = np.abs(depth - irrigation_depth(reference_action, maximum))
                identity = dict(run_id=manifest['run_id'], checkpoint_timestep=checkpoint,
                                reference_id=ref['reference_id'], reference_season=ref['reference_season'],
                                stage=ref['stage'], observation=feature)
                rows.append(pd.DataFrame(dict(**identity, normalized_input=values,
                    physical_input=values.astype(float) * FEATURES[feature][1],
                    predicted_action=actions, predicted_irrigation_mm=depth,
                    reference_action=reference_action, action_change=actions.astype(float) - reference_action)))
                association = correlation(values, depth)
                changes = np.diff(depth)
                monotonicity = 'flat'
                if np.ptp(depth) > 1e-5:
                    if (changes >= -1e-5).all():
                        monotonicity = 'nondecreasing'
                    elif (changes <= 1e-5).all():
                        monotonicity = 'nonincreasing'
                    else:
                        monotonicity = 'nonmonotonic'
                summaries.append(dict(**identity, min_irrigation_mm=depth.min(),
                    max_irrigation_mm=depth.max(), response_range_mm=float(np.ptp(depth)),
                    mean_abs_irrigation_change_mm=depth_difference.mean(),
                    spearman=association['spearman'], correlation_status=association['status'],
                    monotonicity=monotonicity))
    return references, pd.concat(rows, ignore_index=True), pd.DataFrame(summaries)
