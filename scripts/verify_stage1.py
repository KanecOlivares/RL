"""Review-only verification: four policies, all complete training seasons, two runs.

Run with .venv/bin/python -m scripts.verify_stage1. Does not edit environment,
configuration, existing results, or held-out data. Outputs results/verification/.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import tempfile

import numpy as np
import pandas as pd
from aquacrop import Crop
from src.environment import IrrigationEnv
from src.environment.weather import ROOT, RAW, preprocess
from scripts.validate_environment import POLICIES, plt


def protected_hashes():
    paths = [*sorted((ROOT / 'src/environment').glob('*.py')),
             *sorted((ROOT / 'configs').glob('*')), RAW,
             ROOT / 'data/processed/weather.csv', ROOT / 'data/processed/quality_report.json',
             ROOT / 'tests/test_environment.py', ROOT / 'scripts/validate_environment.py',
             ROOT / 'requirements.txt', ROOT / 'README.md',
             ROOT / 'docs/stage-1-environment.md', ROOT / 'docs/stage-1-enviorment.md']
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def rollout(season, policy):
    env = IrrigationEnv(split='train')
    try:
        obs, initial = env.reset(seed=42, options={'season': season})
        assert initial['soil_water_fraction'] == 1 and initial['biomass_t_ha'] == 0
        assert initial['day'] == 0 and initial['cumulative_irrigation_mm'] == 0
        start = pd.Timestamp(int(season[:4]), 11, 1)
        weather = env.weather.set_index('Date')
        previous = weather.loc[start - pd.Timedelta(days=1)]
        np.testing.assert_allclose(obs[3:], [(previous.MinTemp + previous.MaxTemp) / 80,
                                           previous.Precipitation / 20, previous.ReferenceET / 10])
        rows = []
        model = env.adapter.model
        for day in range(120):
            requested = policy(obs, day)
            obs, reward, terminated, truncated, info = env.step([2 * requested / 20 - 1])
            assert env.adapter.model is model  # never recreate the simulator during steps
            assert env.observation_space.contains(obs) and np.isfinite(obs).all()
            assert obs.dtype == np.float32 and np.isfinite(reward)
            assert info['day'] == day + 1
            assert info['date'] == (start + pd.Timedelta(days=day)).strftime('%Y-%m-%d')
            w = weather.loc[info['date']]
            np.testing.assert_allclose(obs, [info['soil_water_fraction'], (day + 1) / 120,
                info['canopy_cover'], (w.MinTemp + w.MaxTemp) / 80,
                w.Precipitation / 20, w.ReferenceET / 10], rtol=1e-6, atol=1e-7)
            assert info['precipitation_mm'] == w.Precipitation
            assert info['reference_et_mm'] == w.ReferenceET
            rows.append(info | {'terminated': terminated, 'truncated': truncated,
                               **{f'observation_{i}': float(v) for i, v in enumerate(obs)}})
            if terminated or truncated:
                break
        assert terminated or truncated
        frame = pd.DataFrame(rows)
        n = len(frame)
        # Independent recomputation from recorded quantities, not reward_components().
        fraction = np.clip(1 - frame.root_zone_depletion_mm / frame.total_available_water_mm, 0, 1)
        stress = np.clip((1 - fraction - .3) / .7, 0, 1)
        growth = frame.biomass_t_ha.diff().fillna(frame.biomass_t_ha.iloc[0])
        np.testing.assert_allclose(frame.soil_water_fraction, fraction)
        np.testing.assert_allclose(frame.biomass_change_t_ha, growth)
        np.testing.assert_allclose(frame.growth_reward, growth / .1)
        np.testing.assert_allclose(frame.irrigation_penalty, .1 * frame.actual_irrigation_mm / 20)
        np.testing.assert_allclose(frame.water_stress, stress)
        np.testing.assert_allclose(frame.stress_penalty, .2 * stress)
        np.testing.assert_allclose(frame.total_reward, growth / .1 - .005 * frame.actual_irrigation_mm - .2 * stress)
        np.testing.assert_allclose(frame.cumulative_irrigation_mm, frame.actual_irrigation_mm.cumsum())
        np.testing.assert_allclose(frame.actual_irrigation_mm, frame.requested_irrigation_mm)
        assert np.isfinite(frame.select_dtypes(include='number').to_numpy()).all()
        # Named public AquaCrop outputs independently verify adapter column positions.
        flux = model.get_water_flux().iloc[:n]
        crop = model.get_crop_growth().iloc[:n]
        storage = model.get_water_storage().iloc[:n]
        for logged, reference in [('actual_irrigation_mm', flux.IrrDay),
                                  ('drainage_mm', flux.DeepPerc),
                                  ('biomass_t_ha', crop.biomass / 100),
                                  ('canopy_cover', crop.canopy_cover),
                                  ('root_depth_m', crop.z_root), ('day', crop.dap)]:
            np.testing.assert_allclose(frame[logged], reference)
        theta = storage.filter(regex=r'^th\d+$').to_numpy()
        profile = model.soil.profile
        assert (theta >= -1e-9).all()
        assert (theta <= profile.th_s.to_numpy() + 1e-9).all()
        assert frame.root_depth_m.between(.1 - 1e-8, .4 + 1e-8).all()
        # Diagnostic end-of-day root-zone mean water content, not a state update.
        depth = frame.root_depth_m.to_numpy()[:, None]
        covered = np.clip(depth - profile.z_top.to_numpy(), 0, profile.dz.to_numpy())
        frame['root_zone_mean_theta'] = (theta * covered).sum(axis=1) / depth[:, 0]
        frame['transpiration_mm'] = flux.Tr.to_numpy()
        frame['potential_transpiration_mm'] = flux.TrPot.to_numpy()
        frame['cumulative_reward'] = frame.total_reward.cumsum()
        return frame
    finally:
        env.close()


def summarize(season, name, frame):
    irrigation = frame.actual_irrigation_mm.sum()
    biomass = frame.biomass_t_ha.iloc[-1]
    return dict(policy=name, season=season, episode_days=len(frame),
        termination_reason=frame.termination_reason.iloc[-1],
        total_irrigation_mm=irrigation, total_precipitation_mm=frame.precipitation_mm.sum(),
        final_biomass_t_ha=biomass, total_drainage_mm=frame.drainage_mm.sum(),
        water_stress_days=int((frame.water_stress > 0).sum()),
        mean_soil_water_fraction=frame.soil_water_fraction.mean(),
        total_growth_reward=frame.growth_reward.sum(),
        total_irrigation_penalty=frame.irrigation_penalty.sum(),
        total_stress_penalty=frame.stress_penalty.sum(),
        cumulative_reward=frame.total_reward.sum(),
        biomass_per_irrigation_t_ha_per_mm=biomass / irrigation if irrigation else np.nan,
        end_of_day_aeration_threshold_days=int((frame.root_zone_mean_theta > .45).sum()),
        total_transpiration_mm=frame.transpiration_mm.sum(),
        total_potential_transpiration_mm=frame.potential_transpiration_mm.sum(),
        first_20_days_growth_reward=frame.growth_reward.iloc[:20].sum(),
        last_20_days_reward=frame.total_reward.iloc[-20:].sum())


def plots(logs, summary, output):
    seasons = list(dict.fromkeys(summary.season))
    fig, axes = plt.subplots(3, len(seasons), figsize=(15, 10), sharex=True, sharey='row')
    for col, season in enumerate(seasons):
        for name in POLICIES:
            frame = logs[season, name]
            for row, field in enumerate(['soil_water_fraction', 'biomass_t_ha', 'water_stress']):
                axes[row, col].plot(frame.day, frame[field], label=name.replace('_', ' '), alpha=.85)
                axes[row, col].grid(alpha=.2)
        axes[0, col].set_title(season)
        axes[2, col].set_xlabel('Growing day')
    for ax, label in zip(axes[:, 0], ['Available water fraction', 'Dry biomass (t/ha)', 'Depletion stress proxy']):
        ax.set_ylabel(label)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Four diagnostic policies across complete training seasons')
    fig.tight_layout()
    fig.savefig(output / 'training_dynamics.png', dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, len(seasons), figsize=(15, 5), sharey=True)
    for ax, season in zip(axes, seasons):
        data = summary[summary.season == season]
        x = np.arange(len(data))
        ax.bar(x, data.total_growth_reward, label='Growth')
        ax.bar(x, -data.total_irrigation_penalty, label='Irrigation penalty')
        ax.bar(x, -data.total_stress_penalty, bottom=-data.total_irrigation_penalty, label='Stress penalty')
        ax.scatter(x, data.cumulative_reward, color='black', marker='D', label='Return', zorder=3)
        ax.set_xticks(x, ['None', 'Excessive', 'Fixed', 'Threshold'], rotation=25)
        ax.set_title(season)
        ax.axhline(0, color='black', lw=.5)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Episode reward units')
    axes[0].legend(fontsize=8)
    fig.suptitle('Reward components: penalties shown below zero')
    fig.tight_layout()
    fig.savefig(output / 'training_reward_components.png', dpi=140)
    plt.close(fig)


def main(output):
    output = Path(output)
    (output / 'logs').mkdir(parents=True, exist_ok=True)
    (output / 'plots').mkdir(exist_ok=True)
    before = protected_hashes()
    env = IrrigationEnv(split='train')
    seasons = env.seasons
    # This review intentionally checks the specified default reward and action mapping.
    assert env.max_irrigation_mm == 20 and env.max_episode_days == 120
    assert env.reward_config == dict(growth_weight=1, irrigation_weight=.1, stress_weight=.2,
                                   biomass_scale_t_ha=.1, stress_threshold=.3)
    parameters = env.crop_parameters.copy()
    env.close()
    with tempfile.TemporaryDirectory() as directory:
        quality = preprocess(output=directory)
        pd.testing.assert_frame_equal(pd.read_csv(Path(directory) / 'weather.csv'),
                                      pd.read_csv(ROOT / 'data/processed/weather.csv'), check_exact=True)
        assert quality == json.loads((ROOT / 'data/processed/quality_report.json').read_text())
    crop = Crop('Default', planting_date='11/01', **parameters)
    resolved = json.loads(json.dumps(crop.__dict__, default=lambda v: v.tolist()))
    assert resolved == json.loads((ROOT / 'configs/crop-resolved.json').read_text())
    logs, rows, repeated = {}, [], []
    for season in seasons:
        for name, policy in POLICIES.items():
            first = rollout(season, policy)
            second = rollout(season, policy)
            pd.testing.assert_frame_equal(first, second, check_exact=True)
            first.to_csv(output / 'logs' / f'{season}_{name}.csv', index=False)
            logs[season, name] = first
            rows.append(summarize(season, name, first))
            repeated.append(dict(season=season, policy=name, exact_match=True, days=len(first)))
            print(f'{season} {name}: {len(first)} days, repeat identical', flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(output / 'comparison_by_season.csv', index=False, na_rep='undefined')
    metrics = summary.select_dtypes(include='number').columns
    aggregate = summary.groupby('policy', sort=False)[metrics].agg(['mean', 'std'])
    aggregate.columns = [f'{column}_{stat}' for column, stat in aggregate.columns]
    aggregate.insert(0, 'seasons', summary.groupby('policy', sort=False).size())
    pooled = summary.groupby('policy', sort=False)[['final_biomass_t_ha', 'total_irrigation_mm']].sum()
    aggregate['pooled_biomass_per_irrigation_t_ha_per_mm'] = pooled.final_biomass_t_ha / pooled.total_irrigation_mm.replace(0, np.nan)
    aggregate.to_csv(output / 'comparison_aggregate.csv', na_rep='undefined')
    pd.DataFrame(repeated).to_csv(output / 'repeatability.csv', index=False)
    plots(logs, summary, output / 'plots')
    after = protected_hashes()
    assert before == after, 'Protected implementation or inputs changed during verification'
    manifest = dict(executed_at_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
        packages={p: version(p) for p in ['aquacrop', 'gymnasium', 'stable-baselines3', 'numpy', 'pandas', 'pytest']},
        seasons=list(seasons), policies=list(POLICIES), seed=42, episodes=2*len(rows),
        simulated_days=2*sum(item['episode_days'] for item in rows),
        held_out_seasons_simulated=False, protected_files_unchanged=True, sha256=after,
        processed_weather_reproduced=True, resolved_crop_snapshot_matches=True,
        checks=['finite bounded observations', 'weather alignment', 'one model per episode',
                'reward recomputation', 'cumulative irrigation', 'named AquaCrop output agreement',
                'soil saturation and root bounds', 'exact repeated daily trajectories'],
        water_stress_days_definition='count of end-of-day depletion proxy > 0',
        aggregation='unweighted season means and sample standard deviations (ddof=1); pooled efficiency is sum biomass / sum irrigation')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/verification')
    main(parser.parse_args().output)
