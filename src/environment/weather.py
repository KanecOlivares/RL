"""Strict AZMet preprocessing; incomplete seasons are reported, never imputed."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data/AZMet-Yuma Valley-Daily-Data-2020-01-01-to-2026-11-27.csv'
COLUMNS = ['MinTemp', 'MaxTemp', 'Precipitation', 'ReferenceET', 'Date']
SPLITS = {'train': [2020, 2021, 2022, 2023], 'validation': [2024], 'test': [2025]}


def validate_weather(frame):
    w = frame[COLUMNS].copy()
    w['Date'] = pd.to_datetime(w.Date, errors='raise')
    if w.empty or w.Date.isna().any() or w.Date.duplicated().any():
        raise ValueError('Weather must contain unique, nonmissing dates')
    if not (w.Date == w.Date.dt.normalize()).all():
        raise ValueError('Weather must contain daily dates without time components')
    values = w[COLUMNS[:-1]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Weather measurements must be finite')
    if ((w.MinTemp > w.MaxTemp) | (w.MinTemp < -60) | (w.MaxTemp > 60)
            | (w.Precipitation < 0) | (w.ReferenceET < 0.1)).any():
        raise ValueError('Invalid weather measurements (ET must be at least 0.1 mm)')
    return w.sort_values('Date').reset_index(drop=True)


def complete_seasons(weather, days=120):
    dates = pd.DatetimeIndex(weather.Date)
    available, excluded = {}, {}
    for split, years in SPLITS.items():
        available[split] = []
        for year in years:
            start = pd.Timestamp(year, 11, 1)
            # Previous day + growing days + AquaCrop's unused end boundary.
            needed = pd.date_range(start - pd.Timedelta(days=1), periods=days + 2)
            missing = needed.difference(dates)
            season = f'{year}-{year + 1}'
            if missing.empty:
                available[split].append(season)
            else:
                excluded[season] = missing.strftime('%Y-%m-%d').tolist()
    return available, excluded


def preprocess(raw=RAW, output=ROOT / 'data/processed'):
    raw = Path(raw)
    source = pd.read_csv(raw, skipinitialspace=True)
    w = source.rename(columns={'datetime': 'Date', 'temp_air_minC': 'MinTemp',
        'temp_air_maxC': 'MaxTemp', 'precip_total_mm': 'Precipitation',
        'eto_pen_mon': 'ReferenceET'})[COLUMNS].copy()
    w.Date = pd.to_datetime(w.Date, errors='raise')
    if w.Date.isna().any() or w.Date.duplicated().any():
        raise ValueError('Missing or duplicate dates in raw weather; resolve explicitly')
    for col in COLUMNS[:-1]:
        w[col] = pd.to_numeric(w[col], errors='coerce')
    invalid = (~np.isfinite(w[COLUMNS[:-1]].to_numpy()).all(axis=1)
        | (w.MinTemp > w.MaxTemp) | (w.MinTemp < -60) | (w.MaxTemp > 60)
        | (w.Precipitation < 0) | (w.ReferenceET < 0))
    # Conservatively exclude AZMet review flags, even if the selected values look valid.
    flagged = pd.to_numeric(source.meta_needs_review, errors='coerce').ne(0)
    rejected = invalid | flagged
    report = {'source': raw.name, 'rows_raw': len(w), 'reference_et_column': 'eto_pen_mon',
        'invalid_dates': w.loc[invalid, 'Date'].dt.strftime('%Y-%m-%d').tolist(),
        'review_flagged_dates': w.loc[flagged, 'Date'].dt.strftime('%Y-%m-%d').tolist(),
        'missing_raw_dates': pd.date_range(w.Date.min(), w.Date.max()).difference(w.Date).strftime('%Y-%m-%d').tolist(),
        'et_floor_dates': w.loc[~rejected & (w.ReferenceET < .1), 'Date'].dt.strftime('%Y-%m-%d').tolist()}
    w = w.loc[~rejected].copy()
    w.ReferenceET = w.ReferenceET.clip(lower=.1)
    w = validate_weather(w)
    report['rows_processed'] = len(w)
    report['seasons'], report['excluded_seasons'] = complete_seasons(w)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    w.to_csv(output / 'weather.csv', index=False)
    (output / 'quality_report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
