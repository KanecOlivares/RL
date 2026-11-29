# Stage 1 implementation

Stage 1 supplies a Gymnasium irrigation environment, strict AZMet preprocessing,
and four diagnostic policies. No PPO agent or training is implemented. The original
request remains in `stage-1-enviorment.md`.

## Run

Tested with Python 3.12 on macOS arm64. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.preprocess_weather
python -m pytest -q
python -m scripts.validate_environment
```

`requirements.txt` pins the tested direct dependencies, including AquaCrop 3.1.2.
SB3 is installed only for its environment checker. All scripts use module execution
(`python -m ...`) so that repository imports work without installing a package.
Plots use a noninteractive backend; local caches are ignored by Git.

```python
from src.environment import IrrigationEnv

env = IrrigationEnv(split="train")
obs, info = env.reset(seed=42, options={"season": "2021-2022"})
while True:
    obs, reward, terminated, truncated, info = env.step([0.0])  # 10 mm
    if terminated or truncated:
        break
env.close()
```

Change reward coefficients and daily irrigation limits in `configs/environment.yaml`
or pass `reward_config` and `max_irrigation_mm` to the constructor. The episode limit
is configurable from 1 through 120 days. Progress always means elapsed days / 120.
`crop_config_path` supports alternative explicit crop configurations; configurations
must use AquaCrop 3.1.2-compatible parameters. There is no agricultural calibration.

## Weather and chronological splits

The original CSV stays at its existing path under `data/`. It contains 2,523 daily
rows, January 1, 2020–November 27, 2026. No dates are absent or duplicated.
The selected fields are `datetime`, `temp_air_minC`, `temp_air_maxC`,
`precip_total_mm`, and `eto_pen_mon`. Temperatures are already Celsius; rain and ET
are already mm/day. `eto_pen_mon` is selected over the legacy `eto_azmet` calculation
for short-reference Penman–Monteith ET. See the official
[AZMet variable definitions](https://azmet.arizona.edu/about/data-variables) and
[standardized ET procedure](https://extension.arizona.edu/publication/standardized-reference-evapotranspiration-new-procedure-estimating-reference).

The pipeline sorts dates, rejects duplicates, checks finite measurements, temperature
ordering and broad physical bounds (−60 to 60 °C), and nonnegative rainfall/ET.
It excludes rows with invalid selected measurements or `meta_needs_review != 0`.
Exclusions are recorded, not interpolated. These basic checks cannot detect every
sensor error. The raw file is never changed.

Missing minimum temperature and ET occur on 2020-10-14 and 2020-12-02. Review flags
occur on 2025-09-12, 2025-10-28, and 2026-06-16. The processed CSV has 2,518 rows.
AquaCrop's `prepare_weather` floors ET at 0.1 mm/day; this pipeline does the same,
reporting every affected date. No supplied measurement needed this adjustment.

Each usable window includes October 31, 120 days beginning November 1, and one
extra weather row for AquaCrop's exclusive end boundary. That boundary row is
required by initialization but is never simulated or exposed to the agent.

| Split | Usable seasons |
| --- | --- |
| Training | 2021–2022, 2022–2023, 2023–2024 |
| Validation | 2024–2025 |
| Testing | 2025–2026 |

2020–2021 is excluded because December 2 has missing measurements. This is a
necessary departure from the requested initial split; nothing is fabricated to
retain that season. `quality_report.json` records all exclusions and windows.
The environment rechecks completeness when loading weather. Explicit season
selection cannot cross the configured split. Only training seasons were simulated
in development; held-out data was checked for completeness only.

## Lettuce approximation and assumptions

AquaCrop 3.1.2 has no lettuce preset. The reference is
[Ket et al. (2018), Table 5](https://www.mdpi.com/2073-4441/10/5/666), a Cambodian
monsoon-climate study of transplanted leaf lettuce. We use its S1 values as a
starting point, not as a Yuma calibration:

| Published value | Implementation |
| --- | --- |
| Plant density 12 plants/m² | `PlantPop=120000` plants/ha |
| Calibrated initial cover 0.84% | 0.0084 fraction; `SeedSize=7` cm² at this density |
| Calibrated maximum cover 44% | `CCx=0.44` |
| Base/upper temperatures 4/28 °C | `Tbase=4`, `Tupp=28` |
| Calibrated transpiration coefficient 0.65 | `Kcb=0.65` |
| Normalized water productivity 16 g/m² | `WP=16` |

The paper's seedling size is 6 cm², its measured maximum root depth is 0.1 m,
transplant recovery is 280 GDD, and maximum cover occurs at 859 GDD. Our 7 cm²
seedling preserves calibrated initial cover. The requested root maximum of 0.4 m
replaces 0.1 m. The reported growth coefficient 18.5 is interpreted as 18.5%/day;
its ambiguous time basis is a limitation, not a verified GDD conversion.

Explicit engineering assumptions in `crop.yaml`:

- Leafy vegetable, transplanted, indeterminate canopy, calendar-day development.
- Recovery at 20 days (roughly 280 GDD at an assumed 14 GDD/day), maximum rooting
  at 60 days, senescence at 90, and harvest maturity at 100 days. These are fixed
  approximations, not estimates from future episode weather. Thus a normal episode
  completes before the 120-day cap.
- `CGC_CD=0.185`, `CDC_CD=0.05`; the decline rate is an uncalibrated assumption.
- Minimum root depth 0.1 m, maximum 0.4 m. No additional root physics is implemented.
- Yield formation starts at day 20 and lasts 80 days; harvest index is 1. These
  bookkeeping assumptions do not define the performance metric: total above-ground
  dry biomass is used, not fresh marketable yield.

The generic `Default` scaffold supplies unspecified AquaCrop parameters. It is
explicitly overridden to leafy lettuce; it is not used as an unrelated crop policy.
This workaround is needed because 3.1.2 internally recreates a `custom` crop without
its required stress fields and raises `AttributeError` during initialization.
The final constructor parameters, including inherited values and derived arrays,
are recorded in `configs/crop-resolved.json` for audit (not loaded as configuration).
Regenerate this snapshot if crop parameters or dependency versions change.

Inherited defaults include root extraction (0.048/0.012 per day), root shape (1.5),
aeration threshold (5 percentage points below saturation), aeration lag (3 days),
cold-transpiration response, CO₂ response, canopy ageing, and stress response curves.
The explicit stress thresholds/shapes in YAML match the generic preset. They are
not lettuce-calibrated. AquaCrop's bundled annual CO₂ data is retained; identical
crop input parameters do not imply identical annual CO₂ adjustment. Pollination
settings are irrelevant to the leafy crop. No nutrient deficiency or disease
process is added. Cambodian parameters, assumed phenology, and generic stress
responses limit any agricultural interpretation of the resulting biomass.

## Adapter and daily transitions

The adapter is the only module that accesses AquaCrop private attributes.
Its version guard requires 3.1.2. Integration follows the dynamic irrigation
pattern in the [official irrigation notebook](https://aquacropos.github.io/aquacrop/notebooks/AquaCrop_OSPy_Notebook_2/),
verified against installed `core.py`, `solution/irrigation.py`,
`solution/root_zone_water.py`, and `timestep/run_single_timestep.py`.

A fresh model is initialized once at reset. Each step changes `IrrMngt.depth` for
method 5 and calls `run_model(num_steps=1, initialize_model=False)`. Actual applied
water is read from that day's water-flux output (column 6); drainage is column 9.
No water balance, growth, or drainage equations are reimplemented.

Soil is the homogeneous 1.2 m ClayLoam preset: field capacity 0.39, wilting point
0.23, saturation 0.50 m³/m³, hydraulic conductivity 125 mm/day. Initial water is
field capacity, with no groundwater or tile drainage. Irrigation efficiency is
100%; runoff and deep drainage remain simulator processes.

Available water uses AquaCrop's root-zone routine on the **updated** soil profile:
`clip(1 - depletion / TAW, 0, 1)`. Both depletion and TAW are mm, as shown by the
routine's storage arithmetic (one upstream comment incorrectly says m³/m³).
Depletion can be negative above field capacity. Initial water fraction is 1;
zero TAW is tolerated only at reset, otherwise it is an error. We avoid the
irrigation routine's earlier-in-the-day depletion values.

Observations are float32 vectors: available water, elapsed/120, canopy cover,
previous-day mean temperature/40, rain/20, and reference ET/10. Mean temperature is
the midpoint of daily min/max. Reset uses October 31; after a step, weather is
from the just-completed day and is therefore previous-day information for the
next action. Calendar-mode parameters avoid future-weather-dependent phenology.
Weather bounds are intentionally infinite as specified, but returned values must
be finite. Gymnasium emits two expected warnings about these bounds.

Actions must have shape `(1,)`, finite values, and lie within [−1, 1]. They map
linearly to [0, max irrigation]. Actual applied water, not the request, is charged.
Internal biomass is g/m², so dividing by 100 gives t/ha. Daily differences feed
the specified growth reward. The stress proxy is a clipped depletion fraction
above 0.3, distinct from AquaCrop's physiological stress factors. Defaults are
weights 1/0.1/0.2 and biomass scale 0.1 t/ha. Each reward component is returned.

Natural maturity, death, or harvest returns `terminated=True`. Reaching the
configured cap first returns `truncated=True`. Natural completion takes precedence
if both coincide. The adapter always initializes a full 120-day horizon because
AquaCrop's cross-year crop initialization fails for short same-year horizons.
The model boundary is planting +120 days, not +119: AquaCrop compares against the
end of a step. This distinction is covered by a full-length truncation test.
Stepping before reset, after close, or after completion raises an error.

## Logs and validation

Daily `info`/CSV fields include date (ISO, completed day; reset is preceding day),
season, split, day, requested/actual/cumulative irrigation (mm), precipitation and
reference ET (mm/day), water fraction, root-zone depletion and total available
water (mm), root depth (m), canopy fraction, biomass and daily change (t/ha),
drainage (mm/day), stress proxy (0–1), reward components, total reward, and
termination reason. Penalties are positive amounts subtracted from growth reward.
Diagnostic CSVs add termination flags and cumulative reward. Reset has zero
cumulative irrigation, biomass, and reward.

`validate_environment` runs 0 mm/day, 20 mm/day, 10 mm every three days (starting
day 1), and 10 mm when observed water fraction is below 0.7. All start at field
capacity on November 1, 2021. It writes four daily CSVs, a summary, and six figures
under `results/logs` and `results/plots`.

| Policy | Days | Irrigation mm | Biomass t/ha | Drainage mm | Return |
| --- | ---: | ---: | ---: | ---: | ---: |
| No irrigation | 100 | 0 | 1.613 | 0 | 5.073 |
| Excessive | 100 | 2000 | 0.448 | 1711.723 | −5.519 |
| Fixed schedule | 100 | 340 | 3.788 | 64.561 | 35.465 |
| Moisture threshold | 100 | 260 | 3.818 | 0 | 36.480 |

All four reached maturity. Excessive irrigation maintains high water content but
produces poor growth, consistent with AquaCrop aeration stress; high water fraction
alone does not mean healthy growth. The reward has no separate waterlogging or
drainage penalty. These results validate responsiveness, not irrigation optimality
or real-world lettuce yields.

The test suite covers Gymnasium and SB3 checkers, actions, observations, rewards,
daily dates, applied water, repeatability, reset, weather leakage, split isolation,
preprocessing errors, natural completion, short limits, and the 120-day limit.
