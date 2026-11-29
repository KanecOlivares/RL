# Stage 1 validation and review

**Assessment: READY FOR STAGE 2 WITH LIMITATIONS.**

The existing environment passes its technical checks and distinguishes the four
requested irrigation strategies across all three complete training seasons. No
critical defect was found in the tested configuration. This assessment supports
starting RL experiments, not claiming agricultural accuracy or an optimal policy.

Environment source, crop/reward configuration, dependencies, raw weather, processed
weather, and existing tests were left unchanged. No PPO implementation or training
was performed. Neither validation nor testing seasons were simulated in this review.

## Execution and reproducibility

Run from the repository root using the project environment, not Anaconda `base`:

```sh
.venv/bin/python -m pytest -v
.venv/bin/python -m pip check
.venv/bin/python -m scripts.verify_stage1
```

The new [verification runner](../scripts/verify_stage1.py) saves its outputs under
[`results/verification`](../results/verification/). The
[execution manifest](../results/verification/manifest.json) records the actual UTC
execution time, package versions, input/source SHA-256 hashes, seeds, checks, and
season selection. A different output directory can be supplied with `--output`.
Run without Python's `-O` option, because the verification uses assertions.

Executed with Python 3.12.0, AquaCrop 3.1.2, Gymnasium 1.4.0, SB3 2.9.2, and pytest
9.2.0. The existing test suite returned **23 passed, 2 warnings in 2.82 seconds**.
Both warnings concern the deliberately infinite weather observation bounds;
finite observations were separately checked. `pip check` reported no broken
requirements. The global Anaconda interpreter does not supply this project's
installed dependencies; that is separate from environment correctness.

The comparison used 12 distinct season/policy combinations, each executed twice
with seed 42: **24 episodes and 2,400 simulated days**. Every episode ended at day
100 with reason `maturity`. Every repeat matched its first run exactly, including
all daily observations, rewards, metrics, and diagnostic quantities. See
[repeatability results](../results/verification/repeatability.csv). Identical runs
are reproducibility checks, not independent statistical samples.

## Implementation audit

Reviewed `README.md`, the [original specification](stage-1-enviorment.md),
[implementation documentation](stage-1-environment.md), the four environment
modules, both YAML configurations, existing tests, and installed AquaCrop source.

| Area | Verification and finding |
| --- | --- |
| Weather station and units | Raw metadata identifies only az02/Yuma Valley. Selected minimum/maximum columns are Celsius; precipitation and Penman–Monteith ET columns are mm/day. Celsius/Fahrenheit pairs agree within 0.04 °F rounding. No conversion of already-metric inputs is needed. |
| Preprocessing | Reprocessing into a temporary directory reproduced the stored weather DataFrame exactly and the quality report matched. Raw data and processed files were unchanged. Dates are sorted and duplicate-free; invalid measurements and review flags are excluded explicitly. ET floor is 0.1 mm/day; no real input needed flooring. |
| Completeness and splits | Training is 2021–2022, 2022–2023, 2023–2024. Validation is 2024–2025; testing is 2025–2026. Explicit training resets reject held-out and incomplete seasons. The checks include the preceding weather observation and AquaCrop's extra end-boundary row. |
| Crop | Fixed November 1 planting; leafy, transplanted lettuce approximation. Nominal maturity 100 days, episode cap 120. `Default` scaffold plus explicit overrides matches the saved resolved configuration exactly. No lettuce preset or full Yuma calibration is claimed. |
| Soil | AquaCrop ClayLoam: field capacity 0.39, wilting point 0.23, saturation 0.50 m³/m³; conductivity 125 mm/day. Field-capacity reset, homogeneous soil, no groundwater, 100% irrigation efficiency. Observed compartment moisture remained between zero and saturation; root depths remained within 0.1–0.4 m. |
| Observation | Six float32 values, specified order/bounds. Progress is day/120; canopy and available water are fractions. Weather scaling is temperature/40, precipitation/20, ET/10. All recorded observations were finite and within bounds. Temperature is a min/max midpoint approximation; see deviation below. |
| Available soil water | End-of-day root-zone depletion and total available water are both mm; fraction matches `clip(1 - depletion/TAW, 0, 1)`. Reset is exactly 1. Negative depletion above field capacity is valid. AquaCrop computes root-zone state; no second soil-water simulation exists. |
| Action and applied water | Normalized actions map to 0–20 mm. Shape, finite values, and bounds are tested. Applied irrigation matched requested irrigation throughout these default runs. Logging was independently checked against the named AquaCrop `IrrDay` output. |
| Daily transition | The model object remained identical throughout each episode. AquaCrop's output day counters matched each logged growing day; dates advanced once per action. Initialization occurs once at reset, with method 5 depth updated before daily stepping. |
| Biomass and reward | AquaCrop's biomass accumulation uses WP in g/m²; multiplying by 0.01 gives t/ha. Named crop outputs matched logged biomass after this conversion. Biomass increments, stress, all three reward components, and total rewards were independently recomputed from logs, without calling the environment reward helper. |
| Termination/reset | Existing tests cover natural completion, short truncation, the full 120-day truncation boundary, reset counters, seed reproducibility, and rejection of steps after completion/close. All 24 diagnostic episodes naturally matured at day 100. |
| Logging | Irrigation, drainage, root depth, canopy cover, biomass, and day matched named public AquaCrop outputs. Cumulative irrigation matched the daily sum. Rain and ET matched that day's processed weather. Reset metrics refer to the preceding day; growing-day logs refer to the day just completed. |
| Future weather | Reset uses October 31. Each subsequent observation contains only the just-completed day's weather for the next decision. Calendar mode has `SwitchGDD=0`. The existing perturbation test changed future weather and left reset/first-step observations identical. No observed leakage; this is not a proof against arbitrary future code changes. |

### Deviations and significance

1. **Training starts one season later.** The raw CSV has 2,523 rows. Minimum
   temperature/ET are missing on 2020-10-14 and 2020-12-02. The latter excludes
   2020–2021. Three further dates carry review flags, outside the usable windows.
   The processed data has 2,518 rows. Excluding rather than imputing honors the
   data-integrity requirement but leaves only three training seasons.
2. **Crop is an explicit approximation.** The documented Cambodian parameter
   source supplies selected lettuce values, while rooting, calendar phenology,
   decline, and generic stress defaults involve assumptions. The paper's 0.1 m
   root maximum was replaced with the requested 0.4 m. The canopy-growth
   coefficient's interpreted time basis is uncertain. A generic constructor
   scaffold avoids AquaCrop's `custom` initialization failure. This is acceptable
   for the specified RL-focused simulation, not evidence of calibrated lettuce.
3. **Nominal cycle is 100 days, not 120.** The specification sets a maximum, so
   earlier natural maturity is compatible. AquaCrop is initialized through the
   exclusive day-120 boundary even for shorter environment limits, to avoid its
   cross-year initialization issue. One additional real weather row is required;
   it is never exposed in an observation or simulated by the environment.
4. **Mean temperature is approximated.** The dataset contains `temp_air_meanC`,
   but the environment uses `(MinTemp + MaxTemp)/2`. Across the 303 observed dates
   (October 31 plus 100 growing days for each training season), its mean absolute
   difference from the recorded mean is **0.665 °C**, maximum **2.300 °C**; maximum
   normalized difference is 0.0575. This is documented but not identical to a
   measured daily mean. It is a minor feature-definition discrepancy, not future
   leakage. A later approved change could retain measured mean for observations,
   or explicitly standardize the midpoint definition in the specification.
5. **Layout and inherited adjustments.** Raw data remains at its original path
   rather than being moved into `data/raw/`. Crop input parameters are fixed, but
   AquaCrop's annual CO₂ adjustment varies by season. This does not compromise
   within-season policy comparisons, but cross-season variation is not solely
   weather. Neither difference blocks RL experiments.

## Diagnostic comparisons

Policies: **None** = 0 mm/day; **Excessive** = 20 mm/day; **Fixed** = 10 mm on
 days 1, 4, 7, …; **Threshold** = 10 mm when the incoming observed water fraction
is below 0.7. Within each season all four use identical weather, crop, soil,
initial conditions, and seed. No weights or parameters were optimized.

Water-stress days count **end-of-day depletion proxy > 0**, not AquaCrop's internal
physiological stress days. Values cover actual episode days only; preceding-day
weather and unused boundary weather are excluded. Penalties are positive amounts
subtracted from growth reward. Biomass per irrigation is t/ha per mm, not a
rainfall-adjusted measure of water productivity. It is undefined for zero irrigation.

The following two tables are joined by season and policy; the
[full comparison CSV](../results/verification/comparison_by_season.csv) contains
all requested fields in one table, at full precision.

| Season | Policy | Days | End | Irrigation mm | Rain mm | Biomass t/ha | Drainage mm | Stress days | Mean water fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2021-2022 | None | 100 | maturity | 0.000 | 6.900 | 1.613 | 0.000 | 98 | 0.314 |
| 2021-2022 | Excessive | 100 | maturity | 2000.000 | 6.900 | 0.448 | 1711.723 | 0 | 1.000 |
| 2021-2022 | Fixed | 100 | maturity | 340.000 | 6.900 | 3.788 | 64.561 | 21 | 0.876 |
| 2021-2022 | Threshold | 100 | maturity | 260.000 | 6.900 | 3.818 | 0.000 | 26 | 0.746 |
| 2022-2023 | None | 100 | maturity | 0.000 | 7.700 | 1.836 | 0.000 | 99 | 0.306 |
| 2022-2023 | Excessive | 100 | maturity | 2000.000 | 7.700 | 0.307 | 1735.689 | 0 | 1.000 |
| 2022-2023 | Fixed | 100 | maturity | 340.000 | 7.700 | 3.565 | 95.195 | 22 | 0.881 |
| 2022-2023 | Threshold | 100 | maturity | 220.000 | 7.700 | 3.623 | 1.643 | 23 | 0.756 |
| 2023-2024 | None | 100 | maturity | 0.000 | 64.800 | 2.182 | 0.000 | 90 | 0.447 |
| 2023-2024 | Excessive | 100 | maturity | 2000.000 | 64.800 | 0.326 | 1779.646 | 0 | 1.000 |
| 2023-2024 | Fixed | 100 | maturity | 340.000 | 64.800 | 3.778 | 134.607 | 11 | 0.914 |
| 2023-2024 | Threshold | 100 | maturity | 170.000 | 64.800 | 3.779 | 14.232 | 17 | 0.806 |

| Season | Policy | Growth reward | Irrigation penalty | Stress penalty | Return | Irrigation efficiency (t/ha)/mm |
| --- | --- | --- | --- | --- | --- | --- |
| 2021-2022 | None | 16.129 | 0.000 | 11.056 | 5.073 | undefined |
| 2021-2022 | Excessive | 4.481 | 10.000 | 0.000 | -5.519 | 0.00022 |
| 2021-2022 | Fixed | 37.876 | 1.700 | 0.711 | 35.465 | 0.01114 |
| 2021-2022 | Threshold | 38.176 | 1.300 | 0.396 | 36.480 | 0.01468 |
| 2022-2023 | None | 18.361 | 0.000 | 11.270 | 7.091 | undefined |
| 2022-2023 | Excessive | 3.072 | 10.000 | 0.000 | -6.928 | 0.00015 |
| 2022-2023 | Fixed | 35.654 | 1.700 | 0.990 | 32.964 | 0.01049 |
| 2022-2023 | Threshold | 36.232 | 1.100 | 0.311 | 34.821 | 0.01647 |
| 2023-2024 | None | 21.822 | 0.000 | 7.403 | 14.419 | undefined |
| 2023-2024 | Excessive | 3.263 | 10.000 | 0.000 | -6.737 | 0.00016 |
| 2023-2024 | Fixed | 37.781 | 1.700 | 0.402 | 35.679 | 0.01111 |
| 2023-2024 | Threshold | 37.793 | 0.850 | 0.274 | 36.669 | 0.02223 |

### Aggregation across the three training seasons

These are equally weighted season means, not repeated-run averages. Every policy
has three episodes of 100 days, all ending at maturity. The
[aggregate CSV](../results/verification/comparison_aggregate.csv) includes means
and sample standard deviations for all numeric fields, plus pooled efficiency.
Pooled efficiency is sum of final biomasses / sum of irrigation, which differs
from averaging season-specific efficiency when irrigation varies.

| Policy | Irrigation mm | Rain mm | Biomass t/ha | Drainage mm | Stress days | Mean water fraction |
| --- | --- | --- | --- | --- | --- | --- |
| None | 0.000 | 26.467 | 1.877 | 0.000 | 95.667 | 0.356 |
| Excessive | 2000.000 | 26.467 | 0.361 | 1742.353 | 0.000 | 1.000 |
| Fixed | 340.000 | 26.467 | 3.710 | 98.121 | 18.000 | 0.891 |
| Threshold | 216.667 | 26.467 | 3.740 | 5.292 | 22.000 | 0.769 |

| Policy | Growth reward | Irrigation penalty | Stress penalty | Return | Pooled irrigation efficiency (t/ha)/mm |
| --- | --- | --- | --- | --- | --- |
| None | 18.771 | 0.000 | 9.910 | 8.861 | undefined |
| Excessive | 3.605 | 10.000 | 0.000 | -6.395 | 0.00018 |
| Fixed | 37.104 | 1.700 | 0.701 | 34.703 | 0.01091 |
| Threshold | 37.401 | 1.083 | 0.327 | 35.990 | 0.01726 |

Between-season sample SD of return is 4.918 for None, 0.765 for Excessive, 1.510
for Fixed, and 1.017 for Threshold. Three seasons are too few for broad statistical
claims; exact repeats do not increase that sample size.

## Plots and observed behavior

Reviewed the existing 2021–2022 plots for
[soil water](../results/plots/2021-2022_soil_water.png),
[irrigation/rain](../results/plots/2021-2022_water_inputs.png),
[biomass](../results/plots/2021-2022_biomass.png),
[stress](../results/plots/2021-2022_stress.png),
[daily/cumulative reward](../results/plots/2021-2022_reward.png), and
[reward components](../results/plots/2021-2022_reward_components.png).
Only two additional figures were needed to compare seasons:

- [Training-season dynamics](../results/verification/plots/training_dynamics.png)
  aligns water availability, biomass, and depletion stress across all seasons.
- [Training reward components](../results/verification/plots/training_reward_components.png)
  compares growth, both penalties, and return for all 12 combinations.

**Irrigation changes water availability.** Mean available fraction was
0.306–0.447 without irrigation, 0.876–0.914 under Fixed, and 1.000 under Excessive.
Threshold maintained 0.746–0.806 with less irrigation. These are observed policy
responses under controlled within-season conditions, not a claim of monotonic
biomass benefit from more water.

**Deprivation causes prolonged depletion and lower growth.** None had 90–99
stress-proxy days and only 1.613–2.182 t/ha final biomass versus 3.565–3.788 under
Fixed. Biomass accumulated more slowly for much of the cycle. The 2023–2024 season
received 64.8 mm rain, versus 6.9 and 7.7 in the earlier seasons; its rainfed crop
recovered later and finished with more biomass. The logs locate large rain inputs
on days 52 (18.5 mm) and 83 (25.2 mm), corresponding to water-fraction jumps.

**Apparent water recovery without irrigation is explainable.** In 2021–2022,
rainfed fraction fell to zero on day 11 and rose to 0.284 by day 19 despite no
rain. Over that interval root depth increased from 0.100 to 0.175 m and root-zone
TAW from 16.0 to 28.8 mm. AquaCrop samples a growing root zone reaching initially
wetter soil. Thus a rising *fraction* is not evidence that water was fabricated.
Full-profile water conservation was not independently recalibrated or rederived.

**Excessive irrigation wastes water and reduces growth.** It used 2,000 mm in
every season, with 1,712–1,780 mm drainage and 0.307–0.448 t/ha biomass. The added
read-only diagnostics show end-of-day root-zone mean moisture above 0.45 m³/m³
on 96–98 days; total actual transpiration was only 4.84–9.14 mm, compared with
46.11–66.68 mm potential transpiration for that policy's evolving canopy. AquaCrop
source (`solution/transpiration.py` and `solution/aeration_stress.py`) reduces
transpiration in wet conditions. These observations support aeration limitation
as the explanation. The end-of-day count is not the simulator's exact intra-day
aeration-stress counter, and no counterfactual experiment disabled aeration.

**Threshold is the best of these four diagnostics.** Relative to Fixed, it saved
23.5%, 35.3%, and 50.0% irrigation by season, with biomass respectively 0.79%,
1.62%, and 0.03% higher. This does not establish the threshold policy as optimal.
The fixed schedule is intentionally crude and does not adapt to rain.

**Stress-day counts require care.** Threshold averaged 22 proxy-stress days versus
18 for Fixed, yet its total stress penalty was lower (0.327 versus 0.701). More
brief, shallow threshold crossings can be less severe than fewer deep crossings.
Likewise, zero depletion-proxy stress under Excessive does not mean a healthy crop.

**Growth is delayed and then smooth.** Every policy had zero growth reward on the
first 19 days, consistent with the configured 20-day recovery assumption. All
cycles matured at 100 days. Outputs are bounded and qualitatively coherent for
this simulator; exact phenology, biomass magnitudes, and survival are not validated
against real Yuma lettuce observations.

## Reward analysis

At the current defaults, the undiscounted episode return telescopes to:

```text
return = 10 × (final biomass − initial biomass in t/ha)
         − 0.005 × total actual irrigation in mm
         − 0.2 × sum(daily depletion stress proxy)
```

Initial biomass is zero. The independently recomputed daily components and episode
sums match this expression in all runs. A growth increment of 0.01 t/ha contributes
0.1 reward; 20 mm irrigation costs 0.1; maximum daily proxy stress costs 0.2.
These conversions make the current tradeoff explicit without changing weights.

**Component magnitudes.** Mean growth reward dominates the successful policies:
37.104 (Fixed) and 37.401 (Threshold), against irrigation penalties 1.700 and 1.083
and stress penalties 0.701 and 0.327. Growth therefore establishes most of the
return, while penalties still separate strategies with similar biomass. For None,
mean growth is 18.771 and the stress penalty removes 9.910. For Excessive, mean
growth is only 3.605 while irrigation costs 10.000. No single component dominates
all policies in the same way.

**Excess and deprivation are discouraged in these comparisons.** Excessive has
a negative return in every season and ranks last. None earns less than Fixed and
Threshold in every season when its final growth is lower. Positive rainfed return
is not itself a bug: some biomass grows from initial storage and rain. Threshold
ranks first in every season, so the reward distinguishes sensible management from
both extremes. This is evidence of a useful starting signal, not a guarantee that
PPO will discover it.

**Delayed credit and imperfect observability.** During the first 19 days there is
no positive growth signal; actions receive only immediate irrigation/depletion
costs. Later biomass gains require temporal credit assignment. Water fraction
clips at 1 above field capacity, and the six observations omit root depth, deeper
soil profile, and aeration history. They are not a complete Markov state. Canopy
and recent weather provide some information, but a feedforward policy may have
trouble distinguishing wet soil from harmful saturation. These are specified
observation limitations; no feature change was made.

**Early termination risk remains hypothetical.** There is no terminal death
penalty. If an action sequence could cause crop death while future rewards would
otherwise be negative, ending sooner could avoid those penalties; biomass already
rewarded would remain credited. The existing 2021–2022 rainfed cumulative-reward
plot actually declines near the end, and Excessive has negative last-20-day reward
in every season (−0.264, −0.988, −1.062). That demonstrates why avoiding later
penalties could matter, not that early death is attainable or profitable. All 24
runs lasted 100 days; none demonstrated an early-termination exploit. The agent
cannot invoke `reset` or change the time limit through its action space. The
verification is not an exhaustive search over action sequences.

**Other opportunities to monitor.** The depletion proxy may encourage water use
to remove a penalty even when extra water adds little biomass; conversely, the
small water cost may tolerate extra irrigation if biomass improves slightly.
There is no direct drainage penalty and no direct waterlogging penalty, although
water use and reduced growth penalize the excessive policy. Policy ranking alone
cannot establish the weights match a desired water-saving percentage. Discounted
PPO returns will also weight the timing of these components differently from the
undiscounted tables.

**Recommendation:** retain the requested initial weights for the first Stage 2
experiments. Track biomass, applied water, reward components, duration, and death
frequency separately. Investigate policy rollouts if returns improve while biomass
falls or death becomes frequent. Only then propose a targeted terminal treatment,
observation addition, or weight experiment using development/validation data;
none is justified as an immediate mandatory change by these runs.

## Issue classification and limitations

| Issue | Classification | Significance and suggested handling |
| --- | --- | --- |
| Technical blockers in the tested default environment | **None identified** | Both checkers, all existing tests, and independent logged-output checks passed. This is bounded evidence, not universal correctness. |
| Min/max midpoint differs from recorded daily mean | **Minor** | Clarify the feature contract or propose use of the measured mean later. Maximum observed normalized discrepancy is 0.0575. Requires approval before changing the environment. |
| Clipping hides above-field-capacity wetness; state omits root/profile/aeration memory | **Minor** | Partial observability can complicate learning. Monitor excessive-watering behavior; consider additional information only if experiments show a need. |
| No explicit crop-death penalty; potential avoidance of negative future rewards | **Minor** | No exploit observed. Log episode lengths and causes; if demonstrated, treat the resulting exploit as a blocker to interpreting training performance. |
| Growth-heavy reward, delayed first positive growth, depletion proxy not full physiological stress | **Minor** | Suitable initial signal, but not a proven water-efficiency objective. Preserve component logging and compare policies on physical outcomes. |
| AquaCrop private API and hard-coded output positions in production adapter | **Minor** | Version is pinned/guarded; independent named-output checks passed. Reverify before upgrading AquaCrop. |
| Only three complete training seasons; incomplete 2020–2021 excluded | **Acceptable limitation** | No imputation; broad generalization cannot be inferred. Keep held-out testing untouched. |
| Uncalibrated lettuce approximation, uncertain CGC interpretation, inherited stress/CO₂ response | **Acceptable limitation** | Explicitly within this RL-focused scope. No agronomic recommendations or real-yield claims should follow. |
| Homogeneous ClayLoam, initial field capacity, no nutrient/disease variability | **Acceptable limitation** | Matches the specified simplifications; no conclusions about field variability. |
| Four diagnostic policies are not exhaustive; no trained agent tested | **Acceptable limitation** | Findings establish responsiveness and repeatability, not absence of every possible reward exploit or successful PPO learning. |

No **Critical** issue was demonstrated that must be fixed before beginning PPO
experiments. No environment change is proposed as a prerequisite, and none was
made. The remaining limitations should accompany Stage 2 results.

**READY FOR STAGE 2 WITH LIMITATIONS**
