# Learning when to water simulated lettuce

## 1. The problem

An irrigation decision has consequences beyond the day on which it is made. Water added today changes tomorrow's soil reserve. A dry spell can make stored water valuable. Rain can make yesterday's application redundant. For lettuce growers in Yuma, field-based crop coefficients already provide a way to estimate how water demand changes as lettuce develops. That context makes a credible rule-based comparison important. The project asks how much irrigation can be saved while preserving simulated growth and keeping water stress acceptable. [University of Arizona Cooperative Extension on Yuma lettuce irrigation](https://extension.arizona.edu/publication/estimating-crop-evapotranspiration-using-lettuce-crop-coefficients-irrigation) · [Project roadmap](../../../README.md)

Reinforcement learning fits the sequential question. A policy maps observations to actions, and receives a score after each simulated day. Proximal Policy Optimization (PPO) is the method used here to update that policy from collected experience. A clipped update objective limits how strongly the optimization surrogate rewards changes from the policy that collected the data. Longer-term effects enter training through accumulated reward. The engineering challenge is to connect those scores back to irrigation decisions and crop outcomes. [PPO paper](https://arxiv.org/abs/1707.06347) · [Agent implementation](../../../src/agents/ppo.py)

## 2. Building a world for the agent

The environment joins Gymnasium's daily action loop to AquaCrop-OSPy, a Python implementation of the FAO crop-water model. Each season begins November 1 with a ClayLoam profile at field capacity. Historical Yuma weather drives each daily simulator transition. The six observations are available root-zone water, elapsed time, canopy cover, and the preceding day's air temperature, rainfall, and reference evapotranspiration. The agent chooses a continuous 0–20 mm daily water depth through a normalized action. The credit is biomass gain, with charges for delivered irrigation and an end-of-day depletion proxy. Drainage is a recorded physical outcome. [AquaCrop-OSPy paper](https://doi.org/10.1016/j.agwat.2021.106976) · [Environment code](../../../src/environment/irrigation_env.py) · [Crop parameters](../../../configs/crop.yaml)

Lettuce was represented by a calendar-day approximation with inherited AquaCrop parameters and an assumed 100-day maturity. The project measured dry biomass because it was available in the daily trajectory and supported growth feedback. The no-water and excessive-water controls established the expected extremes. The second extreme was particularly informative. Very wet soil appeared stress-free under the depletion proxy while simulated biomass collapsed. A defensible evaluation therefore needs several outcomes even when the training reward is a single number. [Environment assumptions](../../stage1/stage-1-environment.md) · [Stage 1 seasonal diagnostics][heur]

## 3. Teaching the agent

The 2,048-step smoke run established that training updated the model, left replayable checkpoints, and logged enough information to audit a season. The extended control kept the same network and trained for 102,400 steps. Across the first and last fifths of training, mean sampled return rose from 32.62 to 36.02 and irrigation fell from 682.5 to 248.0 mm. Reduced irrigation penalties accounted for the largest share of that score gain. Biomass improved primarily early in training. [Smoke-run manifest](../../../results/experiments/ppo_baseline_20261129T213445Z_cq46iv0e/manifest.json) · [Training statistics][periods]

## 4. Understanding what the agent learned

The clearest event in the experiment is absent from the smooth learning curve. The fixed policies from 20,480 and 30,720 steps faced the same three seasons, yet mean return fell by 7.23 points between them. The lowest-rain season lost about 0.71 t/ha of biomass. The wettest season lost 0.006 t/ha. Sampling actions from the frozen low-performing checkpoint typically supplied more water, and all 15 trials improved return relative to their deterministic counterparts. They also drained about 100 mm on average. The contrast shows why a return from an exploring policy does not describe what happens when its mean action is deployed every day. [Checkpoint outcomes][control] · [Stochastic evaluations][stoch]

The recovered final policy applied 218.6 mm on average, about 121.4 mm less than the fixed schedule. It was close to the simpler moisture threshold, which applied 216.7 mm, and saved water relative to that threshold in only one season. The benchmark changed how much weight to give the apparent success. Learning to avoid nearly continuous overwatering was a large improvement. Adding value beyond the threshold rule remained the decisive question. [PPO checkpoint outcomes][control] · [Threshold benchmark][heur]

## 5. Challenging our assumptions

Several knobs could plausibly change the result. A higher water price might discourage excessive application. Different discounting could change how the learner weighs delayed consequences. More action entropy might improve exploration. The matched experiments tested each separately. Heavier water penalties cut irrigation while raising depletion days with little simulated biomass change. Increasing entropy widened sampling and failed to improve checkpoint stability in the seed-42 screen. A higher discount factor initially reduced the largest drawdown, but one fresh seed reversed that result sharply. These results favor tracking the effect of penalties across seeds and reporting full checkpoint histories for claims about stability. [Controlled evaluation][screen] · [Seed learning stability][seeds]

## 6. From learning to strategy

The learned policy became selective. It watered more early, frequently skipped irrigation, and watered less late in the rainy season. Soil-moisture perturbations caused larger changes in predicted water than rainfall perturbations at tested reference states. This supports a moisture-responsive policy in the simulator. The evidence for responding directly to rain through the rain feature is weaker, and no forecast enters its observation. [Daily trajectories][daily] · [Sensitivity results][sensitivity]

Related policies could grow almost the same biomass and make substantially different daily decisions. Doubling the training budget through checkpoint resumption left the four policies partially stable under the follow-up's criteria. For the control, average return and irrigation stabilized before the underlying decisions did. In agricultural terms, an acceptable seasonal total can hide differences in when the crop experiences depletion. [Continuation stability][stability] · [Fixed-input seed comparisons][seed-policy]

## 7. What has been accomplished?

The project established a traceable simulation and evaluation workflow, showed that PPO can learn to stop gross overwatering, and measured a repeatable water–depletion trade-off on the three development seasons. It also showed how a simple threshold rule can match much of the benefit and how an apparently stable learning curve can hide large deterministic losses. Those findings describe this simulated lettuce crop and development weather. The remaining scientific test is whether a candidate policy chosen by prespecified validation criteria delivers a worthwhile water reduction over a strong threshold schedule while retaining acceptable crop outcomes under independent weather. Marketable yield, operating constraints, and field calibration would be needed to make a grower-facing recommendation. [Weather splits](../../../data/processed/quality_report.json) · [Equal-budget outcomes][seed-outcomes] · [Limitations and next experiments](05-findings-and-limitations.md)

[heur]: ../../../results/verification/comparison_by_season.csv
[periods]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/training_period_statistics.csv
[control]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/checkpoint_evaluation.csv
[daily]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/evaluation_daily_derived.csv
[sensitivity]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/sensitivity_summary.csv
[stoch]: ../../../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/stochastic_evaluation.csv
[screen]: ../../../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/checkpoint_evaluation.csv
[seeds]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/learning_stability.csv
[seed-outcomes]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/seed_level_results.csv
[seed-policy]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/cross_seed_policy_differences.csv
[stability]: ../../../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/convergence_summary.csv
