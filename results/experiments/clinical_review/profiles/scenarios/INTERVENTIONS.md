# Interventions on top of the forecasts, and the link between demand and vulnerability (protocol)

Written 2026-12-29, 10:58 UTC, at the request of the user, before any result of the tests below was computed. Known before: earlier savings
estimates (LED -0.6 % of electricity for ten points of LED share, p = 0.05, 59 metered sites; heat pumps +8 points, 23 sites), the reaction of
the 77 sites to heat and cold, and that overheating reports are not clearly more frequent at old sites in bad condition.

## A. Can the forecast be the baseline?
- **A1, fast causes (weather).** Baseline: median of Chronos-3 Large with meter history and calendar, without weather. Outcome: measured minus baseline,
  daily windows, % of mean demand. Cause: heat above 16 deg C and cold below 12 deg C, minus the values expected from the weather known at the time of
  issue (learned before the test period). Slope = residual on residual, by lead day. Compared with the regression within site, month and type of day.
  Measures: slope, standard error, agreement of the site slopes between odd and even fortnights. Placebo: weather of the same dates one year earlier.
- **A2, lasting causes (equipment).** A rolling forecast reads the meter after the change. Test: at steps in the level of demand (change points, at least
  10 %, test period), which share of the step is still visible in the forecast error after 1, 2, 4 and 8 weeks? If it goes to zero, the forecast hides a
  lasting effect, and the baseline must stop before the change.

## B. What did real changes of equipment do? (all English sites, ERIC 2022/23 to 2025/26)
- Year-to-year change of log electricity (all use, with own generation), log heating fuel; sites without CHP; floor area changed by less than 5 %.
- Causes: LED share (per ten points), first or more heat pumps, spending on the backlog (per 10 GBP per m2).
- Fixed: kind of site x size x pair of years. Intervals: trusts.
- **Checks**: change of the year before (pre-trend), water use (must not react to LED), own change of floor area.
- **Bounds**: how much stronger than the observed pre-trend would a hidden trend have to be before the effect is zero (relative magnitudes)?

## C. What would more cooling do?
- Cooling: share of the floor area that is cooled or mechanically ventilated in the display energy certificates (66 of 77 sites).
- Slope of demand with heat, by share of cooling, group fixed, acute hospitals with CHP left out.
- **Bounds without a mechanism**: (1) more cooling never lowers demand on a hot day; (2) sites that have cooling would react at least as strongly as the
  others if all had the same cooling. Then the effect lies between 0 and the raw difference. Both assumptions are stated, not tested.

## D. Is there a link between demand and vulnerability?
- **D1, main hypothesis**: a weak reaction to heat is not resilience but missing cooling. Then sites with a weak reaction, or with little electricity for
  their size and type, report more overheating (ward above 26 deg C with a risk assessment). Metered sites (few events, low power) and all English sites
  (electricity per m2, 2022/23 to 2025/26; same trust, kind, size, hot days).
- **D2**: free capacity of the grid connection = 1 - maximum demand / (available capacity x 0.95). Do hot, old or socially vulnerable places have less?
- **D3**: how many sites could add cooling or stay within the connection on the hottest days?
- A link counts only if its interval excludes zero in the main specification, the sign holds within trusts, and it holds in at least three of four years.
  Everything is reported, also if there is no link.

CPU only. Nothing enters the manuscript.

## E. SHAP (added 2026-12-29, 11:00 UTC, idea of the user; A1 had been seen, nothing of B to D)
- SHAP explains what a model uses. It is not the effect of an intervention. It is therefore used for two questions only.
- **E1**: which properties of a site predict overheating reports? LightGBM, trusts left out. SHAP is shown only if the model predicts left-out trusts
  better than kind, size and hot days alone.
- **E2**: does SHAP give the effect of an intervention? The SHAP difference between high and low LED share (model of electricity per m2, all sites) is
  compared with the change at sites that really installed LED lights (part B).

## Outcome and changes after results had been seen (2026-12-29)
- **Error found in the data**: `eric_money.py` read electricity use without the green tariff (839 instead of 1,561 sites with a plausible bill). Parts B to D
  were first run with this error and then repeated with all electricity. Only the second run is reported. The money tables and the tables on bad
  condition were repeated as well.
- **A1**: the forecast works as a baseline for weather, but it is not more precise than the readings. **A2**: a rolling forecast contains a lasting change after
  two to four weeks, so it cannot measure new equipment.
- **B**: LED lights no measurable effect; first heat pump +7.8 % [0.6, 15.8] electricity in the same year, not clear within trusts. The bound with hidden trends
  was not calculated, because the lower limit (0.6 %) is so small that a very small hidden trend is enough to remove the result.
- **C**: limits 0 to 0.5 % per deg C (area with cooling). Three more definitions of cooling and the daily peak were tested after the plan.
- **D1**: not supported. The first model (without the exact floor area) gave the opposite sign; the relation disappears with the exact floor area.
- **D2**: found for old sites in bad condition (all, within trusts, three of four years), not for heat, people or deprivation. The checks in `intervention_checks.py`
  were chosen after the first result. 18 relations were tested. With a stricter check of the reported values the interval includes zero.
- **D2, correction (2026-12-29, 13:00 UTC)**: the first ranking pooled all types of site, so the old group held more acute hospitals. Ranked within four types of site
  (`hospital_places/vulnerability.py`, `places/vulnerability_room.csv`), 25.5 % of the old sites in bad condition and 23.2 % of the others are above 95 % of their connection
  after +20 % (difference 2.3 points [-3.4, 7.9]; before 27 and 21 %). Slope for ten ranks 0.85 points [0.19, 1.52], strict data check 0.43 [-0.19, 1.02]. The statement
  "old sites have less free capacity" is not used in the article.
- **E1**: the model predicts overheating reports not better than kind, size and year (AUC 0.807 against 0.802), so its SHAP values are not interpreted.
  The same holds for the reaction of the 77 sites to heat and cold (R2 -0.02 and -0.04). **E2**: SHAP gives +0.32 % per ten points of LED share, real installations
  0.06 % [-0.33, 0.46].
- **SHAP for all models** (request of the user, 11:04 UTC): LightGBM, regression and TimeXer are done. Chronos-2 and Chronos-3 need a GPU (more than 100 s for each
  forecast on the CPU, 1,600 forecasts for each model); the script `shap_models.py inputs MODEL --every 8` is ready.
