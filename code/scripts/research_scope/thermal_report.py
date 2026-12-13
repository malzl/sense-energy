"""Build the reader-facing note from the matched weather and demand experiments."""

import pandas as pd

from sense_energy.config import REPORTS_DIR

OUT = REPORTS_DIR / "thermal_weather"
HANDOVER = "../updated_mobility/demand_hierarchy"
MODELS = {"chronos2": "Chronos-2", "t0gamma": "T0-gamma", "timestral": "Timestral"}


def signed(x):
    return f"{x:+.3f}".replace("-", "−")


def interval(row, point):
    return f"{signed(row[point])} [{signed(row.lo)}, {signed(row.hi)}]"


def main():
    res = (
        pd.read_csv(OUT / "foundation_metrics.csv")
        .query("scope=='all' and metric=='site_nmae_pct'")
        .set_index("method")
    )
    diff = (
        pd.read_csv(OUT / "foundation_degree_minus_base.csv")
        .query("scope=='all' and metric=='site_nmae_pct'")
        .set_index("family")
    )
    fm = "".join(
        f"<tr><td>{label}</td><td>{res.loc[key + '_base', 'estimate']:.3f}</td><td>{res.loc[key + '_degrees', 'estimate']:.3f}</td><td>{interval(diff.loc[key], 'difference')}</td></tr>"
        for key, label in MODELS.items()
    )
    d = pd.read_csv(OUT / "daily_scores.csv").query("group=='Inpatient hospitals'")
    daily = ""
    for arm, ref, name in [
        (
            "matched_geometry",
            "fixed_geometry",
            "Reported building geometry versus the same model with fixed 3 m height",
        ),
        ("path_degrees", "estate", "Integrated degree-days added to existing weather"),
        (
            "path_degrees",
            "mean_hinges",
            "Integrated degree-days versus thresholds on the daily mean",
        ),
        ("ensemble_degrees", "path_degrees", "51-member means added to control-path degrees"),
        (
            "building_proxy",
            "path_degrees",
            "Free-running temperature added to control-path degrees",
        ),
    ]:
        s = d[(d.model == arm) & (d.reference == ref)].set_index("year")
        daily += f"<tr><td>{name}</td><td>{interval(s.loc[2024], 'delta_pp')}</td><td>{interval(s.loc[2025], 'delta_pp')}</td></tr>"
    metrics = ["site_nmae_pct", "timing_mae_hours", "battery_captured_pct"]
    td = pd.read_csv(OUT / "tabular_transfer/paired.csv").query("scope=='all'")
    transfer = ""
    for model in ("causilo", "kumo", "gbm_matched"):
        for w in (2, 6, 12):
            base, thermal = f"{model}_{w}w", f"{model}_degrees_{w}w"
            rows = td[(td.method == base) & (td.reference == thermal)].copy()
            if rows.empty:
                raise ValueError((base, thermal))
            rows[["difference", "lo", "hi"]] = -rows[["difference", "hi", "lo"]].to_numpy()
            by = rows.set_index("metric")
            transfer += (
                "<tr><td>"
                + {"causilo": "Causilo", "kumo": "Kumo", "gbm_matched": "LightGBM"}[model]
                + f"</td><td>{w}</td>"
                + "".join(f"<td>{interval(by.loc[m], 'difference')}</td>" for m in metrics)
                + "</tr>"
            )
    note = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Forecast heating and cooling exposure at NHS sites</title>
<style>body{{max-width:950px;margin:42px auto;padding:0 18px 45px;font:16px/1.55 system-ui;color:#202d34}}h1,h2{{line-height:1.18;color:#193d44}}h1{{font-size:36px}}h2{{margin-top:32px}}td,th{{padding:6px 10px;border-bottom:1px solid #c9d2d1;text-align:right}}td:first-child,th:first-child{{text-align:left}}table{{border-collapse:collapse;font-size:14px}}img{{width:100%}}a{{color:#126a78}}figure{{margin:18px 0}}code{{font-size:0.9em}}@media print{{h2,table,figure{{break-inside:avoid}}}}</style>
<h1>Forecast heating and cooling exposure at NHS sites</h1>
<p>Integrating the forecast temperature curve improves the estimate of a hospital’s outdoor thermal exposure. The gain in electricity prediction is much smaller. Across 18,405 matched hospital-days in 2025, using the control forecast path reduced cooling-degree-day error from 0.270 to 0.150 and heating-degree-day error from 0.604 to 0.502. The daily Chronos-2 weather correction gained 0.002 percentage points in normalized absolute error that year.</p>
<figure><a href="thermal_results.pdf"><img src="thermal_results.png" alt="Station-verified degree-day errors and changes in electricity forecast error for five paired comparisons"></a></figure>
<h2>Half-hour electricity forecasts</h2>
<p>Two extra input channels encode heating below 15.5°C and cooling above 18°C for each half-hour. The target path uses the ensemble-mean temperature in the original day-ahead IFS input. The historical channel uses the same past temperature supplied to each model. Each model retains its original context, calendar, prices, grid signals and native point definition. The benchmark has 69 origins from June 2025 to May 2026, 91 metered sites and 19 trusts. Errors give each site equal weight. Negative changes favour adding degree-hours. Intervals resample trusts on the fixed evaluation schedule.</p>
<table><tr><th>Forecaster</th><th>Original nMAE (%)</th><th>With degree-hours (%)</th><th>Change, pp [95% interval]</th></tr>{fm}</table>
<p><a href="foundation_degree_minus_base.csv">Paired results for demand, coincident peak magnitude and timing, and battery capture</a> · <a href="foundation_site_scores.csv">Site accuracy and interval scores</a></p>
<h2>Daily forecast correction</h2>
<p>The daily replay trains the same boosted residual learner on log(actual / Chronos-2). The existing comparator includes weather, meter history, calendar and building characteristics. Monthly forward fits cover 9,516 inpatient hospital-days in July–December 2024. The 2025 model was frozen using data through 30 December 2024 and scored on 17,834 hospital-days at 52 sites with all required weather predictions. Uncertainty uses 1,000 synchronized 14-day blocks and holds the hospitals and fitted models fixed.</p>
<table><tr><th>Change in model inputs</th><th>2024 nMAE change, pp</th><th>2025 nMAE change, pp</th></tr>{daily}</table>
<p>The site and trust rows describe the supported estate. The England summary reweights supported hospital types. Its target is average site demand among represented hospital types. <a href="daily_scores.csv">Site, cluster, trust and England-type-weighted results</a></p>
<h2>Transfer to another trust</h2>
<p>Each model uses 2,048 examples from other trusts. The paired run kept the same training rows, held-out trust, queries and scale, adding two issued half-hour degree channels to a previously weather-free design. These are joint tests of access to weather and its transformed representation. Trust-paired 95% intervals are in brackets. Lower site error and timing error are favourable. Positive battery changes mean that the controller captured more of the achievable peak reduction.</p>
<table><tr><th>Forecaster</th><th>Local weeks</th><th>Site nMAE change (pp)</th><th>Peak timing change (h)</th><th>Battery capture change (pp)</th></tr>{transfer}</table>
<p><a href="tabular_transfer/summary.csv">All transfer endpoints, including trust peak magnitude</a> · <a href="tabular_transfer/paired.csv">Paired comparisons by held-out trust</a></p>
<h2>Observed responses</h2>
<p>Using multi-station degree-days, LinearDML estimates +2.28% import relative to the Chronos forecast per additional cooling degree-day across 53 supported inpatient hospitals. Conditioning on common calendar dates gives +0.68% [−0.30, +1.78]. The corresponding heating estimates are +0.58% and +0.06% [−0.70, +0.64]. A 10% increase in (1 + recorded visits) has an estimated response of −0.10% [−0.41, +0.21] after thermal adjustment. Local service schedules and common daily shocks limit intervention claims. The longer fixed-effects analysis takes log metered demand as its outcome and compares station-path, station-daily-mean and ERA5 hourly exposures on the same observations. <a href="{HANDOVER}/econml/station_thermal/estimates.csv">Observational estimates by site, trust and cluster</a> · <a href="multiyear_fixed_effects.csv">Multi-year fixed-effects results</a></p>
<h2>Sources, timing and coverage</h2>
<ul><li>NOAA GHCNh supplied 419 station-year files for 2022–26. We retained native observation times and screened temperature and quality codes. Legacy feeds require explicit good-quality flags. For source 412 in the 2026 archive, unflagged temperatures are range-screened and counted in the cadence table. Identifiers within 1.5 km are grouped to reduce duplicate station weight. For each half-hour midpoint we interpolate only across brackets of 90 minutes or less, then blend up to three reporting locations within 60 km using inverse squared distance with a 3 km floor. For the full meter dates, 98.3% of site half-hours have at least two locations and 96.2% of site-days have complete station readings. Missing temperatures stay missing. The median effective station distance over site-days is 19.7 km. <a href="https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly">NOAA GHCNh</a> · <a href="../../../code/data/interim/thermal/station_cadence.csv">Station cadence</a> · <a href="../../../code/data/interim/thermal/site_station_links.csv">Site matches</a></li>
<li>The Met Office open one-minute service retains seven days. GHCNh station reporting cadence varies. Twenty identifiers have a median interval of ten minutes. The common output grid follows the half-hour meter. <a href="https://registry.opendata.aws/met-office-uk-land-observations/">Met Office minute-feed retention</a></li>
<li>Issued daily covariates integrate the preceding day’s 00 UTC IFS run on the London civil day. At six-hour archive knots, the temperature path is interpolated and integrated exactly at heating or cooling threshold crossings. Actual elapsed degree-hours are divided by 24, including on 23- and 25-hour clock-change days. Outputs include heating bases of 12 and 15.5°C and cooling bases of 18 and 22°C. Ensemble exposures are computed for each member first, then averaged if at least 26 members are available. The archived IFS day-ahead series begins 19 January 2023. Station observations are kept in separate columns. <a href="exposure_validation.csv">Issued exposures against stations</a></li>
<li>The internal-temperature covariate is a free-running one-zone scenario with reported heated volume divided by gross floor area. The 2020/21 ERIC geometry was available before the meter history. From the 15 December 2023 target onward we use the 2022/23 return where usable. Ratios outside 1.8–10 m or missing geometry yield no proxy unless the earlier vintage supplies one. Scenario assumptions per square metre are 165 kJ/K effective heat capacity, 1 W/K envelope conductance, 0.5 air changes per hour, 1,200 J/(m³ K) volumetric air heat capacity, and 4 W internal gains. Output resumes after three time constants of continuous input. The series excludes active HVAC, solar gains, measured room conditions and fitted meter outcomes. Indoor loggers and HVAC state would be needed to validate occupied-room temperature. <a href="https://digital.nhs.uk/data-and-information/publications/statistical/estates-returns-information-collection/england-2020-21">NHS England ERIC 2020/21</a> · <a href="https://digital.nhs.uk/data-and-information/publications/statistical/estates-returns-information-collection/england-2022-23">ERIC 2022/23</a></li></ul>
<h2>Reuse</h2><p>The <code>code/data/interim/thermal</code> directory contains daily Parquet indexed by date and site code, and half-hour Parquet by year with UTC interval starts. The shared <code>join_daily(frame, "issued")</code> and <code>join_daily(frame, "observed")</code> functions accept custom day and site column names. The 2024 demand panel carries both products and the 2025 replay carries the issued product. Set <code>covariates.degree_hours</code> to true in the standard forecast-window configuration to reproduce the extra half-hour channels. <a href="../../../code/src/sense_energy/features/thermal.py">Feature definitions</a> · <a href="../updated_mobility/traffic_demand_handover.md">Research handover</a></p>
</html>"""
    (OUT / "study.html").write_text(note)


if __name__ == "__main__":
    main()
