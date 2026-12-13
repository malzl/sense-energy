"""Build the cross-project forecast audit and its figure from the paired replay results."""

import matplotlib
import pandas as pd

from sense_energy.config import REPORTS_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = REPORTS_DIR / "forecast_audit"
FAMILIES = dict(chronos2="Chronos-2", t0gamma="T0-gamma", timestral="Timestral")


def main():
    paired = pd.read_csv(OUT / "paired_error.csv")
    labels = pd.read_csv(OUT / "label_sensitivity.csv")
    decisions = pd.read_csv(OUT / "decision_metrics.csv").query("split == 'original readings'")
    decisions = decisions.pivot(index="method", columns="metric", values="estimate")
    labels = labels[labels.labels.eq("exclude flagged labels")].set_index("arm")
    rows = []
    fig, ax = plt.subplots(figsize=(8.5, 3.4), layout="constrained")
    for i, (name, full) in enumerate(FAMILIES.items()):
        base = "strict" if name == "chronos2" else "strict_" + name
        for offset, arm, desc, color in [
            (0.11, name + "_degrees", "Archived cutoff", "#64748b"),
            (-0.11, base + "_degrees", "Completed intervals", "#096b61"),
        ]:
            p = paired[
                (paired.arm == arm) & (paired.reference == arm.replace("_degrees", "_base"))
            ].iloc[0]
            y = 2 - i + offset
            ax.errorbar(
                p.change_pp,
                y,
                xerr=[[p.change_pp - p.both_lo], [p.both_hi - p.change_pp]],
                fmt="o",
                color=color,
                capsize=3,
                ms=5,
                label=desc if i == 0 else None,
            )
        b = base + "_base"
        rows.append(
            (
                full,
                paired.loc[paired.arm.eq(name + "_degrees"), "reference_nmae_pct"].iloc[0],
                labels.loc[b, "site_nmae_pct"],
                labels.loc[base + "_degrees", "site_nmae_pct"],
                decisions.loc[b, "timing_mae_hours"],
                decisions.loc[b, "battery_captured_pct"],
            )
        )
    ax.axvline(0, color="#222", lw=0.8)
    ax.set_yticks([2, 1, 0], list(FAMILIES.values()))
    ax.set_ylim(-0.42, 2.43)
    ax.set_xlabel("Change in equal-site nMAE with degree-hours (percentage points)")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=0.15)
    fig.savefig(OUT / "degree_hours.png", dpi=180)
    plt.close(fig)
    table = "".join(
        f"<tr><th>{n}</th><td>{old:.3f}</td><td>{b:.3f}</td><td>{d:.3f}</td><td>{t:.2f}</td><td>{v:.2f}</td></tr>"
        for n, old, b, d, t, v in rows
    )
    effects = []
    for name, full in FAMILIES.items():
        arm = ("strict" if name == "chronos2" else "strict_" + name) + "_degrees"
        p = paired[
            (paired.arm == arm) & (paired.reference == arm.replace("_degrees", "_base"))
        ].iloc[0]
        effects.append(f"{full} {p.change_pp:+.3f} [{p.both_lo:+.3f}, {p.both_hi:+.3f}]")
    clean = pd.read_csv(OUT / "original_labels_paired_error.csv")
    clean_values = []
    for name, full in FAMILIES.items():
        base = "strict" if name == "chronos2" else "strict_" + name
        r = clean[(clean.arm == base + "_degrees") & (clean.reference == base + "_base")].iloc[0]
        clean_values.append(f"{full} {r.change_pp:+.3f} [{r.both_lo:+.3f}, {r.both_hi:+.3f}]")
    body = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which forecast audit findings carry over to NHS hospital electricity?</title>
<style>body{font:17px/1.53 system-ui,sans-serif;color:#182f38;max-width:970px;margin:auto;padding:42px 24px 70px}h1{font: bold 2.2rem/1.15 Georgia,serif;max-width:800px}h2{font:bold 1.55rem/1.25 Georgia,serif;margin:1.65em 0 .4em}p,li{max-width:89ch}a{color:#066558}table{border-collapse:collapse;font-size:.92em;width:100%;margin:1em 0}td,th{border-bottom:1px solid #d4dddd;padding:9px 8px;text-align:right;line-height:1.35}th:first-child{text-align:left}thead th{background:#edf3f2}figure{margin:1.4em 0}img{max-width:100%;height:auto}figcaption,small{color:#41575d;font-size:.9em}code{overflow-wrap:anywhere}li{margin:.5em 0}.scroller{overflow-x:auto}@media print{body{padding:0;font-size:10.5pt}figure,table{break-inside:avoid}}</style></head><body>
<h1>Which forecast audit findings carry over to NHS hospital electricity?</h1>
<p><time datetime="2026-11-28">28 November 2026</time> · Retrospective audit of half-hourly electricity import at English NHS sites</p>
<p>The 91-site benchmark admits an unfinished meter interval at issue and includes estimated or interpolated labels. Both materially affect reported accuracy. A separate, donor-held-out study of 121 sites already uses completed intervals and verifies readings at each constituent meter. That study provides the stronger publication result on forecasting for a new trust.</p>
<h2>What changed when we replayed the forecasts</h2>
<p>We reran frozen Chronos-2, T0-gamma and Timestral on all 69 original issue dates at 91 sites in 19 trusts. Each model received six weeks of local history and the previous day’s 00 UTC IFS weather run. In the replay the final meter interval starts at 16:00 and finishes at the 16:30 London issue. Each score is a site’s sum of absolute errors divided by its summed import, averaged equally over sites.</p>
<div class="scroller"><table><thead><tr><th>Forecaster</th><th>Archived IFS base<br>nMAE %</th><th>Completed intervals,<br>original labels<br>base nMAE %</th><th>Same conditions,<br>with degree-hours<br>nMAE %</th><th>Base trust peak<br>timing MAE, h</th><th>Base attainable<br>peak cut captured, %</th></tr></thead><tbody>TABLE</tbody></table></div>
<p>The archived column uses 300,336 scored half-hours. The replay columns require an original reading at every active meter, leaving 288,677 across 90 sites. One site had no eligible target. Peak timing requires a complete trust-day and battery capture requires a complete site-day. With original readings these contribute 877 trust-days for peak timing and 5,642 site-days for battery capture. The battery uses the original study’s fixed power, duration and controller. Holding the archived labels fixed gives a separate timing sensitivity. For the unaugmented Chronos model that change alone raises nMAE from 11.543% to 11.633%, or +0.089 points [0.016, 0.276]. As a numerical check, rerunning the original cutoff on five dates (21,680 scored targets) changed baseline nMAE by +0.0014 points for Chronos, less than 0.0001 for T0-gamma and zero for Timestral. The replay retains the historical preprocessing and the selected cohort, so it still assumes immediate access to the completed interval. <a href="label_sensitivity.csv">Label sensitivities</a> · <a href="decision_metrics.csv">Decision metrics and denominators</a></p>
<figure><img src="degree_hours.png" width="765" alt="Paired change in site forecast error from degree-hours with date and trust uncertainty for each of the three models"><figcaption>Values left of zero favour adding heating and cooling degree-hours. Paired 95% percentile intervals use 5,000 draws, resampling 19 trusts and circular blocks of six consecutive scheduled issues independently. Each block spans 25 days from first to last date. Both arms in the figure use the same archived outcome mask. Completed-interval effects in percentage points were EFFECTS. <a href="paired_error.csv">Contrast estimates</a></figcaption></figure>
<p>On the original schedule T0-gamma’s change was −0.045 points. The original trust-only interval was [−0.067, −0.023]. Allowing dates to vary gives [−0.092, +0.001]. How well the apparent gain travels across dates is therefore central to the weather claim. Using completed intervals and original-reading labels, the paired thermal changes are CLEANVALUES. The small T0-gamma gain warrants independent dates. <a href="original_labels_paired_error.csv">Original-reading comparisons</a> · <a href="original_labels_block_sensitivity.csv">Three-, six- and twelve-issue blocks</a>. The block intervals are sensitivities on this evaluation year. They do not account for the selection of features after repeated experiments.</p>
<h2>When information became available</h2>
<ul>
<li><b>Meter histories and outcomes.</b> All 6,279 original site–issue windows reached into 16:30–17:00 D−1. The processed site panel had a finite value there in 6,277 windows. The profile imputer searches up to eight weeks before and after a missing day. Restricting it to data before issue changed 1,847 of 2,199 KNN-filled meter cells examined in the preceding 48 hours, across 24 sites and 59 issues. These are meter–issue cells. They do not count distinct site forecasts. A further preprocessing stage linearly interpolates short gaps and fits the outlier flag using the full meter record. <a href="cutoff.csv">Cutoff counts</a> · <a href="imputation_prefixes.csv">Prefix test</a> · <a href="../../../code/src/sense_energy/data/processed.py">Meter profiles</a></li>
<li><b>“Observed” labels.</b> The older scoring path reads the processed raw site total. Among scored targets, 9,751 included an estimated or partly actual meter value and 1,908 included an interpolated value. The 11,659 affected rows span 45 sites. The archived Chronos base scored 11.543% across all 91 sites. Restricting to the 90 sites with any original target gives 11.645%, and masking the flagged half-hours at those same sites gives 11.794%. The existing original-meter audit independently used the same denominator. Daily mobility and thermal studies using this site panel inherit its label convention even when they stop inputs at D−2. <a href="inputs.json">Counts</a> · <a href="../foundation_comparison/original_meter_scores.json">Earlier label audit</a></li>
<li><b>Weather, tariffs and national system forecasts.</b> Native IFS runs use reanalysis for the past. On the old gate the last half-hourly temperature interpolates between the hourly fields on either side of issue. The archive has no proof of contemporary receipt for the reanalysis or the Agile tariff. Individual NESO timestamps tell a more favourable story. Across 3,312 target periods no available timestamp for national demand, embedded generation or one-day peak was after the actual London gate. Embedded timestamps were missing for 384 periods. The half-hour demand importer takes the latest revision per target and the embedded selector uses a fixed UTC cutoff, so the result needs rechecking on a new schedule. <a href="publication_times.csv">Field-by-field counts, including bridge periods</a> · <a href="../../../code/src/sense_energy/data/neso_covariates.py">NESO construction</a></li>
<li><b>Geographic aggregation and station corrections.</b> The older direct trust, regional and cohort-total models weight local weather and tariffs by mean import over the full record. Freezing means at training end changes an individual site weight by as much as 6.55 points within a trust and 3.99 within a region. The separate LightGBM heat variant estimates station bias using 7,726 post-training warm-season site-days. The median absolute change in site correction is 0.031°C and the maximum 0.172°C. These calculations establish exposure. The corresponding change in forecast skill remains unmeasured. Bottom-up point sums in the transfer study use the enrolled roster directly. <a href="geographic_weights.csv">Weights</a> · <a href="station_bias.csv">Station bias</a></li>
<li><b>Scope of the gate issue.</b> The legacy forecast-record and several intraday and context experiments share the inclusive cutoff. The attention-steering study explicitly subtracts one period and requires original readings. The held-out-trust study uses an exclusive stop and type-1 readings. The daily Chronos design uses 42 completed days ending D−2. None establishes when a supplier actually delivered or revised a meter value. <a href="../../../code/scripts/research_scope/attention_cases.py">Attention cases</a> · <a href="../../../code/src/sense_energy/experiments/trust_transfer_data.py">Transfer inputs</a> · <a href="../../../code/scripts/research_scope/mobility_demand_panel.py">Daily panel</a></li>
</ul>
<h2>Probability, peaks and thermal features</h2>
<ul>
<li><b>Half-hour quantiles and whole days.</b> In the original Chronos IFS arm, 75.42% of scored half-hours fell inside the nominal 80% band. Only 3.98% of 6,107 complete site-days stayed inside it throughout. The model issues marginal quantiles. Their dependence across time and sites remains unspecified. The trust timing and battery backtests can score a point trajectory against reality. A probability that a trust breaches a limit or a probabilistic battery-risk claim needs coherent demand paths or a separately calibrated forecast of the event. Legacy bottom-up files copy the point into all quantile columns and consequently report zero width. Those columns are placeholders. <a href="intervals.csv">All three forecasters</a> · <a href="../../../code/src/sense_energy/experiments/hierarchy.py">Bottom-up construction</a></li>
<li><b>Quantile crossings after calibration.</b> No crossing appears in the six saved nine-quantile benchmarks, which sort outputs for storage. In the completed-interval Chronos base replay, 1,230 of 301,392 target rows crossed before the repository sort. A different defect arises in the longer calibration study. After its 90-day warm-up, independent online corrections put the lower bound above the upper bound on 3,243 of 4,749,264 evaluated slots under quantile tracking. The raw archive had zero inversions. The separate fixed-offset calibration script explicitly orders its endpoints. Tracking achieved 80.05% mean site coverage but produced some invalid intervals. Recalculate width, loss and coverage with an order-preserving correction before using that band. Its cold-start scale also backfills from the first available score. <a href="calibrated_bounds.csv">Crossings by calibration method</a> · <a href="../forecast_range/summary.json">Coverage and loss</a> · <a href="../../../code/src/sense_energy/analysis/forecast_range.py">Calibration code</a></li>
<li><b>Empty inputs and feature attribution.</b> Local code converts a wholly missing covariate window to zero. Adding two constant-zero channels to the completed-interval Chronos base changed 55.5% of scored point forecasts. The mean absolute change was 0.53% of site demand, and nMAE changed by +0.002 points [−0.027, +0.035]. Real degree channels beat equal-width zeros by 0.023 points [−0.025, +0.092] when expressed as an error reduction. Cooling exposure was zero throughout 2,571 of 6,279 history windows. Only one of these had positive cooling in the forecast horizon. The width placebo tests the deployed preprocessing and model as a whole. Attributing the change to a particular attention layer would require an internal model control. <a href="paired_error.csv">Placebo comparison</a> · <a href="thermal_channel_support.csv">Input support</a></li>
<li><b>Ensemble averaging before applying a temperature threshold.</b> The half-hour model applies the heating or cooling threshold after averaging the weather members. On 25,116 target-time site/knots with 51 members, the member-averaged cooling excess exceeded the excess of the mean by more than 0.01°C on 7.66% of knots, with a maximum of 0.496°C. The heating figures were 8.62% and 0.455°C. These measurements describe instantaneous temperature excess at the archived knots. The daily thermal study already integrated separate member paths. Existing 51-member Chronos runs also carry weather through each forecast, then mix each half-hour’s demand distributions. They hold other future covariates fixed across weather members. <a href="ensemble_hinges.csv">Threshold check</a> · <a href="../thermal_weather/study.html">Daily validation against stations</a> · <a href="../../../code/src/sense_energy/experiments/ensemble.py">Member calculation</a></li>
<li><b>Scoring, tails and seasonality.</b> The main comparison uses the same nine equally spaced deciles. Its twice-mean pinball score is a finite-grid approximation to CRPS. LightGBM interpolates between three fitted quantiles. The whole-record archive uses five levels, so its raw grid score should be compared only on matched levels. On the long Chronos IFS record, raw mean site coverage was 75.65%, with site-level coverage ranging from 31.44% to 80.48%. The heat-day analysis defines regimes by realised ERA5 weather, which describes performance on historically hot days. A decision to prepare for heat should be evaluated using the forecast available at issue. The price-project’s sample energy-score bug has no demonstrated counterpart in these scores. <a href="../forecast_range/spread.csv">Conditional coverage</a> · <a href="../../../code/src/sense_energy/experiments/poc.py">Score definitions</a></li>
</ul>
<h2>What the battery experiments establish</h2>
<p>The older whole-record battery exercise sizes storage from the site’s full-record mean and includes an oracle scaled to realised daily energy. Its oracle is a diagnostic. The thermal replay sizes the battery on pre-test demand, and the held-out-trust study sizes it from the enrolment fortnight. The trust study starts each site-day full and chooses a threshold from the forecast. It then charges or discharges in response to measured import within the day. Capture means the fraction of attainable daily peak reduction under that controller. Continuous operation, a monthly maximum, future cash savings and a fixed dispatch schedule each require different data or evaluation. In the separate tariff-arbitrage analysis the linear programme allows simultaneous charging and discharging and omits the documented end-empty constraint. Replaying all 365 days of Agile region A in calendar 2025, 67 half-hours on 15 days used both directions and nine days ended with residual charge. Enforcing both constraints reduced idealised annual value from £177.768 to £177.683 per kW. The defect is reproducible and small in this tariff-year. Other regions, wholesale prices and actual hospital contracts require their own tests. <a href="agile_arbitrage.csv">Daily solver comparison</a> · <a href="../../../code/src/sense_energy/analysis/flexibility.py">Controllers</a></p>
<h2>Which claims can travel to a paper?</h2>
<p><b>Lead with retrospective transfer under a specified information set.</b> Six-week Chronos-2 beat donor-trained LightGBM by 2.03 site-nMAE points in the 23-trust study. Its existing interval that resamples trusts and dates was [1.36, 2.93] points. The models used original readings, held entire trusts out of fitting and calibration, and scored peak timing and a common physical decision. Fifty-nine of 99 test dates preceded the public announcement of Chronos-2. The study is a retrospective test of a frozen model. The model card names training corpora, and the audit found no evidence that it saw these particular readings. Earlier work on this estate informed the model families. Of 35 additional sites compared with the original cohort, 23 came from four trusts that had no sites in that benchmark. Only 55.2% of scheduled multi-site trust-days had both the required histories and complete targets. Describe transfer to enrolled supplies with that coverage. <a href="../../reports/trust_transfer.md">Trust protocol, release-date sensitivity and sampling limits</a> · <a href="../trust_transfer/transfer_error_uncertainty.json">Paired uncertainty</a> · <a href="https://huggingface.co/amazon/chronos-2">Model card</a></p>
<p><b>Frame weather as measured exposure and test incremental forecast value.</b> For 53 supported inpatient hospitals the station-based LinearDML estimate of the import residual per extra cooling degree-day fell from +2.28% to +0.68% [−0.30, +1.78] after adding common-date effects. Visitation and traffic also covary with operations, calendar and reporting coverage. Forward folds, overlap filters, negative controls and residualisation help assess such associations. They cannot identify an intervention effect without assumptions on unmeasured confounding. Use lagged counts or forecasts of target-day visits at issue. The collision analysis matches recorded incidents to forecast errors after the event, so it supplies an observational diagnostic. Report same-day exposures as observational, and describe a type-weighted England index over its supported hospital types. The unweighted “national” PoC total sums the 91 metered sites. <a href="../thermal_weather/study.html">Thermal and observational results</a> · <a href="../updated_mobility/weather_mobility_traffic_demand.md">Traffic and visitation timing</a> · <a href="../updated_mobility/demand_hierarchy/england_support.csv">England index support</a></p>
<p><b>Remaining model-specific questions.</b> The pinned Chronos model has a registration token, 16-step patches, arcsinh normalization and an 8,192-step context ceiling. The actual benchmark uses 2,016 half-hours (42 days), too short to see the prior winter directly. The trust study deliberately compares 2, 6 and 12 weeks. The PoC civil-day builder can represent 46 and 50 slots. Its 69 sampled dates all happened to have 48. The trust study explicitly filters to 48-slot target days, and its clock-change-day performance is untested. Extreme demand may affect scaling, but a heavy-tail training-loss defect has not been established for frozen NHS inference. Extending context to the checkpoint limit would cover roughly 171 days at half-hourly cadence. A building’s free-running temperature is a physical proxy derived from geometry and assumed gains. Metered grid import can also change when on-site generation switches. <a href="../../../code/configs/experiments/poc.yaml">Benchmark settings</a> · <a href="../../../code/src/sense_energy/features/thermal.py">Building model</a></p>
<p>The other project’s Attune/LoRA optimiser, solar tracker and Southern Hemisphere azimuth, wind-turbine curves, generation EMOS, fuel/OPF, notice-text parser, LLM trading agents, order books, multi-market reserve and 100 MW price-impact results do not transfer to these forecast paths. Local attention experiments use chronological folds and placebos. The project records research-use and attribution terms for its legacy visitation data. Use the dataset-specific terms for public releases. <a href="../../../doc/data_governance.md">Local data governance</a>. The relevant production gap here is the absence of a prospective, timestamped issue record. The older benchmark also selects sites by test coverage, and repeated comparisons on common dates leave model and subgroup selection uncertainty. Keep the existing analyses as development evidence. Freeze the meter roster, feature vintages, decision rule, endpoint and publication-time checks before testing incoming trusts and dates. <a href="../../reports/research_directions.md">Research designs</a></p>
<h2>Reproducing the audit</h2>
<p>From the project root, run the replay script once per family with the local cached checkpoints, then run <code>forecast_audit.py --with-replay</code> and <code>forecast_audit_report.py</code> with the project interpreter. The Chronos run used the locally cached revision <code>29ec3766d36d6f73f0696f85560a422f50e8498c</code>. The benchmark worker pins the T0-gamma and Timestral revisions. Each family also has a five-date numerical check, reproducible with <code>--check-original</code>. The label comparison uses the existing original-meter mask. A “completed” replay shifts the model and covariate histories back one half-hour at the same wall-clock issue. It retains full-record historical cleaning, so the cutoff and label sensitivities do not measure the total impact of all vintage issues. Scores reflect this cohort, year and hardware assumptions. <a href="../../../code/scripts/research_scope/forecast_audit_replay.py">Inference</a> · <a href="../../../code/scripts/research_scope/forecast_audit.py">Audit calculations</a> · <a href="../../../code/scripts/research_scope/forecast_audit_report.py">Figure and report</a></p></body></html>"""
    (OUT / "audit.html").write_text(
        body.replace("TABLE", table)
        .replace("EFFECTS", ", ".join(effects))
        .replace("CLEANVALUES", ", ".join(clean_values)),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
