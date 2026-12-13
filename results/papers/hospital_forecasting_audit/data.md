# Which demand was forecast, and which inputs were available?

**Technical audit · 12 December 2026 · restricted working copy.** The forecast target is **electricity imported at participating supplies attached to NHS clinical sites**, in kWh per half-hour. Doubling gives mean kW over that interval. Behind-the-meter generation can change import without changing end use. A sum of participating sites is a partial trust portfolio. The data cannot establish full hospital consumption, the national NHS total or the amount of controllable demand.

## Who enters each analysis

I reconstructed the selection from the local meter index, site metadata, quality flags, archived issue frames and forecast grids. Counts below describe the archived runs before repairs. Do not combine these denominators.

| Analysis | Selection | What can be estimated |
|---|---|---|
| Source | 284 registered sites, 146 with any half-hourly active energy. After placeholder exclusions the electricity panel has 170 meter IDs, 163 active, 134 sites in 24 trusts | Meter coverage and selection. The brief's 96 sites is not a reproducible forecast denominator here |
| Main | 117 sites with eligible clinical use → 86 pass the initial 85% availability screen → 77 with ≥85% strict training coverage and positive median. 85 active meter IDs, 18 trusts, six regions | Repeated forecasts at known sites. Only 11 acute hospitals (10 general and one specialist). The roster classifies 37 sites as inpatient |
| Hierarchy | 79 meter IDs, 71 sites, 12 multi-site trusts, 433 complete trust-days | Simultaneous peak and path distributions for a fixed subset of supplies |
| Visits | 625 NHS polygons → 56 site matches → 47 one-to-one matches → 45 in the electricity panel → 41 pass clinical and preliminary training coverage screens → 35 pass linked prior-history requirements → 31 pass strict screening. 48 active meter IDs, 15 trusts, 23 sites in common with the main panel | Incremental value of lagged visits in late 2024. The overlap is with a different period of load history |
| Earlier transfer study | 121 sites in 23 trusts, enrolled from a fortnight of local data. Earlier proof of concept had 91 sites in 19 trusts | Transfer with 2, 6 or 12 weeks of recipient history, including a simulated battery decision. It did not estimate the incremental value of visit counts |

Sources include the [processing manifest](../../../doc/data_manifest.md), [site and date selection](../../../code/scripts/hospital_forecast/design.py#L41-L65), [quality mask](../../../code/scripts/research_scope/meter_replay.py#L19-L49), [hierarchy history counts](../../experiments/hospital_forecast/main/chronos3/large/hierarchy/native/history_coverage.csv), [transfer roster](../../experiments/trust_transfer/cohort_flow.csv) and [geographic linkage](../../../code/scripts/research_scope/updated_mobility.py#L31-L65). The visits screen also inherits a [first-quarter completeness rule and daily model context gate](../../../code/scripts/research_scope/mobility_demand_panel.py#L45-L91) before requiring 60 nonmissing lagged counts during training. For the next replay, construct links directly from the source and justify that extra gate or remove it.

**Boundary check.** The existing [2023/24 ERIC screen](../../../code/src/sense_energy/analysis/estates.py#L65-L111) assigns 49 of 77 sites to `ok`, 17 to missing or unusable ERIC totals, four to a mismatch with combined heat and power (CHP), four to possible aggregated supplies and three to possible partial supplies. Agreement within a broad annual ratio range of 0.65–1.5 is a screening device. Confirm meter roles and dates with the data owner. Keep these strata visible even if the primary roster stays broad.

## The archived clock and case set

The grid spans 7 December 2022 to 8 May 2026, 59,952 stored half-hours. The main panel retains 96.06% over the grid. Within the nominal training period, median original coverage across sites was 99.81% (range 89.81–99.98%). In the test period it was 99.91% (50.18–99.99%). One site had no original readings in the nominal validation window. Include a site-by-date coverage graphic and the fallback calibration rule. Label days with ≥44 readings as “at least 44 readings” in [the descriptive panels](../hospital_forecasting_ncomms/figures/_fig1.py#L9-L16). A complete day for a peak needs all intervals.

The nominal issue is 16:30 Europe/London on D−h, taking the half-hour beginning at 16:00 as the last possible input. Within each lead, 269 of the previous 336 slots and one of the last 48 must be original. D1 covers 7.5–31.5 hours after issue on an ordinary day. Last-reading persistence takes [the last original value](../../../code/scripts/hospital_forecast/classic_benchmark.py#L37-L43), which predates the last possible slot at 46 scored D1 origins. Check the actual frequency of delivery and revisions. The extract supplies event times without a receipt ledger. Treat instantaneous availability as an assumption and replay plausible meter delays, including the previous complete day.

| Archived main schedule | Counts |
|---|---|
| 1 June 2025–8 May 2026, every fifth day | 69 dates × 77 sites = 5,313 opportunities |
| D1 eligible → eligible at all five leads → any original target → all 48 original targets | 5,118 → 5,038 → 5,032 → 4,720 site-days |
| Common scheduled slots → scored original slots | 241,824 → 239,703. Per site, 1,576–3,312 |
| D1 summer issue dates affected by the apparent clock error | 38 of 69 dates, 2,743 scored site-days and 130,343 scored slots |

The [design](../../../code/scripts/hospital_forecast/design.py#L114-L138) adds event dates before the scheduled score mask. Main estimation and validation target dates are every other day from 1 June 2023 and 1 April 2025. [Lead-specific embargoes](../../../code/scripts/hospital_forecast/horizon_baselines.py#L21-L44) move the last usable train/validation labels to 30 March/29 May for D1 and 16 March/17 May for D14. State this in Methods. The [common mask](../../../code/scripts/hospital_forecast/engineered_scores.py#L13-L38) conditions long-lead evaluation on later meter availability. Report each lead on its own eligible set as well. Building that set requires starting with every site-date, before the D1 screen. Native predictions were stored only for the common set.

**Clock repair.** Strong evidence supports local wall time under a UTC label. On the 85 active main meter IDs I found no raw type 1–3 records in the stored 01:00 hour on any of the four spring changes. On all three autumn dates no type-1 meter had 50 distinct intervals. See also the [profile and interpolation checks](../../../code/scripts/drivers/rhythm/common.py#L8-L15). Obtain the provider's interval-start/end and autumn-fold convention. Until resolved, work on the stored wall grid, exclude ambiguous transition dates as outcomes, mark the affected context slots explicitly, and map external UTC weather to actual local intervals. Never invent the repeated hour. Test winter, summer and both transitions. A July D1 target currently begins at stored 23:00 the previous day, and the final input ends at stored 15:30. This changes lags, exposure to daylight, holiday overlap, weather alignment and possible peak timing differently across methods. A shared error cannot guarantee a preserved ranking. Rebuild the design, fit, calibrate, infer and score on fresh paths, including the hierarchy and all holiday controls.

## Three cleaning decisions that change the interpretation

1. **Duplicate meter.** Two active IDs at one site have identical processed series, including 59,611 nonmissing readings. Both site panels and the hierarchy contain that site. [Figure 1](../hospital_forecasting_ncomms/figures/_fig1.py#L12-L16) already adjusts absolute levels. The archived forecast inputs still add both IDs. Verify topology, retain one physical supply where confirmed and regenerate dependent totals. A pooled tree uses the log of the weekly level, so halving a final forecast alone is insufficient.
2. **Look-ahead in preparation.** [Outlier thresholds](../../../code/src/sense_energy/data/cleaning.py#L96-L133) use full-series statistics and [processed meter values](../../../code/src/sense_energy/data/processed.py#L172-L188) mask those flags. The active-meter screen also uses full-grid availability. Freezing coverage before the respective first tests reproduced active membership in this check. On the main active meters only 45 values were flagged across two sites, with no non-estimated flags during the main test. Freeze both rules before testing, document 99 conflicting repeated type-1 meter-period rows in the main source and verify the [last-record convention](../../../code/src/sense_energy/data/cleaning.py#L33-L53). Perturb every post-issue input and require identical earlier features and predictions.
3. **Input fill versus score mask.** [Methods](../hospital_forecasting_ncomms/methods.tex#L22) says gaps were left empty. In fact [design.py](../../../code/scripts/hospital_forecast/design.py#L91) fills two slots forward, then uses the original reading 336 slots earlier, then carries forward again, then uses zero for residual leading gaps. [Chronos](../../../code/scripts/hospital_forecast/chronos_native.py#L56-L71) and [rival models](../../../code/scripts/hospital_forecast/foundation_rival_native.py#L78-L84) read this fully filled history. Scores exclude estimates, partially actual and interpolated values. Compare causal filling with the models' native gap handling, including long outages. Keep the offline bidirectional KNN table out of forecasts.

### New sensitivity checks on saved forecasts

**Zeros warrant their own analysis.** The [current rule](../../../code/src/sense_energy/data/cleaning.py#L56-L68) treats every exact zero as a dropout. Of 2,121 excluded scheduled common slots, **1,640 (77.3%)** have a complete set of type-1 readings including at least one zero. They span 28 sites, 1,397 have a zero site total, and 1,162 start between 09:00 inclusive and 16:00 exclusive on the stored clock. Ask whether net imports can reach zero with local generation. Daytime concentration alone cannot distinguish generation, rounding or data loss.

I rescored the D1 grids with these labels reinstated while keeping forecasts, histories, roster and eligibility unchanged. This tests outcome selection only. Run a second sensitivity that rebuilds histories and eligibility once the meter semantics are known.

| Model | Site-scaled CRPS, 239,703 → 241,343 labels (%) | Pooled CRPS (kWh) |
|---|---:|---:|
| Chronos-3 Large, 32,768 slots | 8.569 → 8.752 | 5.289 → 5.311 |
| Calendar LightGBM | 10.199 → 10.443 | 6.670 → 6.725 |
| Weekly persistence | 15.343 → 15.617 | 12.729 → 12.826 |

I also rescored **the original label set** for two meaningful subgroups. Each cell gives D1 / D14 site-scaled CRPS (%) with equal site weights. These are exploratory checks on the archived clock.

| Eligibility | Sites / trusts | Chronos-3 Large, 32,768 | Same model, 672 | Calendar LightGBM |
|---|---:|---:|---:|---:|
| Main | 77 / 18 | 8.57 / 11.57 | 9.37 / 14.53 | 10.20 / 13.18 |
| ERIC screen passed | 49 / 15 | 8.33 / 11.74 | 9.15 / 14.75 | 10.07 / 13.48 |
| Acute including specialist | 11 / 7 | 10.18 / 17.91 | 10.95 / 21.16 | 12.94 / 20.40 |

Averaging within trust and then giving each trust equal weight changes the long-history minus tree contrast from −1.630 to −1.632 percentage points at D1 and from −1.613 to −1.693 at D14. The direction survives these checks. Acute-site errors are larger, especially at D14. Show individual differences and uncertainty before making any subgroup comparison.

## What each additional source measures

| Input and access | Archived use and material limitation |
|---|---|
| Calendar, public | England bank holidays and clock/weekday features. Require the announcement date of exceptional closures. The meter-only tree already knows lag periodicity and lead, so the calendar contrast isolates additional explicit features |
| ECMWF TIGGE control, research archive | 00 UTC run on issue date, nearest point, 0–72 h in 6 h steps. [Lookup](../../../code/scripts/hospital_forecast/horizon_weather.py#L56-L88) assumes 8 h dissemination. [Fit](../../../code/scripts/hospital_forecast/horizon_baselines.py#L268-L279) includes temperature itself **and** heating/cooling departures at 15.5/18 °C. Full D1 and D2 support, 4.37% of D3 scheduled slots and no complete D3 site-day, none at D7/14. Two early cached GRIB samples are reduced Gaussian N640. Record grid metadata by archive period before claiming one resolution |
| IFS ENS open data and ERA5 reanalysis | 51 members, verified separately at steps 24–48 h. EMOS fits marginal temperature distributions and ECC reorders quantiles. The main demand tree receives the raw control. [Protocol](../../experiments/weather_calibration/protocol.json) selects 30 runs, default lag two **run days**. Its latest 48 h truth verifies on issue day. Even a six-day run lag gives only about 4.7 days from verification to issue. Enforce reference publication by valid timestamp in tuning and fitting, or label this retrospective. Include the 18 h step to interpolate early summer targets |
| Mobile visits, licensed | The Oxford Partnership, daily counts inside polygons for 2024. Counts can include repeat visits and staff. They do not measure unique patients, admissions, occupied beds or simultaneous occupancy. [Linkage](../../../code/scripts/research_scope/updated_mobility.py#L31-L65) uses a postcode point inside an April 2026 polygon. Confirm boundary vintage, aggregation, reporting delay and revisions. The older three-site campus delivery has a different boundary |
| National Highways WebTRIS, public | 21 of 31 sites linked to a counter within 5 km, ≥95% January 2024 quality. [Daily construction](../../../code/scripts/research_scope/traffic_webtris.py#L100-L140) requires at least four 100%-quality days 9–16 weeks earlier. [The quantile replay](../../../code/scripts/hospital_forecast/horizon_baselines.py#L171-L206) looks this up one week before target at D1/D2, effectively 10–17 weeks. Only 804 of 1,809 scored site-days across 16 sites have this input. Estimate value conditional on coverage separately from whole-panel effectiveness |
| Estates, certificates and public activity | ERIC is annual site reporting, DEC is building registration linked by postcode. NHS activity series cover trust-level attendances and admissions by month, KH03 bed occupancy by quarter and winter situation reports by day. Use release dates and vintage-specific values. Later estates returns and realised activity serve as descriptive covariates only unless available. [UKHSA snapshots](../../../code/scripts/hospital_forecast/engineered_surveillance.py#L46-L83) show how to handle revisions |

The weather [paired results](../../experiments/weather_calibration/paired.csv) show ECC versus raw ΔCRPS −0.077 °C with two-day lag and −0.065 °C with six-day lag. On [the June–August station comparison](../../experiments/weather_calibration/reference_check.csv), EMOS fitted to ERA5 increased station CRPS by 0.135 °C, while station fitting reduced it by 0.129 °C. The reference matters. A marginal score cannot establish the value of ECC rank dependence. Assess it on joint paths or peak forecasts, with identical marginal samples. The separate [ten-member load reordering experiment](../../../code/scripts/hospital_forecast/engineered_weather_ecc.py) is distinct from propagating a calibrated 51-member weather ensemble through a load model.

### Visits, robustness and trust transfer

The [archived matched comparison](../../../code/scripts/hospital_forecast/forecast_input_ladder.py#L35-L94) holds the load, calendar and issued weather tree fixed in specification, refitting with log counts on D−2 and D−7 for D1. Counts for D−2 are assumed available by 16:30 on D−1. Training targets run 1 April–29 September 2024, validation 1–30 October and test 1 November–31 December. Only the test is wholly on standard time. [Paired loss changes](../../experiments/hospital_forecast/mobility/input_ladder/paired.csv) are in percentage points of site-scaled CRPS. Positive changes indicate worse forecasts.

| Added to load, calendar and issued temperature | D1 | D2 |
|---|---:|---:|
| Visits, 31 sites and 86,632 observations | +0.042 [−0.029, +0.099] | +0.007 [−0.034, +0.045] |
| Roads, same rows including missing features | −0.032 [−0.084, +0.043] | +0.054 [−0.004, +0.152] |
| Visits, restricted to fully observed inputs including roads, 16 sites and 38,506 observations | +0.008 [−0.045, +0.028] | −0.193 [−0.242, −0.155] |

There are just five [14-day blocks](../../../code/scripts/hospital_forecast/engineered_scores.py#L26-L39). Of 999 draws, 913 and 669 survive the positive-denominator check on the full and restricted samples. Treat intervals as descriptive. The D2 subset spans nine trusts, has median site change −0.037 and a single-site change as large as −2.211. A road-availability filter alters the sites and dates contributing to the visits comparison.

**New sensitivity.** December mean visits exceeded the January–October mean at all 31 sites, with median site ratio 1.539. The corresponding November ratio was 0.860. The change could reflect provider coverage or real activity. Of the 31 sites, 29 have scored readings on all 61 dates. On this fixed subset D1 visit loss changed by −0.005 points in November and +0.114 in December, +0.061 combined. Across all sites only 14 improved at D1. This supports a qualified finding of no clear average gain under these assumptions. It cannot establish equivalence or justify a purchase recommendation. [Forecasted visit features and seven-day release delays](../../experiments/hospital_forecast/mobility/engineering/vis_paired.csv) have also been tried with a different baseline including roads. Test realistic publication lags against the same weather baseline in later data.

**Two legacy transfer analyses answer different questions.** The [eight-week profile analysis](../hospital_forecasting/revision/mobility_profile_summary.csv) excludes each recipient trust when predicting daytime weekend retention. Adding visits to prior meter profiles changed MAE by −0.129 points [−0.269, +0.059]. The [121-site study](../trust_transfer/transfer_paper.tex#L67-L90) evaluates restricted history and peaks. Neither estimates unconditional D1 visit value in a new trust. See the [separate exploratory D1 replay](visit_transfer.py) for that test under assumed visit availability.

**Do not reuse the older transfer runner unchanged.** [Current code](../../../code/src/sense_energy/experiments/trust_transfer.py#L105-L182) estimates pooled hourly temperature slopes using all sites before excluding the held-out trust, then sends that feature into each fold. Pre-test observations from the recipient therefore affect fitting. [Recent ERA5 inputs and fallbacks](../../../code/src/sense_energy/experiments/trust_transfer_models.py#L255-L347) ignore release lag. The current runner has diverged from the archived methods, so these findings do not establish which version generated those scores. Fit every learned transform, scale used for model training, calibration and selector inside donor folds. Allow pre-issue recipient history only as the declared local input. Test that changing recipient labels outside its allowed input window leaves donor fits identical.

**Feature attribution.** The [older point tree](../../../code/scripts/hospital_forecast/trees.py#L78-L140) samples 6,000 scheduled held-out rows. For its [weather arm](../../experiments/hospital_forecast/main/shap.csv), mean absolute contributions on the weekly scale were 14.67% for the seven-day lag, 7.57% for the day lag and 3.44% for the fortnight lag. In its [mobility traffic arm](../../experiments/hospital_forecast/mobility/shap.csv), week-lagged and recent visits contributed 0.78% and 0.55%. These values explain fitted point predictions. They are neither estimates of forecast gain nor rankings for the final quantile models. Reconcile Daniel's inventory before closing feature groups. If retained, recompute at the median and upper quantile on the corrected models, with correlated lags grouped.

**Release controls.** [Local governance](../../../doc/data_governance.md) leaves key permissions unresolved and explicitly describes only the original campus licence. Confirm terms for the expanded archive, disclosure checks for maps and site-level examples, approved access instructions, publication acknowledgements, provider costs and delivery logs. Record unknown costs as unknown. Keep raw IDs, dated fine-grained records and exact location links restricted.

## Reproduce the new checks

Run the following Python block from the repository root with the local project environment and authorised source files. Set `PYTHONPATH=code/scripts/hospital_forecast:code/scripts/research_scope:code/src`. These checks read saved predictions and print aggregates only.

<details>
<summary>Python for zero-label, subgroup and month sensitivities</summary>

```python
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from design import load, positions
from spatial import LEVELS
from uncertainty import crps

root, k, a = load("main")
test = k.loc[k.split.eq("test")].reset_index(drop=True)
roster = pd.read_csv(root / "roster.csv").site
idx = pd.read_parquet("code/data/processed/elec/meter/series_index.parquet")
active = idx.coverage_in_grid.ge(0.10)
active |= ~active.groupby(idx.site_code).transform("any") & idx.n_observed.gt(0)
idx = idx[active & idx.site_code.isin(roster)]
src = ds.dataset(next(Path("code/data/external").glob("*nhs_trust_consumption_data.parquet")))
take = (
    ds.field("mpxn").isin(idx.series_id.tolist())
    & (ds.field("reading_type") == "1")
    & (ds.field("energy_type") == "elec")
)
z = src.to_table(columns=["datetime", "mpxn", "consumption"], filter=take).to_pandas()
z = z.drop_duplicates(["mpxn", "datetime"], keep="last")
m = z.pivot(index="datetime", columns="mpxn", values="consumption")
m = m.reindex(pd.to_datetime(a["utc"], unit="ns", utc=True))
tot = {s: m[g.series_id].sum(axis=1, min_count=len(g)) for s, g in idx.groupby("site_code")}
zero = {s: m[g.series_id].eq(0).any(axis=1) for s, g in idx.groupby("site_code")}
with np.load(root / "chronos3/native/d01/large_c32768.npz") as f:
    rows, large, levels = f["row"], f["forecast"], f["levels"]
test = test.iloc[rows]
pos, valid = positions(test)
j = test.j.to_numpy()[:, None]
y = a["y"][pos, j].astype(float)
raw = pd.DataFrame(tot)[roster].to_numpy()[pos, j]
extra = valid & ~np.isfinite(y) & np.isfinite(raw) & pd.DataFrame(zero)[roster].to_numpy()[pos, j]
old = valid & np.isfinite(y)
np.testing.assert_allclose(y[old], raw[old], rtol=1e-6)
y[extra] = raw[extra]
print(
    "extra, zero site total, sites",
    extra.sum(),
    (y[extra] == 0).sum(),
    test.site[extra.any(1)].nunique(),
)
for model in ["large", "lgb_q_calendar", "weekly_persistence"]:
    q, tau = (
        (large, levels)
        if model == "large"
        else (np.load(root / f"horizons/d01/{model}.npy")[rows], LEVELS)
    )
    for mask in [old, old | extra]:
        b = np.broadcast_to(j, y.shape)[mask]
        loss = crps(y[mask], q[mask], tau)
        scaled = 100 * np.mean(np.bincount(b, loss) / np.bincount(b, y[mask]))
        print(model, mask.sum(), round(scaled, 4), round(loss.mean(), 4))

from engineered_scores import SitePanel
from updated_mobility import source

for study in ["main", "mobility"]:
    root, k, a = load(study)
    test = k[k.split.eq("test")].reset_index(drop=True)
    panel = SitePanel(test, a)
    rows, slots = np.where(panel.mask)
    sites = pd.read_csv(root / "roster.csv").set_index("site")
    results = test.iloc[rows][["site", "day"]].reset_index(drop=True)
    results["trust"] = results.site.map(sites.organisation_name)
    results["y"] = panel.y
    if study == "main":
        flags = pd.read_parquet("code/data/interim/site_coverage_flags.parquet")
        passed = results.site.map(flags.set_index("site_code").coverage_flag).eq("ok")
        acute = results.site.map(sites.site_use_type).isin(
            ["General acute hospital", "Specialist hospital (acute only)"]
        )
        for h in [1, 14]:
            for length in [32768, 672]:
                filename = root / f"chronos3/native/d{h:02d}/large_c{length}.npz"
                with np.load(filename) as f:
                    ix = pd.Index(f["row"]).get_indexer(rows)
                    assert (ix >= 0).all()
                    q = f["forecast"][ix, slots]
                    results[str(length)] = crps(panel.y, q, f["levels"])
            q = np.load(root / f"horizons/d{h:02d}/lgb_q_calendar.npy")[panel.mask]
            results["tree"] = crps(panel.y, q, LEVELS)
            for sub in [results, results[passed], results[acute]]:
                totals = sub.groupby(["site", "trust"])[["32768", "672", "tree", "y"]].sum()
                scores = 100 * totals.drop(columns="y").div(totals.y, axis=0)
                trust = scores.groupby(level="trust").mean()
                print(
                    h,
                    len(totals),
                    scores.mean().round(4).to_dict(),
                    (trust["32768"] - trust.tree).mean(),
                )
    else:
        visits, _, _, crosswalk = source()
        v = visits[crosswalk.loc[sites.index].to_numpy()]
        for month in [11, 12]:
            ratio = v[v.index.month == month].mean() / v[v.index.month < 11].mean()
            print(month, ratio.median(), (ratio > 1).sum())
        base = np.load(root / "horizons/d01/lgb_q_weather.npy")[panel.mask]
        alt = np.load(root / "input_ladder/d01/weather_visits.npy")[panel.mask]
        results["delta"] = crps(panel.y, alt, LEVELS) - crps(panel.y, base, LEVELS)
        stable = results[results.groupby("site").day.transform("nunique").eq(61)]
        for sub in [
            results,
            stable,
            stable[stable.day.dt.month.eq(11)],
            stable[stable.day.dt.month.eq(12)],
        ]:
            t = sub.groupby("site")[["delta", "y"]].sum()
            print(len(t), (100 * t.delta / t.y).mean(), (t.delta < 0).sum())
```

</details>

This product contains data provided by The Oxford Partnership. Other than providing certain data sets, The Oxford Partnership has not been involved in the development of this product and accepts no responsibility whatsoever for the accuracy, completeness or reliability of this product, nor for any advice contained within it or for the use or reliance any reader may give to it.
