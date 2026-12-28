# Weekly electricity demand in Great Britain and 14 European countries

The [paired comparisons](results.md) assess the cost of preserving the distribution of weekly peaks when a forecast also has to describe changes in demand between adjacent hours. All experiments use the archived Chronos-2 checkpoint and fixed settings from the [weekly benchmark](../neural_load/README.md) and [protected forecasts](../preserved/repair.py). Neither panel contributed to the design of the protected method. Both archives appeared in other work in this project. The weekly joint forecasts and their evaluation are new.

## What the comparison shows

The unrestricted mixture changed the distribution of the weekly peak at every origin. Peak CRPS increased by 7.63% on British demand and 3.20% on the European panel relative to the historical ranks. With protection up to 5%, the peak distribution remained unchanged. Relative to the unrestricted mixture, ramp CRPS fell by 1.93% in Great Britain and by 0.15% across Europe. Neither paired interval excluded zero. The experiment did not specify an equivalence margin.

At 20% protection the cost in ramp CRPS relative to the unrestricted mixture was 1.23% in Great Britain and 3.79% across Europe. Only the European interval excluded zero. Both panels still improved over historical ranks by 32.35% and 12.61%, respectively. The validation procedure chose two smoothing sweeps at each protection level on both panels. [The comparison with this single proposal](single.csv) shows a benefit of the fitted weights at 0% and 5% in Europe. The weights on British demand assigned essentially all mass to this single proposal at 5% and 20%.

## Data and coverage

Contains NESO open data. The [NESO Historic Demand Data](https://www.neso.energy/data-portal/historic-demand-data) give national demand in Great Britain at half-hour intervals. All 133,774 values from 1 January 2019 through 18 August 2026 are positive. All rows in the 2026 extract are flagged as actuals. Each settlement period counts elapsed half-hours from local midnight in Europe/London. We convert the start of each interval to UTC and average pairs of consecutive values to obtain hourly power. Independent reconstruction of the period numbers agrees with every row of the archive and all timestamps in the earlier processed table. The eight 46-period days and seven 50-period days appear in [the clock audit](neso_clock_changes.csv).

For continental and Irish demand we use [the ESDF archive of Lu et al.](https://github.com/hkuedl/Heat-Cold_Wave_Load_Forecasting/tree/0036608424c12597a4dbebf564842593831d0b54). We exclude Belgium, Germany, Hungary and the Netherlands because they also occur in the earlier fev ENTSO-E panel. The remaining 14 series contain strictly positive hourly loads with no internal gaps. We discard incomplete calendar weeks at each end. The timestamps follow a continuous hourly clock without a time zone label. We retain those timestamps. To check for seasonal offsets we compare the four excluded series with the earlier fev archive at shifts from −2 to +2 hours. Correlation is highest at [zero lag for all eight country and season pairs](europe_clock_check.csv). This check cannot establish the absolute time zone of the original meters.

Each series begins with four complete weeks for context, followed by 28 weeks for forecast errors and 52 weeks to fit the mixture. Every subsequent complete week enters the test. The British test spans 17 August 2020 to 16 August 2026 and contains 313 origins. Its final 260 weeks and 40 weeks begin on 23 August 2021 and 10 November 2025, respectively. Neither subset triggers a refit. The European test starts on 15 August 2016, with 124–136 weeks per country and 1,816 country-weeks in total. The [European dates](europe_dates.csv) and [British dates](neso_dates.csv) give exact boundaries. The additional PJM archive contains gaps, repeated dates and runs of constant or zero load. We excluded it before forecasting.

## Forecasts and comparisons

All forecasts cover Monday 00:00 through Sunday 23:00. Chronos-2 uses the preceding 672 hours of load to forecast 28 quantiles for each of the next 168 hours. The initial trajectories use the ranks of standardised errors in the previous 28 completed weeks. No covariates or forward imputation enter these forecasts. Test labels enter the history of later forecasts only once the label week has ended. The evaluation assumes that the latest hour is available at the origin. We lack archived publication delays and revision histories. Earlier dates may also overlap with pretraining. The final 40 British weeks provide a separate recent comparison.

At each power limit, each candidate preserves the hourly empirical distributions and every value within that limit of the original maximum of its trajectory. Source and repaired maxima, their positions and the protected values agree exactly. With zero protection only the maxima and their positions must remain fixed. A limit of 20% protects against any reduction schedule bounded at each hour by one fifth of the mean demand of the previous four weeks. This is a property of the forecasts and does not establish that the schedule is feasible.

The nine proposals and the static weights follow the original code. The objective equally weights CRPS for weekly mean demand and the largest absolute hourly change, each scaled by its own training reference CRPS. We also fit ramp CRPS alone. All scores first divide the load by its mean over the previous four weeks. Scores for individual scalar quantities use 100 times CRPS on this scale. The column `total` gives the score of mean hourly demand, which is proportional to the weekly total. The probes `peak_14h` and `ramp_14h` concern the largest 14-hour moving average and largest absolute change over a lag of 14 hours.

The unconstrained mixture uses the same proposals, objective, optimisation and seeds. It allows all assignments. One and two unrestricted smoothing sweeps use exactly the same assignment rule. The separate `smooth` benchmark instead smooths the normal scores of historical ranks. The comparison with earlier joint and scalar controls uses the [same selection rule](../neural_load/weekly_controls.py). The first 41 training weeks fit each control. The last 11 choose the lowest ramp CRPS among 16 joint forecasts or three direct scalar recalibrations. Selected controls are refitted on all 52 weeks. Scalar controls do not produce a joint forecast. To check whether fitted weights add value we also select the best individual protected proposal at each limit on those same 11 weeks. This comparison uses only pre-test rows for selection.

Each country has equal weight. The 95% paired intervals use 3,999 exponential reweightings of shared two-week blocks and series, conditional on model fits. They quantify score differences on this panel. They do not address unknown pretraining exposure, revisions to historical demand or selection across exploratory experiments. The shorter British subsets overlap the full period.

The control run reproduces the reported peak, mean and ramp scores and their interval endpoints to within 10⁻⁸. A separate pass with only training rows selects the single protected proposal. Its batch composition differs from the original pass. The largest absolute change in any fitted mixture weight in this check was 4.91 × 10⁻⁶.

## Reproduction

Run in this directory in the project environment. The scripts use local snapshots only. Source hashes are checked against the manifests in this directory. The independent clock audit additionally reads the local fev data and the earlier NESO interim table. No case-level load, trajectories or model files are written.

```sh
python -B clocks.py
python -B additional.py
python -B controls.py
python -B single.py
python -B summarise.py
```

[Paired scores](paired.csv) give the protected mixture relative to each comparator. [Peak distances](price.csv) compare the original and revised peak distributions using the first Wasserstein distance. The task files ending in `_chronos_scores.csv` include all scalar and multivariate scores. The files ending in `_controls.csv` report paired tests versus controls. The files ending in `_validation.csv` and `_cost.csv` give the control selection and the fit weights, respectively.
