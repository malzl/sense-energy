"""Cross calibrated hospital marginals with shared, measured and forecast-analog rank templates."""

import argparse
import zlib

import numpy as np
import pandas as pd
from copula import MEMBERS, Copulas, error_ranks, grids, groups, independent_paths, order, pack
from copula_scores import score_day
from design import DATES
from engineered_calibration import train_history
from horizon_comparisons import intervals, paired
from horizon_design import LEADS, TZ, path_for
from horizon_joint import eligibility
from joblib import Parallel, delayed

MARGINS = ["raw", "emos", "residual", "rolling_residual", "selected"]
TRUST_METRICS = [
    "aggregate_ncrps",
    "aggregate_crps_kwh",
    "aggregate_coverage80",
    "aggregate_width80_kwh",
    "peak_ncrps",
    "peak_crps_kwh",
    "peak_coverage80",
    "peak_width80_kwh",
    "peak_timing_mae_h",
    "peak_timing_crps_h",
    "variogram_score",
]


def weather_free_signature(issued):
    # A site-level median load and 80% spread for the whole target day, both available at issue.
    return np.concatenate(
        [issued[..., 6].mean(axis=-2), (issued[..., 11] - issued[..., 1]).mean(axis=-2)], axis=-1
    )


def analog_distance(historical, target, donor_days, day, donor_off, off):
    """Fixed forecast, season and calendar distance on the forecast trust's own sites."""
    scale = np.maximum(
        1.4826 * np.median(np.abs(historical - np.median(historical, axis=0)), axis=0), 0.02
    )
    diff = np.clip((historical - target) / scale, -4, 4)
    shape = np.square(diff).mean(axis=-1)
    angle = (np.asarray(donor_days.dayofyear) - day.dayofyear) * 2 * np.pi / 365.25
    return shape + (1 - np.cos(angle)) + (donor_off != off).astype(float)


def donor_ranks(ensemble, size, rng):
    n = len(ensemble)
    ids = np.concatenate([rng.permutation(n) for _ in range((size + n - 1) // n)])[:size]
    selected = ensemble[ids]
    return order(selected + rng.uniform(-1e-8, 1e-8, selected.shape))


def evaluate_lead(out, a, test, hist, hmask, cutoff, roster, scale, study, lead):
    dest = out / "engineering"
    keys = test.loc[eligibility(test, a) & test.scheduled.to_numpy()]
    use = test.index.isin(keys.index)
    hn = np.load(path_for(out, "chronos2_load", lead, history=True), mmap_mode="r")
    hd, yh, qh = pack(hist.loc[hmask], hn[hmask], a)
    z = error_ranks(yh, qh, scale)
    days, y, raw = pack(keys, np.load(path_for(out, "chronos2_load", lead), mmap_mode="r")[use], a)
    forecasts = {"raw": raw}
    for margin in MARGINS[1:]:
        _, _, forecasts[margin] = pack(
            keys, np.load(dest / f"cal_d{lead:02d}_{margin}.npy", mmap_mode="r")[use], a
        )
    hd = pd.DatetimeIndex(hd)
    days = pd.DatetimeIndex(days)
    holidays = pd.Index(
        pd.concat([hist.loc[hist.holiday, "day"], test.loc[test.holiday, "day"]]).unique()
    )
    off = (days.dayofweek >= 5) | days.isin(holidays)
    hoff = (hd.dayofweek >= 5) | hd.isin(holidays)
    rows = []
    support = []
    for pool, name, js in groups(roster, yh):
        if pool != "trust":
            continue
        donors = np.isfinite(yh[:, :, js]).all(axis=(1, 2))
        n = donors.sum()
        if n < 8:
            continue
        coupling = Copulas(z[:, :, js])
        ch = weather_free_signature(qh[donors][:, :, js] / scale[js][None, None, :, None])
        hsig = weather_free_signature(raw[:, :, js] / scale[js][None, None, :, None])
        # Pack transposes to [day,half-hour,site]; all selected data are prior to the embargo.
        hobs = yh[donors][:, :, js]
        old = hd[donors]
        assert (old.max() + pd.Timedelta(1, unit="D")).tz_localize(TZ) <= cutoff
        for t in np.flatnonzero(np.isfinite(y[:, :, js]).all(axis=(1, 2))):
            day = days[t]
            seed = [413, zlib.crc32(name.encode()), day.toordinal()]
            rng = np.random.default_rng(seed)
            ranks = {
                k: v
                for k, v in coupling.ranks(rng, MEMBERS)
                if k in {"iid", "empirical_time", "empirical"}
            }
            # Matched iid / all-donor ranks exactly reproduce the earlier joint replay.
            other = np.random.default_rng([*seed, 239])
            # Give the observed-load and residual templates exactly the same donor
            # IDs and tie breaking; the separate legacy arm verifies reproducibility.
            ranks["schaake"] = donor_ranks(hobs, MEMBERS, np.random.default_rng([*seed, 240]))
            ranks["schaake_residual_control"] = donor_ranks(
                coupling.history, MEMBERS, np.random.default_rng([*seed, 240])
            )
            distance = analog_distance(ch, hsig[t], old, day, hoff[donors], off[t])
            count = min(int(n), max(8, min(32, int(np.ceil(n / 3)))))
            near = np.argsort(distance, kind="stable")[:count]
            ranks["analog"] = donor_ranks(
                coupling.history[near], MEMBERS, np.random.default_rng([*seed, 241])
            )
            # Equal template size isolates the information in the analog choice.
            random_ids = np.random.default_rng([*seed, 242]).choice(n, count, replace=False)
            ranks["random_subset"] = donor_ranks(
                coupling.history[random_ids], MEMBERS, np.random.default_rng([*seed, 241])
            )
            ranks["analog_time"] = independent_paths(ranks["analog"], other)
            support.append(
                dict(
                    lead=lead,
                    group=name,
                    day=day,
                    sites=len(js),
                    historical_donors=n,
                    analog_donors=count,
                    donor_daytype_match=np.mean(hoff[donors][near] == off[t]),
                    earliest_analog_target=old[near].min(),
                    latest_analog_target=old[near].max(),
                    earliest_test_issue=cutoff.isoformat(),
                )
            )
            for margin, curve in forecasts.items():
                samples = grids(curve[t][:, js], MEMBERS)
                for method, rank in ranks.items():
                    scenario = np.take_along_axis(samples, rank, axis=0)
                    scores = score_day(scenario, y[t][:, js], scale[js])
                    rows.append(
                        dict(
                            lead=lead,
                            group=name,
                            day=day,
                            sites=len(js),
                            model=margin,
                            method=method,
                            **scores,
                        )
                    )
    daily = pd.DataFrame(rows)
    # Detect accidental changes in rosters, donor day order or random-number consumption.
    benchmark = pd.read_csv(out / "horizons/trust_days.csv", parse_dates=["day"])
    reference = benchmark[(benchmark.pool == "trust") & (benchmark.lead == lead)]
    old_rows = daily[
        daily.model.eq("raw") & daily.method.isin(["iid", "empirical_time", "empirical"])
    ]
    keys = ["group", "day", "method"]
    existing = (
        reference[reference.method.isin(old_rows.method.unique())].set_index(keys).sort_index()
    )
    check = old_rows.set_index(keys).sort_index()
    assert check.index.equals(existing.index)
    np.testing.assert_allclose(check[TRUST_METRICS], existing[TRUST_METRICS], rtol=3e-7, atol=1e-7)
    return daily, pd.DataFrame(support)


def summarize(daily, study):
    keys = ["lead", "model", "method"]
    sums = daily.groupby(keys + ["group"])[TRUST_METRICS].mean().groupby(keys).mean()
    counts = daily.groupby(keys).agg(
        trusts=("group", "nunique"), dates=("day", "nunique"), trust_days=("day", "size")
    )
    summary = sums.join(counts).reset_index()
    # Report aggregate and peak coverage in percent consistently with the marginal scores.
    for col in ("aggregate_coverage80", "peak_coverage80"):
        summary[col] *= 100
    pairs = []
    for lead, part in daily.groupby("lead"):
        lookup = {(m, c): sl for (m, c), sl in part.groupby(["model", "method"])}
        for (m, c), sl in lookup.items():
            refs = []
            if m != "raw":
                refs.append(("raw", c))
            if m == "rolling_residual":
                refs.append(("residual", c))
            if c in ["schaake", "analog", "empirical_time"]:
                refs.append((m, "empirical"))
            if c == "empirical":
                refs.extend([(m, "empirical_time"), (m, "iid")])
            if c == "analog":
                refs.extend([(m, "analog_time"), (m, "random_subset")])
            if c == "schaake":
                refs.append((m, "schaake_residual_control"))
            for rm, rc in refs:
                ref = lookup[rm, rc]
                diff = paired(
                    sl,
                    ref,
                    TRUST_METRICS,
                    ["aggregate_mean_kwh", "peak_actual_kwh", "site_scale_sum_kwh", "sites"],
                )
                if len(diff) != len(sl) or len(diff) != len(ref):
                    raise ValueError("Missing paired trust-days")
                interval = intervals(diff, pd.Timestamp(DATES[study][4]), 14, True, "paired_14d")
                pairs.append(
                    interval.assign(
                        lead=lead, model=m, method=c, reference_model=rm, reference_method=rc
                    )
                )
    return summary, pd.concat(pairs, ignore_index=True)


def one_lead(study, h):
    out, a, test, hist, hmask, cutoff = train_history(study)
    local = (
        pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert(TZ).tz_localize(None).normalize()
    )
    trained = (local >= DATES[study][0]) & (local <= DATES[study][1])
    scale = np.nanmean(a["y"][trained], axis=0, dtype="float64")
    roster = pd.read_csv(out / "roster.csv")
    daily, donors = evaluate_lead(out, a, test, hist, hmask, cutoff, roster, scale, study, h)
    summary, contrasts = summarize(daily, study)
    print(study, h, len(daily), "matched trust scenarios scored", flush=True)
    return summary, contrasts, donors


def run(study, jobs=1):
    from windows import OUT

    out = OUT / study
    results = Parallel(n_jobs=jobs)(delayed(one_lead)(study, h) for h in LEADS)
    summaries, contrasts, support = zip(*results, strict=True)
    for name, pieces in [("trust", summaries), ("trust_paired", contrasts), ("donors", support)]:
        path = out / "engineering" / f"cal_{name}.csv"
        tmp = path.with_suffix(".tmp")
        pd.concat(pieces, ignore_index=True).to_csv(tmp, index=False)
        tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", choices=list(DATES), nargs="+")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    for cohort in args.studies:
        run(cohort, args.jobs)
