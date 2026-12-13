"""Tail-grid sensitivity of Chronos-2 coincident trust peaks at 1, 2, 3, 7 and 14 days.

Replay native heads once per issue. Match the archived joint study's complete trust-days,
training means, historical residual ranks, all-lead eligibility and 64 common members.
"""

import argparse
import os
import zlib

import numpy as np
import pandas as pd
from chronos_internal_site import native_grid
from copula import MEMBERS, Copulas, error_ranks, grids, groups, pack
from copula_dates import historical_issues
from copula_scores import score_day
from design import DATES, load
from horizon_comparisons import intervals, paired
from horizon_design import LEADS, TZ, at_lead, path_for
from horizon_foundation import initialize
from horizon_joint import eligibility
from spatial import LEVELS

METHODS = ["iid", "empirical_time", "empirical"]
METRICS = [
    "aggregate_ncrps",
    "aggregate_coverage80",
    "aggregate_width80_kwh",
    "peak_ncrps",
    "peak_crps_kwh",
    "peak_coverage80",
    "peak_width80_kwh",
    "peak_timing_mae_h",
    "peak_timing_crps_h",
]
TRUTH = ["aggregate_mean_kwh", "peak_actual_kwh", "site_scale_sum_kwh"]


def summarize(study, daily, archived):
    keys = ["study", "lead", "method", "grid"]
    groups = daily.groupby(keys)
    counts = groups.agg(
        trust_days=("group", "size"), trusts=("group", "nunique"), dates=("day", "nunique")
    )
    summary = counts.join(
        daily.groupby([*keys, "group"])[METRICS].mean().groupby(keys).mean()
    ).reset_index()
    anchor = pd.Timestamp(DATES[study][4])
    comparisons = []
    audit = []
    for (lead, method), g in daily.groupby(["lead", "method"]):
        arms = {name: part for name, part in g.groupby("grid")}
        old = archived[archived.lead.eq(lead) & archived.method.eq(method)]
        replay = paired(arms["archive13"], old, METRICS, TRUTH)
        if len(replay) != len(old) or len(old) != len(arms["archive13"]):
            raise ValueError("Archived and replayed trust-day supports disagree")
        for metric in METRICS:
            delta = replay[metric]
            audit.append(
                dict(
                    study=study,
                    lead=lead,
                    method=method,
                    metric=metric,
                    trust_days=len(delta),
                    mean_difference=delta.mean(),
                    max_abs_difference=delta.abs().max(),
                )
            )
        for m, ref in [
            ("interior19", "archive13"),
            ("native21", "interior19"),
            ("native21", "archive13"),
        ]:
            diff = paired(arms[m], arms[ref], METRICS, TRUTH)
            if len(diff) != len(old):
                raise ValueError("Trust arms do not share the archive trust-day support")
            for days in (14, 28):
                comparisons.append(
                    intervals(diff, anchor, days, True, f"all_dates_{days}d").assign(
                        study=study, lead=lead, method=method, grid=m, reference=ref
                    )
                )
    return summary, pd.concat(comparisons, ignore_index=True), pd.DataFrame(audit)


def run(study, network):
    out, k, a = load(study)
    test = k[k.split.eq("test")]
    hist = historical_issues(k)
    deadline = at_lead(test, a, max(LEADS)).issue.min()
    closed = (hist.day + pd.Timedelta(days=1)).dt.tz_localize(TZ) <= deadline
    eligible_hist = closed.to_numpy() & eligibility(hist, a)
    eligible_test = test.scheduled.to_numpy() & eligibility(test, a)
    keys = test.loc[eligible_test]
    roster = pd.read_csv(out / "roster.csv")
    calendar = (
        pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert(TZ).tz_localize(None).normalize()
    )
    fitted = (calendar >= DATES[study][0]) & (calendar <= DATES[study][1])
    scale = np.nanmean(a["y"][fitted], axis=0, dtype=np.float64)
    native = np.asarray(network.quantiles)
    levels = {"archive13": LEVELS, "interior19": native[1:-1], "native21": native}
    idx = {arm: [network.quantiles.index(tau) for tau in lv] for arm, lv in levels.items()}
    daily = []
    for lead in LEADS:
        archive_hist = np.load(path_for(out, "chronos2_load", lead, history=True), mmap_mode="r")
        _, yh, qh = pack(hist.loc[eligible_hist], archive_hist[eligible_hist], a)
        residuals = error_ranks(yh, qh, scale)
        raw, _ = native_grid(network, at_lead(test, a, lead), a)
        raw = raw[eligible_test]
        curves = {}
        for arm, lv in levels.items():
            ordered = np.maximum(0, np.sort(raw[..., idx[arm]], axis=-1))
            days, y, curves[arm] = pack(keys, ordered, a, lv)
        for pool, name, js in groups(roster, yh):
            if pool != "trust":
                continue
            cal = residuals[:, :, js]
            nc = int(np.isfinite(cal).all(axis=(1, 2)).sum())
            if nc < 8:
                continue
            coupling = Copulas(cal)
            for d in np.flatnonzero(np.isfinite(y[:, :, js]).all(axis=(1, 2))):
                day = pd.Timestamp(days[d])
                rng = np.random.default_rng([413, zlib.crc32(name.encode()), day.toordinal()])
                ranks = {m: rank for m, rank in coupling.ranks(rng, MEMBERS) if m in METHODS}
                for arm, lv in levels.items():
                    marginal = grids(curves[arm][d][:, js], MEMBERS, lv)
                    for method, rank in ranks.items():
                        scenario = np.take_along_axis(marginal, rank, axis=0)
                        stats = score_day(scenario, y[d][:, js], scale[js])
                        daily.append(
                            dict(
                                study=study,
                                lead=lead,
                                group=name,
                                sites=len(js),
                                day=day,
                                donors=nc,
                                method=method,
                                grid=arm,
                                **{key: stats[key] for key in [*TRUTH, *METRICS]},
                            )
                        )
        print(study, lead, "scored", len(daily), flush=True)
    daily = pd.DataFrame(daily)
    archived = pd.read_csv(out / "horizons/trust_days.csv", parse_dates=["day"]).query(
        "pool == 'trust'"
    )
    summary, comparisons, audit = summarize(study, daily, archived)
    destination = out / "chronos_internal"
    destination.mkdir(exist_ok=True)
    for name, table in [
        ("days", daily),
        ("summary", summary),
        ("paired", comparisons),
        ("replay", audit),
    ]:
        path = destination / f"trust_{name}.csv"
        temp = path.with_suffix(".tmp")
        table.to_csv(temp, index=False)
        temp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("studies", choices=list(DATES), nargs="+")
    args = p.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model = initialize("chronos2")
    for study in args.studies:
        run(study, model)
