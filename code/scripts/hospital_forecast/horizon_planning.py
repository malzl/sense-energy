"""Chronos site-level energy and peak scenarios for complete 7- and 14-day windows."""

import argparse
import os
import zlib

import numpy as np
import pandas as pd
from copula import MEMBERS, error_ranks, grids, order
from copula_dates import historical_issues
from copula_scores import _scalar_scores
from design import DATES, load
from horizon_design import TZ, at_lead
from horizon_foundation import LEVELS, batches, initialize


def window_manifest(base, arrays, h, limit=None):
    rows = at_lead(base, arrays, h)
    maximum = int((rows["first"] + rows.n - 1 - rows["last"]).max())
    # Each window begins at midnight following its issue and includes the end date.
    start = (rows.day - pd.Timedelta(h - 1, unit="D")).dt.tz_localize(TZ).dt.tz_convert("UTC")
    stop = (rows.day + pd.Timedelta(1, unit="D")).dt.tz_localize(TZ).dt.tz_convert("UTC")
    before_scoring = rows.scheduled if limit is None else stop.lt(limit)
    rows = rows.loc[before_scoring].copy()
    utc = pd.to_datetime(arrays["utc"], unit="ns", utc=True)
    rows["start"] = utc.get_indexer(start.loc[rows.index])
    rows["stop"] = rows["first"] + rows.n
    if (rows.start < 0).any() or (rows.start <= rows["last"]).any():
        raise ValueError("Invalid prediction window")
    rows["regular"] = rows.stop - rows.start == 48 * h
    count = np.vstack(
        [
            np.zeros((1, arrays["y"].shape[1]), dtype="int32"),
            np.cumsum(np.isfinite(arrays["y"]), axis=0, dtype="int32"),
        ]
    )
    rows["complete"] = (
        count[rows.stop, rows.j] - count[rows.start, rows.j] == rows.stop - rows.start
    )
    keep = rows.eligible & rows.regular & rows.complete
    return rows, rows.loc[keep].reset_index(drop=True), maximum


def path_panel(model, keys, arrays, h, maximum):
    offsets = np.arange(48 * h)
    y = arrays["y"][keys.start.to_numpy()[:, None] + offsets, keys.j.to_numpy()[:, None]]
    q = np.empty((len(keys), len(offsets), len(LEVELS)), dtype="float32")
    gap = (keys.start - keys["last"] - 1).to_numpy()
    if (gap < 0).any() or (gap + len(offsets) > maximum).any():
        raise ValueError("Scored window exceeds model forecast")
    for sl, pred in batches("chronos2", model, keys, arrays, maximum):
        steps = gap[sl, None] + offsets
        q[sl] = np.maximum(0, np.sort(np.take_along_axis(pred, steps[:, :, None], axis=1)))
    if not (np.isfinite(q).all() and np.isfinite(y).all()):
        raise ValueError("A retained marginal or observation is missing")
    return y, q


def overlap(days, h):
    end = np.sort(pd.to_datetime(days).to_numpy("datetime64[D]").astype(int))
    if not len(end):
        return dict(overlapping_pairs=0, unique_calendar_days=0, max_disjoint=0)
    pairs = (np.arange(len(end)) - end.searchsorted(end - h + 1)).sum()
    count = 0
    previous = end[0] - h
    for day in end:
        if day - previous >= h:
            count += 1
            previous = day
    return dict(
        overlapping_pairs=int(pairs),
        unique_calendar_days=int(h + np.minimum(np.diff(end), h).sum()),
        max_disjoint=count,
    )


def permutations(z, rng):
    # Both arms use each of the same 64 half-hour marginal levels exactly once.
    members = MEMBERS
    shape = (members, z.shape[1], 1)
    yield "independent_halfhours", order(rng.uniform(size=shape))[:, :, 0]
    ids = np.concatenate([rng.permutation(len(z)) for _ in range((members + len(z) - 1) // len(z))])
    donor = z[ids[:members], :, None] + rng.uniform(-1e-8, 1e-8, shape)
    yield "empirical_paths", order(donor)[:, :, 0]


def evaluate(study, model):
    out, issues, arrays = load(study)
    test = issues[issues.split.eq("test")]
    history = historical_issues(issues)
    cutoff = at_lead(test, arrays, 14).issue.min().tz_convert("UTC")
    local = (
        pd.to_datetime(arrays["utc"], unit="ns", utc=True)
        .tz_convert(TZ)
        .tz_localize(None)
        .normalize()
    )
    fit = (local >= DATES[study][0]) & (local <= DATES[study][1])
    scale = np.nanmean(arrays["y"][fit], axis=0, dtype=np.float64)
    days, support = [], []
    for h in (7, 14):
        cbase, cal, cmax = window_manifest(history, arrays, h, cutoff)
        tbase, pred, tmax = window_manifest(test, arrays, h)
        cy, cq = path_panel(model, cal, arrays, h, cmax)
        ty, tq = path_panel(model, pred, arrays, h, tmax)
        for j, site in issues[["j", "site"]].drop_duplicates().itertuples(index=False, name=None):
            ci = np.flatnonzero(cal.j.eq(j))
            ti = np.flatnonzero(pred.j.eq(j))
            # Match the established daily empirical copula's minimum support.
            enough = len(ci) >= 8
            for pool, base, retained in [
                ("history", cbase, cal.iloc[ci]),
                ("test", tbase, pred.iloc[ti]),
            ]:
                b = base[base.j.eq(j)]
                support.append(
                    dict(
                        study=study,
                        days_ahead=h,
                        site=site,
                        pool=pool,
                        cutoff_utc=cutoff.isoformat(),
                        candidates=len(b),
                        origin_eligible=int(b.eligible.sum()),
                        eligible_regular=int((b.eligible & b.regular).sum()),
                        complete=len(retained),
                        sufficient_donors=enough,
                        **overlap(retained.day, h),
                    )
                )
            if not (enough and len(ti)):
                continue
            z = error_ranks(cy[ci], cq[ci], scale[j])
            for i in ti:
                date = pred.day.iloc[i]
                rng = np.random.default_rng([413, zlib.crc32(site.encode()), date.toordinal(), h])
                marginals = grids(tq[i], MEMBERS)
                for method, rank in permutations(z, rng):
                    scenarios = np.take_along_axis(marginals, rank, axis=0)
                    for quantity, op, denom in [
                        ("total", np.sum, scale[j] * 48 * h),
                        ("peak", np.max, scale[j]),
                    ]:
                        obs = float(op(ty[i].astype("float64")))
                        draws = op(scenarios, axis=1)
                        scores = _scalar_scores(draws, obs, quantity)
                        crps = scores[f"{quantity}_crps_kwh"]
                        days.append(
                            dict(
                                study=study,
                                days_ahead=h,
                                site=site,
                                start_day=date - pd.Timedelta(h - 1, unit="D"),
                                end_day=date,
                                issue=pred.issue.iloc[i],
                                donors=len(ci),
                                method=method,
                                quantity=quantity,
                                actual_kwh=obs,
                                crps_kwh=crps,
                                ncrps_pct=100 * crps / denom,
                                coverage80=scores[f"{quantity}_coverage80"],
                                width80_kwh=scores[f"{quantity}_width80_kwh"],
                            )
                        )
        print(study, h, len(cal), len(pred), "complete history/test", flush=True)
    days = pd.DataFrame(days)
    support = pd.DataFrame(support)
    identity = ["site", "end_day"]
    matched = days.drop_duplicates(["days_ahead", *identity]).groupby(identity).days_ahead.nunique()
    days["matched_both_horizons"] = days.set_index(identity).index.isin(
        matched[matched.eq(2)].index
    )
    keys = ["study", "days_ahead", "method", "quantity"]
    metrics = ["crps_kwh", "coverage80", "width80_kwh", "ncrps_pct"]
    g = days.groupby(keys)
    counts = g.agg(
        site_windows=("site", "size"),
        sites=("site", "nunique"),
        target_dates=("end_day", "nunique"),
        matched_across_horizons=("matched_both_horizons", "sum"),
    )
    result = []
    for label, grouped in [
        ("site_window", g[metrics].mean()),
        ("site_equal", days.groupby([*keys, "site"])[metrics].mean().groupby(keys).mean()),
    ]:
        result.append(counts.join(grouped).assign(weighting=label).reset_index())
    tables = {"days": days, "support": support, "summary": pd.concat(result, ignore_index=True)}
    for suffix, table in tables.items():
        path = out / "horizons" / ("planning_" + suffix + ".csv")
        temp = path.with_suffix(".tmp")
        table.to_csv(temp, index=False)
        temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", choices=list(DATES), nargs="+")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    network = initialize("chronos2")
    for study in args.studies:
        evaluate(study, network)
