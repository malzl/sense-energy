"""Audit H6-H8 on existing local forecast grids. Writes only aggregate operations_*.csv."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "experiments" / "hospital_forecast_v2"
OLD = HERE.parent / "hospital_forecasting_audit"
LEVELS = np.array([0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95])
Q7 = np.array([0, 1, 3, 6, 9, 11, 12])
A, B, C, W = ("large_c32768_" + s for s in ["none", "flag", "tempclim", "temp"])
MODELS = [
    B,
    A,
    C,
    W,
    "lgb_long",
    "lgb_long_refit",
    "lgb_calendar",
    "kde_holiday",
    "weekly_analogue",
    "climatology",
]
DRAWS = 3999


def save(name, table):
    table.to_csv(HERE / f"operations_{name}.csv", index=False, float_format="%.9g")


def probability(q, bound):
    """Compare the archived approximation with exact comonotonic exceedance."""
    peak = q.max(axis=1)
    stored = 1 - np.array([np.interp(t, v, LEVELS) for t, v in zip(bound, peak, strict=True)])
    # With one common uniform rank, the excursion set is a union of nested upper
    # intervals. Integrate each marginal first, allowing point masses at the edges.
    count = (q <= bound[:, None, None]).sum(axis=2)
    lo = (count - 1).clip(0, len(LEVELS) - 2)
    x0 = np.take_along_axis(q, lo[:, :, None], axis=2)[:, :, 0]
    x1 = np.take_along_axis(q, (lo + 1)[:, :, None], axis=2)[:, :, 0]
    frac = np.divide(
        bound[:, None] - x0,
        x1.astype(float) - x0,
        out=np.zeros_like(x0, dtype=float),
        where=x1 > x0,
    )
    f = LEVELS[lo] + frac * (LEVELS[lo + 1] - LEVELS[lo])
    exact = 1 - np.where(count == 0, 0, np.where(count == len(LEVELS), 1, f)).min(axis=1)
    return stored, exact, peak[:, 6] / bound


def bootstrap(blocks, draws=DRAWS):
    n = blocks.max() + 1
    return np.random.default_rng(413).multinomial(n, np.full(n, 1 / n), size=draws)


def new_matches(order, draws, event, blocks):
    """Rerank and rematch the realised positive count within every resample."""
    n_event = draws @ np.bincount(blocks, weights=event)
    assert np.min(n_event) > 0
    out = np.empty(len(draws))
    for k in range(0, len(draws), 64):
        w = draws[k : k + 64, blocks[order]].astype(np.int32)
        total = n_event[k : k + 64]
        cut = w.cumsum(axis=1, dtype=np.int32) - total[:, None]
        # Partial copies at the cutoff are identical observations.
        take = np.maximum(0, w - np.maximum(0, cut))
        out[k : k + 64] = 100 * (1 - (take * event[order]).sum(1) / total)
    return out


def checks():
    cases = pd.read_parquet(EXP / "cases/d01.parquet")
    cases = cases[cases.split.eq("test") & cases.eligible].reset_index(drop=True)
    roster = pd.read_csv(EXP / "roster.csv").sort_values("j")
    j = cases.j.to_numpy()
    assert np.array_equal(roster.site.to_numpy()[j], cases.site)
    scale = roster.scale_kwh.to_numpy()[j]
    days = pd.factorize(cases.day, sort=True)[0]
    with np.load(EXP / "panel.npz") as f:
        y0 = f["y"]
        day = pd.to_datetime(f["day"][::48])
    prior = (day >= "2023-06-01") & (day <= "2025-03-30")
    maxima = y0.reshape(len(day), 48, -1)[prior].max(axis=1)
    bound = np.nanquantile(maxima, 0.9, axis=0)[j]
    y = y0[cases["first"].to_numpy()[:, None] + np.arange(48), j[:, None]]
    allowed = ~cases.clock_change.to_numpy()
    full = allowed & np.isfinite(y).all(axis=1)
    event = full & (y.max(axis=1) > bound)
    assert (full.sum(), event.sum()) == (23467, 2260)
    blocks = ((cases.day - cases.day.min()).dt.days // 14).to_numpy()
    draws = bootstrap(blocks)
    bs_events = draws @ np.bincount(blocks, weights=event)
    previous = json.loads((EXP / "warning/summary.json").read_text())["models"]
    rows, wis, reps = [], {}, {}
    for model in MODELS:
        q = np.load(EXP / f"forecasts/d01/{model}.npy", mmap_mode="r")
        assert q.shape == (len(cases), 48, 13) and np.isfinite(q).all()
        assert np.all(q[:, :, 1:] >= q[:, :, :-1])
        if model in (B, C, W):
            d = y[:, :, None].astype(float) - q[:, :, Q7]
            wis[model] = (
                200 * np.maximum(d * LEVELS[Q7], d * (LEVELS[Q7] - 1)).mean(2) / scale[:, None]
            )
        stored, exact, ratio = probability(q, bound)
        for label, p in [("archived", stored), ("constant_tail", exact)]:
            rank = np.lexsort((j, -ratio, -p))
            usable = rank[full[rank]]
            top = np.zeros(len(event), bool)
            top[usable[: event.sum()]] = True
            score = (p - event) ** 2
            missed = 100 * (event & ~top).sum() / event.sum()
            if label == "archived" and model in previous:
                prev = previous[model]
                np.testing.assert_allclose(
                    [missed, score[full].mean()],
                    [100 * prev["missed_at_matched_rate"], prev["brier"]],
                    atol=1e-8,
                )
            # Fixed review capacity per date, before checking that date's outcomes.
            order = np.lexsort((j, -ratio, -p, days))
            pos = np.arange(len(order)) - np.repeat(
                np.cumsum(np.r_[0, np.bincount(days)[:-1]]), np.bincount(days)
            )
            within = np.empty_like(order)
            within[order] = pos
            decisions = {"matched": top, "fixed20": allowed & (p >= 0.2)}
            for n in (4, 7, 10):
                decisions[f"daily{n}"] = allowed & (within < n)
            for rule, calls in decisions.items():
                stat = dict(
                    model=model,
                    probability=label,
                    rule=rule,
                    eligible=int(allowed.sum()),
                    verified=int(full.sum()),
                    events=int(event.sum()),
                    issued=int(calls.sum()),
                    unverified=int((calls & ~full).sum()),
                    missed=int((event & ~calls).sum()),
                    false_positive=int((full & ~event & calls).sum()),
                    miss_pct=100 * (event & ~calls).sum() / event.sum(),
                    mean_p=p[full].mean(),
                    brier=score[full].mean(),
                    edge_fraction=((p[full] < 0.050001) | (p[full] > 0.949999)).mean(),
                )
                if rule == "matched" and label == "archived":
                    bs = new_matches(usable, draws, event, blocks)
                elif rule != "matched":
                    bs = 100 * (draws @ np.bincount(blocks, weights=event & ~calls)) / bs_events
                else:
                    bs = None
                if bs is not None:
                    if model == B:
                        reps[label, rule] = bs
                    low, high = np.quantile(bs - reps[label, rule], [0.025, 0.975])
                    stat.update(lo_miss_vs_flag=low, hi_miss_vs_flag=high)
                rows.append(stat)
    tab = pd.DataFrame(rows)
    save("warnings", tab)
    print(
        tab[(tab.probability == "archived") & tab.rule.isin(["matched", "daily7"])]
        .round(5)
        .to_string(index=False)
    )
    return cases, wis, j, allowed, roster


def check_inputs(cases, allowed):
    """Align the issue-day control directly from archived 6-hourly source knots."""
    from pyarrow import dataset as ds

    with np.load(EXP / "inputs/temperature_test_d01.npz") as f:
        assert np.array_equal(f["day"], cases.day) and np.array_equal(f["j"], cases.j)
        assert f["complete"].all()
        future = f["future"]
        past = f["past"]
        assert future.shape == (len(cases), 63)
        r = cases["last"].to_numpy()[:, None] - np.arange(336)
        pre = past[r, cases.j.to_numpy()[:, None]].mean(1, dtype=float)
        np.testing.assert_allclose(f["pre7_mean"], pre, atol=2e-5)
        np.testing.assert_allclose(f["issued_mean"], future[:, 15:].mean(1, dtype=float), atol=2e-5)
        warm = f["issued_mean"] - f["pre7_mean"] >= 3
        assert int(warm.sum()) == 2831
    sample = cases.loc[allowed]
    hours = pd.DatetimeIndex(sample.issue).tz_localize("Europe/London").tz_convert("UTC")
    run = pd.DatetimeIndex(sample.issue).normalize().tz_localize("UTC")
    lead = (hours - run).total_seconds().to_numpy() / 3600
    assert set(lead) == {15.5, 16.5}
    raw = ds.dataset(HERE.parents[2] / "code/data/interim/forecast_tigge_ens.parquet")
    f = raw.to_table(
        columns=["site_code", "run_time", "valid_time", "t2m"],
        filter=(ds.field("member") == 0) & (ds.field("run_time").isin(run.unique())),
    ).to_pandas()
    f["h"] = (f.valid_time - f.run_time).dt.total_seconds() / 3600
    series = f.pivot(index=["site_code", "run_time"], columns="h", values="t2m")
    series = series.reindex(pd.MultiIndex.from_arrays([sample.site, run]))
    forecast = (
        np.vstack(
            [
                np.interp(h + np.arange(63) / 2, series.columns.to_numpy(), path)
                for h, path in zip(lead, series.to_numpy(dtype=float), strict=True)
            ]
        )
        - 273.15
    )
    gap = abs(forecast - future[allowed]).max()
    assert gap < 2e-5
    print("Maximum target and lead-in temperature gap in degrees C", gap)
    return warm


def check_weather(cases, wis, j, allowed, roster):
    warm = check_inputs(cases, allowed)
    blocks = ((cases.day - cases.day.min()).dt.days // 14).to_numpy()
    dates = cases.day.to_numpy()
    draws = bootstrap(blocks)
    n = len(roster)
    cell = blocks * n + j

    def add(x):
        return np.bincount(cell, weights=x, minlength=draws.shape[1] * n).reshape(-1, n)

    rows = []
    archive = pd.read_csv(EXP / "weather/paired_tempclim.csv")
    for model, ref in [(W, C), (W, B), (C, B)]:
        results = {}
        delta = wis[model] - wis[ref]
        for group, select in [("all", np.ones(len(j), bool)), ("warm", warm), ("other", ~warm)]:
            use = np.isfinite(delta) & (allowed & select)[:, None]
            scored = use.any(1)
            den = add(use.sum(1))
            num = add(np.where(use, delta, 0).sum(1))
            sites = num.sum(0) / den.sum(0)
            assert np.isfinite(sites).all()
            norm = draws @ den
            valid = (norm > 0).all(1)
            boot = np.full(len(draws), np.nan)
            boot[valid] = ((draws[valid] @ num) / norm[valid]).mean(1)
            results[group] = (
                sites,
                boot,
                dict(
                    eligible=int(select.sum()),
                    scored=int(scored.sum()),
                    slots=int(use.sum()),
                    dates=len(np.unique(dates[scored])),
                ),
            )
            if group in ("all", "warm") and ref == C:
                old = archive[
                    (archive.block_days == 14)
                    & (archive.a == W)
                    & (archive.b == C)
                    & archive.group.str.startswith(group)
                ]
                np.testing.assert_allclose(sites.mean(), old.change.item(), atol=1e-6)
        results["warm_minus_other"] = (
            results["warm"][0] - results["other"][0],
            results["warm"][1] - results["other"][1],
            {},
        )
        for group, (site, boot, counts) in results.items():
            trust = pd.Series(site).groupby(roster.trust.to_numpy()).mean()
            low, high = np.nanquantile(boot, [0.025, 0.975])
            rows.append(
                dict(
                    model=model,
                    reference=ref,
                    group=group,
                    **counts,
                    delta_site=site.mean(),
                    lo=low,
                    hi=high,
                    kept=int(np.isfinite(boot).sum()),
                    improved_sites=int((site < 0).sum()),
                    delta_trust=trust.mean(),
                    improved_trusts=int((trust < 0).sum()),
                )
            )
    table = pd.DataFrame(rows)
    save("weather", table)
    print(table.round(5).to_string(index=False))


def check_visits():
    f = pd.read_csv(EXP / "visits/by_trust.csv")
    old = pd.read_csv(OLD / "visit_transfer.csv").query('period=="both"')
    rows = []
    for metric, group in f.groupby("metric"):
        score = group.pivot(index="trust", columns="arm", values="loss")
        sizes = group[group.arm == "base"].set_index("trust").sites.reindex(score.index)
        assert not score.isna().any().any() and len(score) == 15 and sizes.sum() == 31
        draws = bootstrap(np.arange(len(score)))
        for arm in ("visits", "week_older", "relative"):
            change = score[arm] - score["base"]
            ref = old[(old.arm == arm) & (old.metric == metric)].iloc[0]
            np.testing.assert_allclose(change.mean(), ref.delta_trust, atol=1e-7)
            np.testing.assert_allclose(np.average(change, weights=sizes), ref.delta_site, atol=1e-7)
            lo, hi = np.quantile(draws @ change.to_numpy() / len(score), [0.025, 0.975])
            rows.append(
                dict(
                    metric=metric,
                    arm=arm,
                    base=score["base"].mean(),
                    loss=score[arm].mean(),
                    delta=change.mean(),
                    lo=lo,
                    hi=hi,
                    trusts_worse=int((change > 0).sum()),
                    delta_site=np.average(change, weights=sizes),
                )
            )
    table = pd.DataFrame(rows)
    save("visits", table)
    print(table.round(5).to_string(index=False))


def check_climatology():
    """Reconstruct calendar windows independently for the earlier-year placebo."""
    with (
        np.load(EXP / "inputs/temperature_confirm_d01.npz") as f,
        np.load(EXP / "inputs/temperature_clim_confirm_d01.npz") as g,
    ):
        past = f["past"].reshape(-1, 48, 77)
        target = g["future"][:, -48:]
        dates = pd.DatetimeIndex(g["day"])
        j = g["j"]
    with np.load(EXP / "panel.npz") as f:
        day = pd.DatetimeIndex(f["day"][::48])
    prior = day < "2024-06-01"
    later = day >= "2025-06-01"

    # All days of a leap year represented on the same circular calendar.
    def code(ix):
        return pd.to_datetime("2000-" + ix.strftime("%m-%d")).dayofyear.to_numpy()

    src = code(day)
    dest = code(dates)
    delta = np.zeros_like(target, dtype=float)
    frac = np.zeros(len(target))
    for k in np.unique(dest):
        mask = dest == k
        window = np.abs((src - k + 183) % 366 - 183) <= 15
        both = window & (prior | later)
        avg = past[both].mean(0, dtype=float)
        before = past[window & prior].mean(0, dtype=float)
        np.testing.assert_allclose(avg.T[j[mask]], target[mask], atol=2e-6)
        delta[mask] = (avg - before).T[j[mask]]
        frac[mask] = (later & window).sum() / both.sum()
    print(
        "Y2 climatology",
        len(target),
        "min/mean/max Y3 mass",
        frac.min(),
        frac.mean(),
        frac.max(),
        "mean absolute difference (C) vs past-only",
        abs(delta).mean(),
    )
    save(
        "climatology",
        pd.DataFrame(
            [
                dict(
                    cases=len(target),
                    affected=int((frac > 0).sum()),
                    min_y3=frac.min(),
                    avg_y3=frac.mean(),
                    max_y3=frac.max(),
                    mae_c=abs(delta).mean(),
                )
            ]
        ),
    )


if __name__ == "__main__":
    check_climatology()
    check_visits()
    check_weather(*checks())
