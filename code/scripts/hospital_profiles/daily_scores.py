"""Paired daily verification. Run via daily_c3.py score, using its scratch output."""

import hashlib
import json

import numpy as np
import pandas as pd
from daily_c3 import (
    DAYS,
    DEST,
    HORIZON,
    OUT,
    TARGETS,
    UNITS,
    aggregates,
    daily_panel,
    snapshot,
)

from common import ISSUE_SLOT, MEDIAN, load_cases  # isort: skip
from score import crps13  # isort: skip

N_DONORS = 19
PROFILE_LEADS = (1, 2, 7)
INTERVALS = (50, 80, 90)
BLOCK = 14
N_BOOT = 1999
SEED = 413
DAILY = "daily_chronos3_large"
WEEKLY = "weekly_persistence"
EMPIRICAL = "same_weekday_19"
PROFILE = "profile_medians_chronos3_large"


def masks(dates, daily, a):
    """Reproduce v2 masks at leads 1, 2 and 7 and apply the same rule to 3–6."""
    test = np.asarray((dates >= DAYS["test"][0]) & (dates <= DAYS["test"][1]))
    d = np.flatnonzero(test)
    counts = np.pad(np.cumsum(np.isfinite(a["y"]), axis=0, dtype=np.int32), [(1, 0), (0, 0)])
    complete = np.isfinite(daily[..., 0])
    out = {}
    for lead in range(1, HORIZON + 1):
        end = (d - lead) * 48 + ISSUE_SLOT + 1
        eligible = (counts[end] - counts[end - 336] >= 269) & (counts[end] > counts[end - 48])
        mask = np.zeros_like(complete)
        mask[d] = eligible & complete[d]
        if lead in PROFILE_LEADS:
            c = load_cases(lead)
            c = c[c.split.eq("test") & c.eligible & ~c.clock_change & c.observed.eq(48)]
            di, j = np.nonzero(mask)
            np.testing.assert_array_equal(di, dates.get_indexer(c.day))
            np.testing.assert_array_equal(j, c.j)
            np.testing.assert_array_equal(c["last"], (di - lead) * 48 + ISSUE_SLOT)
            assert c.usable.all()
        out[lead] = mask
    return out


def profile_points(lead, d, j):
    """Aggregate the median profile as a point rule only."""
    c = load_cases(lead)
    c = c[c.split.eq("test") & c.eligible].reset_index(drop=True)
    p = np.load(OUT / f"forecasts/d{lead:02}/large_c32768_none.npy", mmap_mode="r")
    assert p.shape == (len(c), 48, 13)
    keep = ~c.clock_change & c.observed.eq(48)
    np.testing.assert_array_equal(c.loc[keep, "first"], d * 48)
    np.testing.assert_array_equal(c.loc[keep, "j"], j)
    z = p[keep.to_numpy(), :, MEDIAN]
    assert np.isfinite(z).all()
    return aggregates(z)


def weekly(daily, d, j, lead):
    """Latest same-weekday, fully observed target from a day closed by issue."""
    # The same weekday 7 days before a lead-7 target is the open issue day itself.
    # Walk back another week at that lead, preserving gaps in the calendar.
    donors = np.zeros((len(d), N_DONORS), dtype=int)
    for site in np.unique(j):
        good = np.flatnonzero(np.isfinite(daily[:, site, 0]))
        for day in range(7):
            ii = (j == site) & (d % 7 == day)
            history = good[good % 7 == day]
            stop = np.searchsorted(history, d[ii] - lead, side="left")
            assert (stop >= N_DONORS).all()
            donors[ii] = history[stop[:, None] - np.arange(1, N_DONORS + 1)]
    assert (donors < d[:, None] - lead).all() and (np.diff(donors, axis=1) < 0).all()
    assert ((d[:, None] - donors) % 7 == 0).all()
    return daily[donors, j[:, None]], d - donors[:, 0]


def empirical_crps(y, ordered):
    """Exact score of the equally weighted empirical distribution."""
    n = ordered.shape[1]
    return np.abs(ordered - y[:, None]).mean(1) - ordered @ ((2 * np.arange(n) + 1 - n) / n**2)


def check_scores(levels):
    """Compare both analytic CRPS calculations with independent numerical definitions."""
    rng = np.random.default_rng(SEED)
    obs = rng.random(8) * 3
    ensemble = np.sort(rng.random((8, N_DONORS)) * 2, axis=1)
    brute = np.abs(obs[:, None] - ensemble).mean(1) - 0.5 * np.abs(
        ensemble[..., None] - ensemble[:, None, :]
    ).mean((1, 2))
    np.testing.assert_allclose(empirical_crps(obs, ensemble), brute)
    q = np.sort(rng.random((8, len(levels))) * 2, axis=1)
    q[1], q[2] = 0, 1
    p = np.linspace(0, 1, num=100001)
    err = obs[:, None] - np.stack([np.interp(p, levels, row) for row in q])
    numerical = 2 * np.trapezoid(np.maximum(p * err, (p - 1) * err), p, axis=1)
    np.testing.assert_allclose(crps13(obs, q, levels), numerical, atol=2e-8)


def losses(y, point, dist=None, levels=None):
    out = {"mae": np.abs(point - y), "bias": point - y}
    if dist is None:
        return out
    assert np.isfinite(dist).all() and (np.diff(dist, axis=1) >= 0).all()
    if levels is None:
        out["crps"] = empirical_crps(y, dist)
    else:
        out["crps"] = crps13(y, dist, levels)
    for coverage in INTERVALS:
        tails = np.asarray([100 - coverage, 100 + coverage]) / 200
        if levels is None:
            ids = np.ceil(tails * dist.shape[1]).astype(int) - 1
        else:
            ids = np.searchsorted(levels, tails)
            np.testing.assert_allclose(levels[ids], tails)
        lo, hi = dist[:, ids].T
        out[f"coverage{coverage}_pct"] = ((y >= lo) & (y <= hi)).astype(float) * 100
        out[f"width{coverage}"] = hi - lo
    return out


def site_weights(j):
    counts = np.bincount(j)
    assert len(counts) == 77 and counts.min() > 0
    return 1 / (counts[j] * len(counts))


def summary(weight, scale, metrics):
    result = {}
    for name, value in metrics.items():
        assert np.isfinite(value).all()
        result[name] = weight @ value
        if not name.endswith("_pct"):
            result[name + "_scaled_pct"] = 100 * (weight @ (value / scale))
    return result


def bootstrap(d, j, start, stop):
    """Resample contiguous calendar blocks jointly for every site and method."""
    block = (d - start) // BLOCK
    blocks = 1 + (stop - start) // BLOCK
    loc = block * 77 + j
    n = np.bincount(loc, minlength=blocks * 77).reshape(blocks, 77)
    rng = np.random.default_rng(SEED)
    copies = rng.multinomial(blocks, np.full(blocks, 1 / blocks), size=N_BOOT)
    totals = copies @ n
    use = (totals > 0).all(1)
    copies, totals = copies[use], totals[use]

    def paired(delta):
        by_block = np.bincount(loc, weights=delta, minlength=blocks * 77).reshape(blocks, 77)
        sites = by_block.sum(0) / n.sum(0)
        draws = ((copies @ by_block) / totals).mean(1)
        lower, upper = np.quantile(draws, [0.025, 0.975])
        return dict(
            delta_scaled_pp=sites.mean(),
            lower_95_pp=lower,
            upper_95_pp=upper,
            sites_daily_better=int((sites < 0).sum()),
            bootstrap_draws=len(draws),
        )

    return paired


def quantile_diagnostics(info, y, q, levels, weights):
    err = y[:, None] - q
    less, tied = weights @ (err < 0), weights @ (err == 0)
    pinball = weights @ np.maximum(err * levels, err * (levels - 1))
    for level, lt, eq, loss in zip(levels, less, tied, pinball, strict=True):
        yield dict(**info, level=level, observed_lt=lt, observed_le=lt + eq, pinball=loss)


def evaluate_lead(lead, panel, use, common, raw, levels, rows):
    dates, daily, origins, roster, _ = panel
    d, j = np.nonzero(use)
    origin = d - lead
    index = origin - origins[0]
    np.testing.assert_array_equal(origins[index], origin)
    predicted = np.sort(raw[index, j, :, lead - 1, :].astype(float), axis=-1)
    observed = daily[d, j]
    assert np.isfinite(observed).all()
    # On a 24h day, minimum <= total/24 <= maximum. This implies the same
    # ordering at each marginal quantile but does not identify a joint law.
    assert (observed[:, 1] <= observed[:, 2] / 24).all()
    assert (observed[:, 2] / 24 <= observed[:, 0]).all()
    mean_power = predicted[:, 2] / 24
    violations = (predicted[:, 1] > mean_power) | (mean_power > predicted[:, 0])
    central = (levels >= 0.05) & (levels <= 0.95)
    for k, level in enumerate(levels):
        rows["ordering"].append(
            dict(
                lead=lead,
                level=level,
                site_days=len(j),
                minimum_above_average=(predicted[:, 1, k] > mean_power[:, k]).sum(),
                average_above_maximum=(mean_power[:, k] > predicted[:, 0, k]).sum(),
                any_violation=violations[:, k].sum(),
            )
        )
    history = np.isfinite(daily[..., 0]).cumsum(0)[origin - 1, j]
    donors, lag = weekly(daily, d, j, lead)
    first_lag = 7 if lead < 7 else 14
    assert (lag >= first_lag).all()
    profile = profile_points(lead, d, j) if lead in PROFILE_LEADS else None
    samples = {
        "lead_specific": np.ones(len(d), bool),
        "all_leads": common[d, j],
        "strict_weekly": lag == first_lag,
    }
    weights = {name: site_weights(j[keep]) for name, keep in samples.items()}
    paired = bootstrap(d, j, origins[0] + HORIZON, origins[-1] + 1)
    for name, keep in samples.items():
        rows["support"].append(
            dict(
                lead=lead,
                sample=name,
                sites=np.unique(j[keep]).size,
                dates=np.unique(d[keep]).size,
                site_days=keep.sum(),
                first_target=dates[d[keep].min()].date(),
                last_target=dates[d[keep].max()].date(),
                first_origin=dates[origin[keep].min()].date(),
                last_origin=dates[origin[keep].max()].date(),
                min_observed_context=history[keep].min(),
                median_observed_context=np.median(history[keep]),
                max_observed_context=history[keep].max(),
                min_calendar_context=origin[keep].min(),
                max_calendar_context=origin[keep].max(),
                weekly_lag_min=lag[keep].min(),
                weekly_lag_max=lag[keep].max(),
                weekly_lag_beyond_min=(lag[keep] > first_lag).sum(),
                daily_median_order_violations=violations[keep, 51].sum(),
                daily_q05_to_q95_order_violations=violations[keep][:, central].any(1).sum(),
                daily_any_quantile_order_violations=violations[keep].any(1).sum(),
            )
        )
    for t, target in enumerate(TARGETS):
        y = observed[:, t]
        q = predicted[:, t]
        scale = roster.scale_kwh.to_numpy()[j] * (48 if target == "total" else 2)
        reference = np.sort(donors[:, :, t], axis=1)
        forecasts = {
            DAILY: losses(y, q[:, np.searchsorted(levels, 0.5)], q, levels),
            WEEKLY: losses(y, donors[:, 0, t]),
            EMPIRICAL: losses(y, reference[:, N_DONORS // 2], reference),
        }
        if profile is not None:
            forecasts[PROFILE] = losses(y, profile[:, t])
        info = dict(lead=lead, target=target, unit=UNITS[t])
        rows["quantiles"].extend(quantile_diagnostics(info, y, q, levels, weights["lead_specific"]))
        for method, metrics in forecasts.items():
            for name, keep in samples.items():
                stats = summary(
                    weights[name], scale[keep], {k: v[keep] for k, v in metrics.items()}
                )
                rows["scores"].append(
                    dict(**info, sample=name, method=method, site_days=keep.sum(), **stats)
                )
            if method == DAILY:
                continue
            for metric in ("mae", "crps"):
                if metric in metrics:
                    diff = forecasts[DAILY][metric] - metrics[metric]
                    rows["paired"].append(
                        dict(
                            **info,
                            sample="lead_specific",
                            method=DAILY,
                            reference=method,
                            metric=metric,
                            site_days=len(j),
                            delta=weights["lead_specific"] @ diff,
                            **paired(100 * diff / scale),
                        )
                    )


def score(path):
    panel = daily_panel()
    dates, daily, origins, roster, a = panel
    by_lead = masks(dates, daily, a)
    common = np.logical_and.reduce(list(by_lead.values()))
    with np.load(path) as z:
        raw, levels = z["raw"], z["levels"]
        revision = str(z["revision"])
        batch = int(z["batch"])
        assert revision == snapshot("large").name
        signature = hashlib.sha256(
            daily.astype("float32").tobytes() + origins.tobytes() + levels.tobytes()
        ).hexdigest()
        assert str(z["signature"]) == signature
        np.testing.assert_array_equal(z["origins"], dates[origins].to_numpy())
        np.testing.assert_array_equal(
            z["issues"], (dates[origins] + pd.Timedelta(hours=16, minutes=30)).to_numpy()
        )
        np.testing.assert_array_equal(
            z["targets"],
            dates[origins].to_numpy()[:, None] + np.arange(1, HORIZON + 1) * np.timedelta64(1, "D"),
        )
        np.testing.assert_array_equal(z["names"], TARGETS)
        np.testing.assert_array_equal(z["units"], UNITS)
    assert raw.shape == (len(origins), len(roster), len(TARGETS), HORIZON, 103)
    assert np.isfinite(raw).all() and (raw >= 0).all()
    assert len(levels) == 103 and (np.diff(levels) > 0).all()
    assert (levels[0], levels[51], levels[-1]) == (0.001, 0.5, 0.999)
    check_scores(levels)
    rows = {name: [] for name in ("scores", "paired", "quantiles", "support", "ordering")}
    for lead, use in by_lead.items():
        evaluate_lead(lead, panel, use, common, raw, levels, rows)
        print(f"Verified lead {lead} on {use.sum()} complete site-days", flush=True)
    checks = dict(
        model="amazon/chronos-3-large",
        revision=revision,
        batch_size=batch,
        context_limit_days=32768,
        first_meter_day=str(dates[0].date()),
        test=DAYS["test"],
        origins=len(origins),
        sites=len(roster),
        targets=TARGETS,
        univariate_series=len(origins) * len(roster) * len(TARGETS),
        saved_leads=HORIZON,
        raw_quantile_count=raw.size,
        crossed_distributions=int(np.any(np.diff(raw, axis=-1) < 0, axis=-1).sum()),
        levels=levels.tolist(),
        paired_site_days_all_leads=int(common.sum()),
        target_block_days=BLOCK,
        draws=N_BOOT,
        seed=SEED,
    )
    DEST.mkdir(parents=True, exist_ok=True)
    for name, records in rows.items():
        pd.DataFrame(records).to_csv(DEST / f"{name}.csv", index=False, float_format="%.10g")
    (DEST / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
