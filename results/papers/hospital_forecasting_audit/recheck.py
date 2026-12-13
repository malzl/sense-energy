# ruff: noqa: E402
"""Re-score the original archived forecasts. This deliberately preserves their clock.

Only aggregates are written. No inference, re-training or network is needed.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "code" / sub) for sub in ("src", "scripts/hospital_forecast")]
from chronos3_verification import probability_above
from design import load
from engineered_scores import SitePanel
from horizon_comparisons import intervals
from uncertainty import crps
from verification_examples import training_meter

HIGH = "large_c32768"
TREE = "lgb_q_calendar"


def fixed_scale(out, k, a, r):
    test = k[k.split.eq("test")].reset_index(drop=True)
    p = SitePanel(test, a)
    assert (len(p.y), p.ns, p.nb) == (239703, 77, 25)
    _, train, _ = training_meter(a)
    ix = pd.Index(r.site).get_indexer(p.names)
    assert np.min(ix) >= 0
    trusts = r.organisation_name.str.strip().to_numpy()[ix]
    scale = np.nanmean(train, axis=0)[ix]
    assert (scale > 0).all()
    scores = out / "classic_benchmark/proper_scores"
    original = pd.read_csv(scores / "scores.csv").set_index(["lead", "model"])
    records = []
    for h in (1, 2, 3, 7, 14):
        cells = {}
        for m in (
            HIGH,
            "large_c672",
            "chronos3_c32768",
            TREE,
            "weekly_persistence",
            "lear",
            "chronos2_c8192",
            "timestral_c32768",
            "t0gamma_all_history",
        ):
            with np.load(scores / f"d{h:02d}/{m}_blocks.npz") as grid:
                loss = grid["site_ncrps"]
            old = p.estimate("site_ncrps", loss)
            np.testing.assert_allclose(old, original.loc[(h, m), "site_ncrps"], atol=1e-8)
            cells[m] = loss * 100 / scale
        for m, z in cells.items():
            site = z.sum(0) / p.n.sum(0)
            delta = z - cells[HIGH]
            draws = p.draws @ p.n
            keep = (draws > 0).all(1)
            lo, hi = np.quantile(((p.draws[keep] @ delta) / draws[keep]).mean(1), [0.025, 0.975])
            records.append(
                dict(
                    lead=h,
                    model=m,
                    scheduled_dates=p.dates,
                    scored=len(p.y),
                    old_pct=original.loc[(h, m), "site_ncrps"],
                    fixed_pct=site.mean(),
                    fixed_trust_pct=pd.Series(site).groupby(trusts).mean().mean(),
                    delta_vs_large=(delta.sum(0) / p.n.sum(0)).mean(),
                    low=lo,
                    high=hi,
                    sites_better_than_large=(delta.sum(0) < 0).sum(),
                )
            )
    result = pd.DataFrame(records)
    result.to_csv(HERE / "fixed_scale.csv", index=False)
    print(result.loc[result.model.isin([TREE, HIGH, "large_c672"])].round(4).to_string(index=False))


def peak(out, a, r):
    path = out / "chronos3/large_max_context/trust/native"
    source = out / "chronos3/large/hierarchy/probabilistic"
    k = pd.read_parquet(path / "cases.parquet")
    assert len(k) == 433 and k.group.nunique() == 12
    y = k.peak_actual_kwh.to_numpy()
    levels = np.array(json.loads((path / "fit.json").read_text())["quantiles"])
    direct = np.load(path / "native_peak_quantiles.npy").astype(float)
    slots = np.load(path / "halfhour_quantiles.npy").astype(float)
    lower = slots.max(1)
    assert direct.shape == lower.shape == (433, 103)
    denom = np.maximum(lower, 1e-10)
    fraction = (lower - direct) / denom
    check = pd.DataFrame(
        dict(
            level=levels,
            count_lower=(direct < lower).sum(0),
            count_below_99pct=(fraction > 0.01).sum(0),
            count_below_95pct=(fraction > 0.05).sum(0),
            max_shortfall_pct=100 * np.maximum(fraction, 0).max(0),
        )
    )
    check.to_csv(HERE / "peak_consistency.csv", index=False)
    print(check[check.level.isin([0.1, 0.5, 0.9, 0.95, 0.99])].round(3))
    print("Any violation", int((direct < lower).any(1).sum()))
    groups = r.groupby("organisation_name").indices
    _, train, times = training_meter(a)
    dates = times.tz_localize(None).normalize()
    # Pre-test reference at each trust. Only complete 48-slot days on the
    # same full roster as the test. The cut is illustrative, not contractual.
    cuts, hist, rates = {}, {}, {}
    peak_bank = {}
    for g in k.group.unique():
        z = pd.Series(train[:, groups[g]].sum(1)).groupby(dates)
        days = z.max()[(z.count() == 48) & (z.size() == 48)]
        assert len(days) > 0
        cuts[g] = days.quantile(0.9)
        rates[g] = (days > cuts[g]).mean()
        hist[g] = len(days)
        # A rolling weekly analogue that has no fitted parameters. A full
        # historical day must end before the day of issue, with 48 originals.
        local = pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert("Europe/London")
        series = pd.Series(a["y"][:, groups[g]].sum(axis=1, dtype=float))
        observed = series.groupby(local.tz_localize(None).normalize())
        peak_bank[g] = observed.max()[(observed.count() == 48) & (observed.size() == 48)]
    print("Training days, min and max", min(hist.values()), max(hist.values()))
    threshold = k.group.map(cuts).to_numpy()
    event = y > threshold
    print(
        "Events",
        event.sum(),
        "in",
        k.day[event].nunique(),
        "dates and",
        k.group[event].nunique(),
        "trusts",
    )
    keys = ["group", "day"]
    index = pd.MultiIndex.from_frame(k[keys])
    archived = pd.read_parquet(source / "trust_days.parquet")

    def verify_score(method, loss):
        saved = archived[archived.method.eq(method)].set_index(keys).reindex(index)
        if method != "direct_peak":
            np.testing.assert_allclose(saved.peak_actual_kwh, y)
        np.testing.assert_allclose(saved.peak_crps_kwh, loss, atol=0.002, rtol=0.00005)

    ps = {"historical_rate": k.group.map(rates).to_numpy()}
    recent = []
    for row in k.itertuples():
        days = peak_bank[row.group]
        keep = (days.index.dayofweek == row.day.dayofweek) & (
            days.index.to_numpy(dtype="datetime64[D]")
            < np.datetime64(row.day, "D") - np.timedelta64(1, "D")
        )
        prior = days[keep].tail(12)
        assert len(prior) == 12
        recent.append((prior > cuts[row.group]).mean())
    ps["last_12_matching_days"] = np.array(recent)
    ranks = {}
    losses = {}
    for method, q in [
        ("direct_peak", direct),
        ("maximum_of_quantiles", lower),
        ("lower_bound_repair", np.maximum(lower, direct)),
    ]:
        ps[method] = probability_above(q, threshold, levels)
        ranks[method] = probability_above(q, y, levels)
        losses[method] = crps(y, q, levels)
    verify_score("direct_peak", losses["direct_peak"])
    with np.load(source / "trust_paths.npz") as archive:
        for method in ("bu_site_days", "bu_shared_day", "mint_shrink"):
            peaks = archive[method].astype(float).max(2)
            ps[method] = (peaks > threshold[:, None]).mean(1)
            ranks[method] = (peaks > y[:, None]).mean(1)
            size = peaks.shape[1]
            rankweight = (2 * np.arange(1, size + 1) - size - 1) / size
            losses[method] = (abs(peaks - y[:, None]) - np.sort(peaks, axis=1) * rankweight).mean(1)
            verify_score(method, losses[method])
    # Empirical recalibration of survival probabilities. A pooled empirical
    # CDF of earlier survival ranks, with 20 pseudo-observations of identity.
    # D1 gate excludes the entire issue day. This is a retrospective sensitivity.
    dates = k.day.to_numpy(dtype="datetime64[D]")
    prior = dates[None, :] < dates[:, None] - np.timedelta64(1, "D")

    def adjust(m, available):
        hits = ((ranks[m][None, :] < ps[m][:, None]) & available).sum(1)
        return (hits + 20 * ps[m]) / (available.sum(1) + 20)

    for m in ("direct_peak", "bu_site_days", "maximum_of_quantiles"):
        ps[m + "_recal"] = adjust(m, prior)
    # Omit each portfolio in turn, including from the rolling calibrator.
    # This leaves the other precomputed forecasts and donors unchanged.
    omit = []
    for group in k.group.unique():
        use = k.group.ne(group).to_numpy()
        for m in ("direct_peak", "bu_site_days", "bu_site_days_recal", "maximum_of_quantiles"):
            p = adjust("bu_site_days", prior & use[None, :]) if m.endswith("_recal") else ps[m]
            avg = pd.Series((p - event) ** 2, index=index)[use].groupby("group").mean().mean()
            omit.append({"method": m, "mean_brier": avg})
    pd.DataFrame(omit).groupby("method").mean_brier.agg(["min", "max"]).to_csv(
        HERE / "peak_omissions.csv"
    )
    scores = {}
    for method, p in ps.items():
        tab = dict(brier=(p - event) ** 2, mean_probability=p, frequency=event.astype(float))
        if method in losses:
            tab["peak_crps_kwh"] = losses[method]
        for c in (0.05, 0.1, 0.2, 0.4):
            call = p >= c
            tab[f"loss_{c:g}"] = call * c + (event & ~call)
            tab[f"alerts_{c:g}"] = call.astype(float)
            tab[f"misses_{c:g}"] = (event & ~call).astype(float)
        scores[method] = pd.DataFrame(tab, index=index)
    summary = []
    for m, frame in scores.items():
        avg = frame.groupby("group").mean().mean()
        summary.append(
            {
                "method": m,
                **avg.to_dict(),
                "pooled_alerts_0.2": int(frame["alerts_0.2"].sum()),
                "pooled_misses_0.2": int(frame["misses_0.2"].sum()),
            }
        )
    table = pd.DataFrame(summary)
    print(
        table[
            [
                "method",
                "peak_crps_kwh",
                "brier",
                "frequency",
                "mean_probability",
                "loss_0.2",
                "pooled_alerts_0.2",
                "pooled_misses_0.2",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    table.to_csv(HERE / "peak_alerts.csv", index=False)
    diffs = []
    for ref, frame in scores.items():
        if ref == "direct_peak":
            continue
        cols = frame.columns.intersection(scores["direct_peak"].columns)
        diff = scores["direct_peak"][cols] - frame[cols]
        for length in (14, 28):
            tab = intervals(diff, pd.Timestamp("2025-06-01"), length, True, "paired")
            diffs.append(tab.assign(model="direct_peak", reference=ref))
    pd.concat(diffs).drop(columns="unit").to_csv(HERE / "peak_paired.csv", index=False)


if __name__ == "__main__":
    out, issues, arrays = load("main")
    roster = pd.read_csv(out / "roster.csv")
    fixed_scale(out, issues, arrays, roster)
    peak(out, arrays, roster)
