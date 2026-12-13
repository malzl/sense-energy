"""Forecast a hospital's own footfall before using it as an electricity-demand feature."""

import argparse
import warnings

import numpy as np
import pandas as pd
from design import load
from engineered_scores import SitePanel
from horizon_baselines import features, fit_quantiles, manifest, mobility_features
from horizon_design import path_for
from updated_mobility import source
from windows import save_predictions


def estimate(visits, frame, h, delay):
    lag = h + delay
    target = visits.index.get_indexer(frame.day)
    site = visits.columns.get_indexer(frame.site)
    if np.any(site < 0) or np.any(target < 0):
        raise ValueError("A forecast key is absent from the source footfall archive")
    log = np.log1p(visits.to_numpy(dtype=float))

    def past(steps):
        idx = target[:, None] - np.atleast_1d(steps)[None, :]
        if (steps < lag).any():
            raise ValueError("Unreleased footfall requested")
        return np.where(idx >= 0, log[np.maximum(idx, 0), site[:, None]], np.nan)

    w0 = 7 * ((lag + 6) // 7)
    week = past(w0 + 7 * np.arange(8))
    weights = 2 ** (-np.arange(8) / 3)
    finite = np.isfinite(week)
    mass = finite @ weights
    level = np.divide(
        np.nan_to_num(week) @ weights, mass, out=np.full(len(target), np.nan), where=mass > 0
    )
    recent = past(lag + np.arange(7))
    prior = np.stack([past(lag + i * 7 + np.arange(7)) for i in range(1, 5)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        surprise = np.nanmedian(recent - np.nanmedian(prior, axis=0), axis=1)
        dispersion = np.nanmedian(abs(week - level[:, None]), axis=1)
    projected = level + 0.5 * 2 ** (-lag / 7) * np.nan_to_num(surprise)
    return dict(
        last=recent[:, 0],
        weekday=week[:, 0],
        seasonal_level=level,
        recent_surprise=surprise,
        weekday_dispersion=dispersion,
        forecast_visits=projected,
    ), log[target, site]


def run(leads, threads):
    out, k, a = load("mobility")
    dest = out / "engineering"
    v, _, _, cross = source()
    visits = v[cross.to_numpy()].set_axis(cross.index, axis=1)
    test = k[k.split.eq("test")]
    panel = SitePanel(test, a)
    summaries, paired, visit_scores = [], [], []
    for h in leads:
        frame = manifest("mobility", k, a, h, out)
        x, _, scale, y, valid = features(frame, a)
        raw = mobility_features(frame, h)
        grids = {
            "calendar": np.load(path_for(out, "lgb_q_calendar", h)),
            "raw": np.load(path_for(out, "lgb_q_mobility", h)),
        }
        for delay in [1, 7]:
            ff, actual = estimate(visits, frame, h, delay)
            if delay == 1:
                np.testing.assert_allclose(
                    ff["last"], raw.visits_last_complete_day, atol=2e-6, equal_nan=True
                )
                np.testing.assert_allclose(
                    ff["weekday"], raw.visits_last_matching_weekday, atol=2e-6, equal_nan=True
                )
            data = x.copy()
            for c, vals in [
                ("visits_last_complete_day", ff["last"]),
                ("visits_last_matching_weekday", ff["weekday"]),
                ("historical_road_flow", raw.historical_road_flow),
            ]:
                data[c] = np.repeat(np.asarray(vals, dtype="float32"), 50)
            if delay == 7:
                # The raw comparator uses the identical conservative release delay.
                q, _ = fit_quantiles(data, scale, y, valid, frame, threads)
                grids["raw_7d"] = q
            for c in ["seasonal_level", "recent_surprise", "weekday_dispersion", "forecast_visits"]:
                data[c] = np.repeat(ff[c], 50)
            arm = "engineered" if delay == 1 else "engineered_7d"
            q, _ = fit_quantiles(data, scale, y, valid, frame, threads)
            grids[arm] = q
            save_predictions(dest / f"d{h:02d}", "vis_" + arm, q)
            if delay == 7:
                save_predictions(dest / f"d{h:02d}", "vis_raw_7d", grids["raw_7d"])
            active = frame.split.eq("test").to_numpy()
            active[active] = panel.mask.any(1)
            use = (
                active
                & np.isfinite(actual)
                & np.isfinite(ff["weekday"])
                & np.isfinite(ff["forecast_visits"])
            )
            for name in ["weekday", "forecast_visits"]:
                vs = pd.DataFrame(
                    dict(site=frame.site[use], y=np.expm1(actual[use]), m=np.expm1(ff[name][use]))
                )
                sums = vs.assign(err=abs(vs.m - vs.y)).groupby("site")[["err", "y"]].sum()
                visit_scores.append(
                    dict(
                        lead=h,
                        delay_days=delay,
                        method=name,
                        site_days=len(vs),
                        sites=len(sums),
                        visit_site_nmae=100 * (sums.err / sums.y).mean(),
                        mae_visits=abs(vs.m - vs.y).mean(),
                    )
                )
        totals = {}
        for arm, q in grids.items():
            summary, totals[arm] = panel.evaluate(q)
            summaries.append(dict(lead=h, model=arm, **summary))
        for arm, ref in [
            ("raw", "calendar"),
            ("engineered", "raw"),
            ("engineered", "calendar"),
            ("engineered_7d", "raw_7d"),
            ("engineered_7d", "engineered"),
            ("engineered_7d", "calendar"),
        ]:
            paired.extend(
                dict(lead=h, model=arm, reference=ref, **r)
                for r in panel.compare(totals[arm], totals[ref])
            )
        print("mobility visits", h, flush=True)
    for name, data in [("scores", summaries), ("paired", paired), ("target", visit_scores)]:
        pd.DataFrame(data).to_csv(dest / ("vis_" + name + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    run((1, 7, 14), args.threads)
