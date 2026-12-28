"""Link the existing GB archive to both panels by UTC interval start, locally."""

from ensemble_source import WX, ROOT, ROLL, save
from grid import load, HALF
import numpy as np
import pandas as pd
import os

OUT = ROLL / "ensemble"


def source():
    d = ROOT / "code/data/interim"
    n = pd.read_parquet(d / "neso_covariates_halfhourly.parquet").set_index("datetime").sort_index()
    assert n.index.is_unique and (np.diff(n.index.as_unit("ns").asi8) == HALF).all()
    m = pd.read_parquet(d / "prices_elexon_mid.parquet")
    price = m.pivot(index="datetime", columns="provider", values="price_gbp_mwh").add_prefix(
        "price_"
    )
    return n.join(price)


def audit(panel, g):
    a = load(panel)
    loc = pd.to_datetime(a["wall"])
    utc = pd.to_datetime(a["utc"], utc=True)
    mask = ~a["clock_change"]
    assert np.array_equal(utc[mask].tz_convert("Europe/London").tz_localize(None), loc[mask])
    grid = g.reindex(utc)
    tr, te, va, ve, ts, stop = a["split"]
    b = a["anchors"]
    times = b[:, None] + 15 + np.arange(48)
    assert (times < stop).all() and (times >= ts).all() and mask[times].all()
    assert (a["utc"][times] == a["utc"][b, None] + (15 + np.arange(48)) * HALF).all()

    # Local-only archive. No outturn values are in the as-of forecast matrix.
    def get(k):
        v = grid[k].to_numpy(dtype="d", copy=True)
        v[~mask] = np.nan
        return v

    forecast = get("nd_forecast_da_mw")
    pub = pd.to_datetime(grid.nd_forecast_da_published_at, utc=True).array.as_unit("ns").asi8
    # Fresh origins at all cadences. Dates near the final observation are truncated.
    issues = (b[:, None] + np.array([0, 24, 12, 36])).ravel()
    target = issues[:, None] + np.arange(336)
    t = np.minimum(target, stop - 1)
    valid = (target < stop) & (target >= ts) & (a["clock"][t] == a["clock"][issues - 1, None])
    assert np.all(a["utc"][t][valid] == (a["utc"][issues, None] + np.arange(336) * HALF)[valid])
    known = valid & (pub[t] > 0) & (pub[t] <= a["utc"][issues, None])
    safe = np.where(known, forecast[t], np.nan)
    save(WX / (panel + "_gb_asof.npz"), issues=issues, nd_forecast_mw=safe, split=a["split"])
    truth = pd.DataFrame(
        {
            k: get(k)
            for k in [
                "nd_actual_mw",
                "tsd_actual_mw",
                "england_wales_demand_actual_mw",
                "embedded_wind_actual_mw",
                "embedded_solar_actual_mw",
                "price_APXMIDP",
                "price_N2EXMIDP",
            ]
        }
    )
    truth.insert(0, "start_utc", utc)
    truth.loc[mask].to_parquet(WX / (panel + "_gb_realised.parquet"), index=False)
    gridload = truth.nd_actual_mw.to_numpy()[times]
    assert np.isfinite(gridload).all()
    known_day = (pub[times] > 0) & (pub[times] <= a["utc"][b, None])
    fc = np.where(known_day, forecast[times], np.nan)
    y = a["y"][times]
    good = np.isfinite(y).all(axis=1) & a["ok"][b]
    # Only complete profiles enter, each site contributes its own scale throughout each day.
    total = np.where(good[:, None], y, 0.0).sum(axis=-1)
    assert (total.max(axis=1) > 0).all()
    p = total.argmax(axis=1)
    q = gridload.argmax(axis=1)
    at = total[np.arange(len(b)), q] / total.max(axis=1)
    hours = np.abs(p - q) / 2
    weekday = loc[b + 15].weekday < 5
    cols = [
        "panel",
        "days",
        "regular_halfhours",
        "GB_demand",
        "GB_forecast_at_issue",
        "APX_prices",
        "N2EX_prices",
        "median_complete_sites",
        "min_complete_sites",
        "median_gap_h",
        "peak_within_1h_pct",
        "median_pct_at_grid_peak",
        "GB_forecast_MAE_MW",
    ]
    summary = dict(
        zip(
            cols,
            [
                panel,
                len(b),
                times.size,
                np.isfinite(gridload).sum(),
                np.isfinite(fc).sum(),
                *(
                    np.isfinite(truth[k].to_numpy()[times]).sum()
                    for k in ["price_APXMIDP", "price_N2EXMIDP"]
                ),
                np.median(good.sum(axis=1)),
                good.sum(axis=1).min(),
                np.median(hours),
                100 * np.mean(hours <= 1),
                100 * np.median(at),
                np.nanmean(np.abs(fc - gridload)),
            ],
        )
    )
    rows = []
    for group, use in [
        ("all", np.ones(len(b), bool)),
        ("weekday", weekday & ~a["holiday"][b + 15].astype(bool)),
        ("weekend", ~weekday),
        ("weekday_holiday", weekday & a["holiday"][b + 15].astype(bool)),
    ]:
        if not use.any():
            continue
        rows.append(
            dict(
                panel=panel,
                group=group,
                days=use.sum(),
                median_GB_peak_hour=np.median(q[use] / 2),
                median_hospital_peak_hour=np.median(p[use] / 2),
                median_absolute_gap_h=np.median(hours[use]),
                within_hour_pct=100 * np.mean(hours[use] <= 1),
                at_grid_peak_pct=100 * np.median(at[use]),
            )
        )
    return summary, rows


if __name__ == "__main__":
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    g = source()
    v = [audit(k, g) for k in ["main", "visit"]]
    t = pd.DataFrame([r[0] for r in v])
    t.to_csv(OUT / "gb_coverage.csv", index=False, float_format="%.4f")
    print(t.to_string(index=False))
    pd.DataFrame([k for _, s in v for k in s]).to_csv(
        OUT / "gb_coincidence.csv", index=False, float_format="%.4f"
    )
