"""Does the error of Chronos-3 Large depend on the temperature or the day type? A pooled
correction after the forecast, fitted with rolling origins and shrunk site effects.

Question: before we spend about 150 CPU hours on Chronos-3 Large with a temperature input, do
its archived forecasts leave a daily error that the temperature (or the weekend) predicts? If a
correction with the observed temperature of the target day (an oracle, better than any weather
forecast) does not improve the forecast out of sample, a forecast temperature will not either.

Protocol
- Forecasts: the archived Chronos-3 Large forecasts (32,768 half-hours of history, 103 levels) on
  the 69 scheduled test dates, leads 1, 2, 3, 7 and 14 days, the panel of the recalibration study.
- Daily error of a site-day: r = log(import of the day / sum of the forecast medians of the day).
- Temperature anomaly: the ERA5 daily mean temperature of the target day minus the mean of the
  seven days before the issue day (the forecast saw the load of those days).
- Correction: every quantile of the site-day multiplied by exp(r_hat). r_hat is fitted on the
  earlier scheduled dates whose readings had ended before the issue (as calibration_recal.py,
  at least 4 such dates; before that the raw forecast stays). Variants:
    level  one pooled shift
    slope  a slope on the temperature anomaly (oracle) and no pooled shift
    site   pooled shift plus a site shift shrunk towards zero (empirical Bayes)
    temp   pooled shift plus a slope on the temperature anomaly (oracle)
    full   site shift, temperature slope, weekend shift
  r is clipped to +-0.5 before fitting.
- Scores: site-scaled CRPS change against the raw forecast with 95% intervals from 999 draws of
  14-day date blocks (SitePanel.compare); the in-sample slope of r on the anomaly for each lead,
  hot and cold anomalies separately, with the same date-block bootstrap.

Writes results/experiments/hospital_forecast/main/chronos3_pooled/: scores.csv, paired.csv,
slopes.csv, parameters.csv, cells.parquet (daily errors), summary.json.

    nice -n 19 .venv/bin/python code/scripts/hospital_forecast/chronos3_pooled_correction.py
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from calibration_recal import MIN_DATES, Lead  # noqa: E402
from design import load, positions  # noqa: E402
from engineered_scores import SitePanel  # noqa: E402
from horizon_design import LEADS  # noqa: E402
from uncertainty import crps  # noqa: E402

WEATHER = Path(__file__).resolve().parents[2] / "data/interim/weather_reanalysis.parquet"
CLIP = 0.5
DAYS_BEFORE = 7
SEED = 413
VARIANTS = ("level", "site", "slope", "temp", "full")


def daily_temperature(sites):
    """ERA5 daily mean 2-m temperature (deg C) for each site and local calendar day."""
    w = pd.read_parquet(WEATHER, columns=["site_code", "datetime", "member", "t2m"])
    w = w[(w.member == 0) & w.site_code.isin(sites)]
    when = pd.to_datetime(w.datetime)
    when = when.dt.tz_localize("UTC") if when.dt.tz is None else when
    w = w.assign(day=when.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize())
    t = w.groupby(["site_code", "day"]).t2m.mean().unstack("site_code")
    return t - 273.15 if t.stack().median() > 200 else t


def covariates(test, rid, lead, temps):
    """Anomaly and weekend flag for each forecast row."""
    rows = test.iloc[rid]
    day = pd.DatetimeIndex(rows.day.to_numpy())
    issue_day = day - pd.Timedelta(days=int(lead))
    target = temps.stack().rename("t").reset_index().set_index(["day", "site_code"]).t
    roll = temps.rolling(DAYS_BEFORE, min_periods=DAYS_BEFORE - 1).mean()
    before = roll.shift(1).stack().rename("t").reset_index().set_index(["day", "site_code"]).t
    site = rows.site.to_numpy()
    t_day = target.reindex(pd.MultiIndex.from_arrays([day, site])).to_numpy()
    t_before = before.reindex(pd.MultiIndex.from_arrays([issue_day, site])).to_numpy()
    return t_day - t_before, (day.dayofweek >= 5).astype(float)


def shrunk_site(res, site, ns):
    """Empirical-Bayes site shifts: site mean residual times tau2 / (tau2 + sigma2 / n)."""
    n = np.bincount(site, minlength=ns).astype(float)
    total = np.bincount(site, weights=res, minlength=ns)
    mean = np.divide(total, n, out=np.zeros(ns), where=n > 0)
    within = np.bincount(site, weights=(res - mean[site]) ** 2, minlength=ns)
    sigma2 = within.sum() / max(n.sum() - (n > 0).sum(), 1)
    seen = n > 1
    tau2 = max(np.var(mean[seen]) - np.mean(sigma2 / n[seen]), 0.0) if seen.sum() > 2 else 0.0
    weight = np.where(n > 0, tau2 / (tau2 + sigma2 / np.maximum(n, 1)), 0.0)
    return weight * mean, tau2, sigma2


def fit_predict(variant, train, target, cells):
    """Fitted log shift for the target cells from the training cells."""
    r, anom, weekend, site, ns = (cells[k] for k in ("r", "anom", "weekend", "site", "ns"))
    columns = {"level": [], "site": [], "slope": [anom], "temp": [anom], "full": [anom, weekend]}[
        variant
    ]
    # "slope" has no pooled shift: zero correction at zero anomaly.
    lead_in = 0.0 if variant == "slope" else 1.0
    x_train = np.column_stack([np.full(train.sum(), lead_in)] + [c[train] for c in columns])
    x_target = np.column_stack([np.full(target.sum(), lead_in)] + [c[target] for c in columns])
    keep = np.isfinite(x_train).all(1)
    # A column without variation in the training cells (e.g. no weekend yet) gets no weight.
    varies = np.ptp(x_train[keep], axis=0) > 0
    varies[0] = lead_in > 0
    beta = np.zeros(x_train.shape[1])
    beta[varies] = np.linalg.lstsq(x_train[keep][:, varies], r[train][keep], rcond=None)[0]
    fitted = np.where(np.isfinite(x_target).all(1), np.nan_to_num(x_target) @ beta, beta[0])
    out = dict(
        intercept=beta[0],
        slope=beta[1] if len(beta) > 1 else np.nan,
        weekend=beta[2] if len(beta) > 2 else np.nan,
    )
    if variant in ("site", "full"):
        res = r[train][keep] - x_train[keep] @ beta
        shift, tau2, sigma2 = shrunk_site(res, site[train][keep], ns)
        fitted = fitted + shift[site[target]]
        out.update(tau=np.sqrt(tau2), sigma=np.sqrt(sigma2))
    return fitted, out


def slope_ci(r, anom, date_block, rng, draws=999):
    """Slope of r on the anomaly (percent for each deg C), bootstrap over date blocks."""
    ok = np.isfinite(r) & np.isfinite(anom)
    r, anom, date_block = r[ok], anom[ok], date_block[ok]
    blocks = np.unique(date_block)

    def slope(idx):
        x, y = anom[idx], r[idx]
        return 100 * np.polyfit(x, y, 1)[0] if np.ptp(x) > 0 else np.nan

    point = slope(np.arange(len(r)))
    members = {b: np.flatnonzero(date_block == b) for b in blocks}
    boots = [
        slope(np.concatenate([members[b] for b in rng.choice(blocks, len(blocks))]))
        for _ in range(draws)
    ]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return dict(
        slope=point,
        lo=lo,
        hi=hi,
        cells=int(ok.sum()),
        r2=float(np.corrcoef(anom, r)[0, 1] ** 2) if len(r) > 2 else np.nan,
    )


def main():
    out, keys, arrays = load("main")
    test = keys.query("split == 'test'").reset_index(drop=True)
    panel = SitePanel(test, arrays)
    rid, slots = np.where(panel.mask)
    t, _ = positions(test)
    day = pd.DatetimeIndex(test.day.to_numpy()[rid])
    dates = pd.DatetimeIndex(sorted(day.unique()))
    date_index = dates.get_indexer(day)
    site = panel.site
    ns, nd = panel.ns, len(dates)
    ctx = dict(out=out, panel=panel, rid=rid, slots=slots, dates=dates, date_index=date_index)
    temps = daily_temperature(test.site.unique())
    dest = out / "chronos3_pooled"
    dest.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    scores, pairs, slopes, params, saved = [], [], [], [], []
    key = date_index * ns + site
    # The covariates of a site-day are those of its first reading (one test row per site-day).
    first_row = np.full(nd * ns, -1)
    first_row[key[::-1]] = np.arange(len(key))[::-1]
    for lead in LEADS:
        L = Lead(ctx, lead)
        y_day = np.bincount(key, weights=L.y, minlength=nd * ns)
        m_day = np.bincount(key, weights=L.med, minlength=nd * ns)
        present = (y_day > 0) & (m_day > 0) & (first_row >= 0)
        anom_row, weekend_row = covariates(test, rid, lead, temps)
        cell_ids = np.flatnonzero(present)
        cells = dict(
            r=np.clip(np.log(y_day[cell_ids] / m_day[cell_ids]), -CLIP, CLIP),
            anom=anom_row[first_row[cell_ids]],
            weekend=weekend_row[first_row[cell_ids]],
            site=cell_ids % ns,
            ns=ns,
        )
        cell_date = cell_ids // ns
        saved.append(
            pd.DataFrame(
                dict(
                    lead=lead,
                    date=dates[cell_date],
                    site=cells["site"],
                    r=cells["r"],
                    anom=cells["anom"],
                    weekend=cells["weekend"],
                )
            )
        )
        block = ((dates[cell_date] - dates.min()).days // 14).to_numpy()
        # In-sample screen: slope of the daily error on the anomaly, all, warm and cold.
        for side, sel in (
            ("all", np.ones(len(cell_ids), bool)),
            ("warmer", cells["anom"] > 0),
            ("colder", cells["anom"] < 0),
        ):
            slopes.append(
                dict(
                    lead=lead,
                    side=side,
                    **slope_ci(cells["r"][sel], cells["anom"][sel], block[sel], rng),
                )
            )
        # Rolling-origin corrections.
        factor = {v: np.ones(nd * ns) for v in VARIANTS}
        for d in range(nd):
            calib = L.calib[d]
            if len(calib) < MIN_DATES:
                continue
            train = np.isin(cell_date, calib)
            target = cell_date == d
            if not target.any():
                continue
            for v in VARIANTS:
                fitted, p = fit_predict(v, train, target, cells)
                factor[v][cell_ids[target]] = np.exp(fitted)
                params.append(
                    dict(
                        lead=lead,
                        date=str(dates[d].date()),
                        variant=v,
                        calibration_dates=len(calib),
                        **p,
                    )
                )
        raw_loss = crps(L.y, L.q, L.levels)
        ref = {"site_ncrps": panel.collect(raw_loss)}
        scores.append(
            dict(lead=lead, model="raw", site_ncrps=panel.estimate("site_ncrps", ref["site_ncrps"]))
        )
        for v in VARIANTS:
            f = factor[v][key]
            loss = crps(L.y, L.q * f[:, None], L.levels)
            arm = {"site_ncrps": panel.collect(loss)}
            scores.append(
                dict(
                    lead=lead,
                    model=v,
                    site_ncrps=panel.estimate("site_ncrps", arm["site_ncrps"]),
                    mean_abs_shift=100 * float(np.mean(np.abs(np.log(f)))),
                )
            )
            for res in panel.compare(arm, ref):
                pairs.append(dict(lead=lead, model=v, reference="raw", **res))
        print(
            pd.DataFrame(pairs).query("lead == @lead").round(3).to_string(index=False), flush=True
        )
    scores, pairs = pd.DataFrame(scores), pd.DataFrame(pairs)
    slopes, params = pd.DataFrame(slopes), pd.DataFrame(params)
    scores.to_csv(dest / "scores.csv", index=False)
    pairs.to_csv(dest / "paired.csv", index=False)
    slopes.to_csv(dest / "slopes.csv", index=False)
    params.to_csv(dest / "parameters.csv", index=False)
    pd.concat(saved).to_parquet(dest / "cells.parquet", index=False)
    print(slopes.round(3).to_string(index=False))
    (dest / "summary.json").write_text(
        json.dumps(
            dict(
                protocol=dict(
                    clip=CLIP,
                    days_before=DAYS_BEFORE,
                    min_dates=MIN_DATES,
                    variants=VARIANTS,
                    dates=nd,
                    sites=ns,
                ),
                paired=pairs.to_dict("records"),
                slopes=slopes.to_dict("records"),
            ),
            indent=1,
            default=float,
        )
    )


if __name__ == "__main__":
    main()
