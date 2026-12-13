"""Post-hoc recalibration of the Chronos-3 Large quantile forecasts with rolling origins.

The archive holds Chronos-3 Large forecasts only for the 69 scheduled test dates, so each
recalibration is fitted on earlier scheduled test dates whose readings had ended before the
forecast issue (target date at most issue date minus one day). A date with fewer than
MIN_DATES such calibration dates keeps the raw forecast.

Methods (each lead separately):
  spread      q'(p) = m + s (q(p) - m), one s fitted by minimum site-scaled CRPS
  spread_site one s for each site (its own calibration dates; the global s below MIN_SITE dates)
  spread_hour one s for each 3-hour band of the day
  levels      quantile-level (PIT) recalibration: the observed share below each of the 103
              levels on the calibration dates, inverted, relabels the levels (Kuleshov et al. 2018)
  cqr80       conformalised 80% interval only (Romano et al. 2019), scores in raw interval widths
  blend13     quantile average with the calendar tree-based model on the 13 benchmark levels,
              weight fitted by minimum site-scaled CRPS

Writes results/experiments/hospital_forecast/main/calibration/: scores.csv, paired.csv,
parameters.csv, reliability.csv, coverage_curve.csv, site_coverage.csv, example.npz.

    nice -n 19 .venv/bin/python code/scripts/hospital_forecast/calibration_recal.py
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from classic_benchmark import benchmark_grids  # noqa: E402
from design import load, positions  # noqa: E402
from engineered_scores import SitePanel  # noqa: E402
from horizon_design import LEADS  # noqa: E402
from spatial import LEVELS  # noqa: E402
from uncertainty import crps  # noqa: E402

MIN_DATES = 4
MIN_SITE = 8
SCALES = np.round(np.arange(0.60, 1.2001, 0.02), 2)
WEIGHTS = np.round(np.arange(0.0, 0.51, 0.05), 2)
ALPHA = 0.2


def central(levels, width):
    """Column indices of the central interval of the given nominal width (e.g. 0.8)."""
    li = {round(v, 4): i for i, v in enumerate(levels)}
    lo, hi = round((1 - width) / 2, 4), round(1 - (1 - width) / 2, 4)
    return li[lo], li[hi]


def interval_stats(y, lo, hi):
    inside = (y >= lo) & (y <= hi)
    score = (hi - lo) + (2 / ALPHA) * np.maximum(lo - y, 0) + (2 / ALPHA) * np.maximum(y - hi, 0)
    return inside.astype(float), score


def site_scaled(c, ytot, active=None):
    """Mean over sites of summed loss over summed import; c and ytot summed over the same rows."""
    ok = ytot > 0 if active is None else active & (ytot > 0)
    return np.mean(c[ok] / ytot[ok])


class Lead:
    """Readings, raw quantiles and the rolling calibration sets of one lead."""

    def __init__(self, ctx, lead):
        self.lead = lead
        out, panel = ctx["out"], ctx["panel"]
        with np.load(out / f"chronos3/native/d{lead:02d}/large_c32768.npz") as f:
            row, self.levels = f["row"], np.asarray(f["levels"], dtype=float)
            pos = pd.Index(row).get_indexer(ctx["rid"])
            assert (pos >= 0).all()
            self.q = f["forecast"][pos, ctx["slots"]].astype(float)
        self.y = panel.y
        self.med = self.q[:, int(np.argmin(np.abs(self.levels - 0.5)))]
        self.date_index = ctx["date_index"]
        dates = ctx["dates"]
        # Calibration dates for each target date: readings ended before the issue.
        issue = dates - pd.Timedelta(days=int(lead))
        self.calib = [np.flatnonzero(dates <= d - pd.Timedelta(days=1)) for d in issue]
        self.ready = np.array([len(c) >= MIN_DATES for c in self.calib])


def precompute_spread(L, ctx):
    """Summed CRPS for each date, site, 3-hour band and scale, and per-reading CRPS."""
    nd, ns = len(ctx["dates"]), ctx["panel"].ns
    band = ctx["band"]
    per = np.empty((len(L.y), len(SCALES)), dtype=np.float32)
    dev = L.q - L.med[:, None]
    for k, s in enumerate(SCALES):
        per[:, k] = crps(L.y, L.med[:, None] + s * dev, L.levels)
    key = (L.date_index * ns + ctx["site"]) * 8 + band
    sums = np.zeros((nd * ns * 8, len(SCALES)))
    np.add.at(sums, key, per)
    return per, sums.reshape(nd, ns, 8, len(SCALES))


def fit_rolling(L, ctx, sums):
    """Chosen scale for each reading under the three spread variants (1.0 before MIN_DATES)."""
    nd = len(ctx["dates"])
    ysum = ctx["ysum"]  # dates x sites x bands
    k1 = int(np.flatnonzero(SCALES == 1.0)[0])
    choice = {name: np.full(len(L.y), k1) for name in ("spread", "spread_site", "spread_hour")}
    params = []
    for d in range(nd):
        rows = ctx["rows_of_date"][d]
        if not L.ready[d]:
            continue
        cal = L.calib[d]
        c_site = sums[cal].sum(axis=(0, 2))  # sites x scales
        y_site = ysum[cal].sum(axis=(0, 2))
        ok = y_site > 0
        crit = (c_site[ok] / y_site[ok, None]).mean(axis=0)
        g = int(np.argmin(crit))
        choice["spread"][rows] = g
        # One scale for each site, the global one with fewer than MIN_SITE calibration dates.
        n_dates = (ysum[cal].sum(axis=2) > 0).sum(axis=0)
        per_site = np.where(n_dates >= MIN_SITE, np.argmin(c_site, axis=1), g)
        choice["spread_site"][rows] = per_site[ctx["site"][rows]]
        # One scale for each 3-hour band: summed loss over summed import within the band.
        c_band = sums[cal].sum(axis=(0, 1))  # bands x scales
        y_band = ysum[cal].sum(axis=(0, 1))
        per_band = np.argmin(c_band / np.maximum(y_band[:, None], 1e-9), axis=1)
        choice["spread_hour"][rows] = per_band[ctx["band"][rows]]
        params.append(
            dict(
                lead=L.lead,
                date=str(ctx["dates"][d].date()),
                calibration_dates=len(cal),
                scale=SCALES[g],
                site_scale_median=float(np.median(SCALES[per_site])),
                band_scales=";".join(f"{v:.2f}" for v in SCALES[per_band]),
            )
        )
    return choice, params


def apply_levels(L, ctx):
    """Quantile-level (PIT) recalibration: new quantiles and the fitted maps."""
    nd = len(ctx["dates"])
    below = np.zeros((nd, len(L.levels)))
    counts = np.zeros(nd)
    for d in range(nd):
        rows = ctx["rows_of_date"][d]
        below[d] = (L.y[rows, None] <= L.q[rows]).sum(axis=0)
        counts[d] = len(rows)
    q_new = L.q.copy()
    maps = {}
    tau = np.r_[0.0, L.levels, 1.0]
    for d in range(nd):
        if not L.ready[d]:
            continue
        cal = L.calib[d]
        share = below[cal].sum(axis=0) / counts[cal].sum()
        share = np.maximum.accumulate(share)
        observed = np.r_[0.0, share, 1.0] + np.arange(len(tau)) * 1e-9  # strictly increasing
        observed[-1] = max(observed[-1], 1.0)
        # Nominal level tau of the new forecast = original level p with observed share tau.
        p = np.interp(L.levels, observed, tau)
        rows = ctx["rows_of_date"][d]
        q = L.q[rows]
        # Linear quantile function between knots, constant beyond the outer levels.
        pc = np.clip(p, L.levels[0], L.levels[-1])
        j = np.clip(np.searchsorted(L.levels, pc, side="right") - 1, 0, len(L.levels) - 2)
        w = (pc - L.levels[j]) / (L.levels[j + 1] - L.levels[j])
        q_new[rows] = q[:, j] + w * (q[:, j + 1] - q[:, j])
        maps[d] = p
    return q_new, maps


def apply_cqr(L, ctx):
    lo_i, hi_i = central(L.levels, 0.8)
    # Width-normalised conformity score: the sites differ in size by three orders of magnitude,
    # so one additive correction in kWh would be set by the smallest sites.
    width = np.maximum(L.q[:, hi_i] - L.q[:, lo_i], 1e-6)
    score = np.maximum(L.q[:, lo_i] - L.y, L.y - L.q[:, hi_i]) / width
    lo, hi = L.q[:, lo_i].copy(), L.q[:, hi_i].copy()
    corr = []
    for d in range(len(ctx["dates"])):
        if not L.ready[d]:
            continue
        cal_rows = np.concatenate([ctx["rows_of_date"][c] for c in L.calib[d]])
        e = np.sort(score[cal_rows])
        n = len(e)
        c = e[min(n - 1, int(np.ceil((n + 1) * 0.8)) - 1)]
        rows = ctx["rows_of_date"][d]
        lo[rows] -= c * width[rows]
        hi[rows] += c * width[rows]
        corr.append(c)
    return lo, hi, corr


def main():
    out, keys, arrays = load("main")
    test = keys.query("split == 'test'").reset_index(drop=True)
    panel = SitePanel(test, arrays)
    rid, slots = np.where(panel.mask)
    assert (len(rid), panel.ns, panel.dates) == (239703, 77, 69)
    t, _ = positions(test)
    clock = arrays["slot"][t[rid, slots]].astype(int)
    day = pd.DatetimeIndex(test.day.to_numpy()[rid])
    dates = pd.DatetimeIndex(sorted(day.unique()))
    date_index = dates.get_indexer(day)
    site = panel.site
    band = clock // 6
    ysum = np.zeros((len(dates), panel.ns, 8))
    np.add.at(ysum, (date_index, site, band), panel.y)
    ctx = dict(
        out=out,
        panel=panel,
        rid=rid,
        slots=slots,
        dates=dates,
        date_index=date_index,
        site=site,
        band=band,
        ysum=ysum,
        rows_of_date=[np.flatnonzero(date_index == d) for d in range(len(dates))],
    )
    dest = out / "calibration"
    dest.mkdir(exist_ok=True)
    scores, pairs, params, reliability, curves, site_rows = [], [], [], [], [], []
    example = {}
    for lead in LEADS:
        L = Lead(ctx, lead)
        per, sums = precompute_spread(L, ctx)
        choice, p = fit_rolling(L, ctx, sums)
        params += p
        k1 = int(np.flatnonzero(SCALES == 1.0)[0])
        raw_loss = per[:, k1].astype(float)
        np.testing.assert_allclose(raw_loss, crps(L.y, L.q, L.levels), rtol=1e-5, atol=1e-6)
        forecasts = {"raw": (L.q, raw_loss)}
        dev = L.q - L.med[:, None]
        for name in ("spread", "spread_site", "spread_hour"):
            s = SCALES[choice[name]]
            qn = L.med[:, None] + s[:, None] * dev
            forecasts[name] = (qn, per[np.arange(len(L.y)), choice[name]].astype(float))
        q_lv, maps = apply_levels(L, ctx)
        forecasts["levels"] = (q_lv, crps(L.y, q_lv, L.levels))
        cq_lo, cq_hi, corr = apply_cqr(L, ctx)
        # Quantile average with the calendar tree-based model on the 13 benchmark levels.
        _, grids = next(benchmark_grids(out, keys, test=test, arrays=arrays, leads=[lead]))
        tree = np.asarray(grids["lgb_q_calendar"])[panel.mask].astype(float)
        ids = [int(np.argmin(np.abs(L.levels - v))) for v in LEVELS]
        large13 = L.q[:, ids]
        blend_loss = np.stack(
            [crps(L.y, (1 - w) * large13 + w * tree, LEVELS) for w in WEIGHTS], axis=1
        )
        bsum = np.zeros((len(dates), panel.ns, len(WEIGHTS)))
        np.add.at(bsum, (date_index, site), blend_loss)
        wchoice = np.zeros(len(L.y), dtype=int)
        for d in range(len(dates)):
            if L.ready[d]:
                c = bsum[L.calib[d]].sum(axis=0)
                yy = ysum[L.calib[d]].sum(axis=(0, 2))
                ok = yy > 0
                wchoice[ctx["rows_of_date"][d]] = int(
                    np.argmin((c[ok] / yy[ok, None]).mean(axis=0))
                )
        raw13 = blend_loss[:, 0]
        blend = blend_loss[np.arange(len(L.y)), wchoice]
        # Scores and paired differences against the raw forecast, all dates and calibrated ones.
        ready_rows = L.ready[date_index]
        subsets = {"all": np.ones(len(L.y), bool), "calibrated": ready_rows}
        for subset, keep in subsets.items():
            sub_panel = (
                panel
                if subset == "all"
                else SitePanel(test, arrays, selection=test.day.isin(dates[L.ready]).to_numpy())
            )
            assert len(sub_panel.y) == keep.sum()
            ys = L.y[keep]

            def blocks(q_or_lohi, loss, sub_panel=sub_panel, keep=keep, ys=ys, levels=L.levels):
                b = {"site_ncrps": sub_panel.collect(loss[keep])}
                for width in (0.5, 0.8, 0.9):
                    if isinstance(q_or_lohi, tuple):
                        if width != 0.8:
                            continue
                        lo, hi = q_or_lohi
                    else:
                        i, j = central(levels, width)
                        lo, hi = q_or_lohi[:, i], q_or_lohi[:, j]
                    inside, score = interval_stats(ys, lo[keep], hi[keep])
                    tag = int(width * 100)
                    b[f"coverage{tag}"] = sub_panel.collect(inside)
                    if width == 0.8:
                        b["interval_score80_kwh"] = sub_panel.collect(score)
                        b["width80_kwh"] = sub_panel.collect(hi[keep] - lo[keep])
                return b

            ref = blocks(L.q, raw_loss)
            arms = {name: blocks(qn, loss) for name, (qn, loss) in forecasts.items()}
            arms["cqr80"] = blocks((cq_lo, cq_hi), raw_loss)
            arms["raw13"] = {"site_ncrps": sub_panel.collect(raw13[keep])}
            arms["blend13"] = {"site_ncrps": sub_panel.collect(blend[keep])}
            for name, b in arms.items():
                row = dict(
                    lead=lead,
                    subset=subset,
                    model=name,
                    dates=sub_panel.dates,
                    rows=len(sub_panel.y),
                )
                row.update({m: sub_panel.estimate(m, v) for m, v in b.items()})
                scores.append(row)
                reference = arms["raw13"] if name == "blend13" else ref
                if name in ("raw", "raw13"):
                    continue
                common = {m: v for m, v in b.items() if m in reference}
                for r in sub_panel.compare(common, {m: reference[m] for m in common}):
                    pairs.append(
                        dict(
                            lead=lead,
                            subset=subset,
                            model=name,
                            reference="raw13" if name == "blend13" else "raw",
                            **r,
                        )
                    )
        # Reliability: observed share below each nominal level, raw and recalibrated.
        for name in ("raw", "spread", "levels"):
            qn = forecasts[name][0]
            share = (L.y[:, None] <= qn).mean(axis=0)
            share_ready = (L.y[ready_rows, None] <= qn[ready_rows]).mean(axis=0)
            for tau, a_all, a_ready in zip(L.levels, share, share_ready, strict=True):
                reliability.append(
                    dict(
                        lead=lead,
                        model=name,
                        level=tau,
                        observed=a_all,
                        observed_calibrated=a_ready,
                    )
                )
        # Central interval coverage for nominal widths, raw.
        for width in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.98, 0.99, 0.998):
            i, j = central(L.levels, width)
            for name in ("raw", "spread", "levels"):
                qn = forecasts[name][0]
                inside = (L.y >= qn[:, i]) & (L.y <= qn[:, j])
                curves.append(
                    dict(
                        lead=lead,
                        model=name,
                        nominal=width,
                        observed=inside.mean(),
                        observed_calibrated=inside[ready_rows].mean(),
                    )
                )
        # Site coverage of the 80% interval, raw and spread.
        i, j = central(L.levels, 0.8)
        for name in ("raw", "spread", "levels"):
            qn = forecasts[name][0]
            inside = (L.y >= qn[:, i]) & (L.y <= qn[:, j])
            cov = np.bincount(site, weights=inside, minlength=panel.ns) / np.bincount(
                site, minlength=panel.ns
            )
            cov_ready = np.bincount(
                site[ready_rows], weights=inside[ready_rows], minlength=panel.ns
            ) / np.maximum(np.bincount(site[ready_rows], minlength=panel.ns), 1)
            for s_, c_, cr_ in zip(range(panel.ns), cov, cov_ready, strict=True):
                site_rows.append(
                    dict(
                        lead=lead,
                        model=name,
                        site=s_,
                        coverage80=100 * c_,
                        coverage80_calibrated=100 * cr_,
                    )
                )
        params_lead = [x for x in params if x["lead"] == lead]
        print(
            lead,
            "ready dates",
            int(L.ready.sum()),
            "scale last",
            params_lead[-1]["scale"] if params_lead else None,
            "cqr last",
            round(corr[-1], 2) if corr else None,
            "blend w last",
            WEIGHTS[wchoice[ctx["rows_of_date"][-1]]],
            flush=True,
        )
        if lead == 1:
            example = dict(
                levels=L.levels,
                last_map=maps[max(maps)],
                scale_path=np.array([x["scale"] for x in params_lead]),
                scale_dates=np.array([x["date"] for x in params_lead]),
            )
        del per, sums
    pd.DataFrame(scores).to_csv(dest / "scores.csv", index=False)
    pd.DataFrame(pairs).to_csv(dest / "paired.csv", index=False)
    pd.DataFrame(params).to_csv(dest / "parameters.csv", index=False)
    pd.DataFrame(reliability).to_csv(dest / "reliability.csv", index=False)
    pd.DataFrame(curves).to_csv(dest / "coverage_curve.csv", index=False)
    pd.DataFrame(site_rows).to_csv(dest / "site_coverage.csv", index=False)
    np.savez(dest / "example.npz", **example)
    (dest / "protocol.json").write_text(
        json.dumps(
            dict(
                min_calibration_dates=MIN_DATES,
                min_site_dates=MIN_SITE,
                scales=SCALES.tolist(),
                blend_weights=WEIGHTS.tolist(),
                calibration_rule="scheduled test dates whose target day "
                "ended before the issue day (target date <= issue date - 1 day); expanding window",
                before_minimum="raw forecast",
                scoring="site-scaled CRPS, pooled coverage, paired 95% "
                "intervals from 999 draws of 14-day date blocks",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
