"""Test whether within-day irradiance patterns improve recovery of simulated changes.

Read SENSE meter readings, hourly ERA5 and national embedded solar generation.
Only aggregate results are written. No models see post-cutoff outcomes until the
evaluation statistic is computed. All reference cutoffs are earlier-year only.
"""

import numpy as np
import pandas as pd
import pyarrow as pa
from masked import HERE, INTERIM_DIR, PROCESSED_DIR, load, ridge_predict
from scipy.linalg import helmert

pa.set_cpu_count(2)
pa.set_io_thread_count(1)
DOSES = (0.5, 1.0, 2.0, 4.0)
SHAPES = (
    "flat",
    "local",
    "mixed",
    "national",
    "independent",
    "daily check",
    "physical",
    "neighbour",
)


def hourly():
    raw = pd.read_parquet(PROCESSED_DIR / "elec/site/wide_raw.parquet") * 2
    raw.index = pd.to_datetime(raw.index, utc=True).tz_convert("Europe/London").tz_localize(None)
    raw = raw[(raw.index.hour >= 10) & (raw.index.hour < 16)]
    blocks = raw.groupby(raw.index.floor("h"))
    values = blocks.mean().where(blocks.count() == 2)
    assert values.index.is_unique
    # Hourly ERA5 irradiance accumulations carry the time at the END of the hour.
    weather = pd.read_parquet(
        INTERIM_DIR / "weather_reanalysis.parquet",
        columns=["site_code", "datetime", "ssrd"],
        filters=[("site_code", "in", list(values.columns))],
    )
    dates = weather.datetime.dt.tz_convert("Europe/London").dt.tz_localize(None)
    start = dates.to_numpy(dtype="datetime64[ns]") - np.timedelta64(1, "h")
    ix = (dates.dt.hour >= 11) & (dates.dt.hour <= 16)
    weather = weather.loc[ix].copy()
    weather["hour"] = pd.DatetimeIndex(start[ix])
    sunshine = weather.pivot(index="hour", columns="site_code", values="ssrd").astype(float) / 3.6e6
    national = pd.read_parquet(
        INTERIM_DIR / "national_demand_halfhourly.parquet",
        columns=["datetime", "embedded_solar_generation", "embedded_solar_capacity"],
    )
    national.index = national.datetime.dt.tz_convert("Europe/London").dt.tz_localize(None)
    share = national.embedded_solar_generation / national.embedded_solar_capacity
    share = share.groupby(share.index.floor("h")).mean()
    return values, sunshine, share


def sigs(b):
    def ratio(a):
        return a / np.maximum(a.mean(axis=1, keepdims=True), 1e-8)

    local = ratio(b["rad"])
    nat = ratio(b["nat"])
    avg = b["daily"][:, None]
    # The first four cases deliberately hold the daily signal fixed before clipping.
    # The fifth uses national generation data times a fixed scale.
    # 'daily check' is solely to reproduce the previous calculation which
    # clips after taking the six-hour average and is not an hourly experiment.
    flat = np.broadcast_to(avg, local.shape)
    return np.stack(
        [
            flat,
            avg * local,
            avg * (0.5 * local + 0.5 * nat),
            avg * nat,
            10 * b["nat"],
            flat,
            10 * b["rad"],
            10 * b["neighbour"],
        ]
    )


def site_data(year_test=2026):
    assert year_test in (2025, 2026)
    out, g, features = load()
    y, sun, share = hourly()
    samples = []
    # Distinct weather cells are identified from training hours only.
    fingerprint = sun.loc["2023-04-01":"2023-04-30"]
    assert np.isfinite(fingerprint.to_numpy()).all()
    coords = g.loc[sun.columns, ["eastings", "northings"]]
    assert np.isfinite(coords.to_numpy()).all()
    for yr, cut in [(2024, 2024), (year_test, 2025)]:
        for i, d in out.groupby("site_code"):
            d = d.sort_values("date")
            tr = d[(d.date >= pd.Timestamp("2023-01-01")) & (d.date < pd.Timestamp(cut, 3, 1))]
            te = d[(d.date >= pd.Timestamp(yr, 3, 1)) & (d.date <= pd.Timestamp(yr, 5, 8))]
            if len(tr) < 270 or len(te) < 45 or (tr.date.dt.month.isin([3, 4, 5])).sum() < 45:
                continue
            assert tr.date.max() < te.date.min()

            def hours(data):
                return pd.DatetimeIndex(
                    (
                        data.date.to_numpy()[:, None]
                        + np.arange(10, 16).astype("timedelta64[h]")[None, :]
                    ).ravel()
                )

            train, test = hours(tr), hours(te)
            scale = tr.day.median()
            u = y[i].reindex(train).to_numpy().reshape(-1, 6) * 100 / scale
            v = y[i].reindex(test).to_numpy().reshape(-1, 6) * 100 / scale
            np.testing.assert_allclose(v.mean(1), 100 * te.day.to_numpy() / scale)
            np.testing.assert_allclose(u.mean(1), 100 * tr.day.to_numpy() / scale)
            rn = tr.night.to_numpy() / scale
            tn = te.night.to_numpy() / scale
            x = np.column_stack([tr[features].to_numpy(), rn])
            z = np.column_stack([te[features].to_numpy(), tn])
            fit = ridge_predict(x, u, x)
            pred = ridge_predict(x, u, z)
            res = u - fit
            # Estimate the within-day covariance before masking. Winsorising
            # residuals bounds the influence of occasional large meter changes.
            med = np.median(res, axis=0)
            mad = np.maximum(1e-5, 1.4826 * np.median(np.abs(res - med), axis=0))
            clean = np.clip(res - med, -4 * mad, 4 * mad)
            cov = np.cov(clean.T)
            cov = 0.95 * cov + 0.05 * np.diag(np.maximum(np.diag(cov), 1e-6))
            rad = sun[i].reindex(test).to_numpy().reshape(-1, 6)
            nat = share.reindex(test).to_numpy().reshape(-1, 6)
            distances = ((coords - coords.loc[i]) ** 2).sum(axis=1) ** 0.5
            different = fingerprint.sub(fingerprint[i], axis=0).abs().max() > 1e-5
            neighbour = distances[different].idxmin()
            rad_alt = sun[neighbour].reindex(test).to_numpy().reshape(-1, 6)
            assert np.isfinite(rad_alt).all() and (rad_alt >= 0).all()
            spring = tr[tr.date.dt.month.isin([3, 4, 5])]
            shift = (spring.day - spring.night).groupby(spring.dow).median()
            simple = tn + te.dow.map(shift).fillna(shift.median()).to_numpy() / scale
            b = dict(
                neighbour=rad_alt,
                km=distances[neighbour] / 1e3,
                shift=100 * simple - pred.mean(1),
                year=yr,
                trust=g.loc[i, "trust"],
                stable=g.loc[i, "no_solar"],
                listed=g.loc[i, "listed"],
                exact=g.loc[i, "matched"],
                chp=g.loc[i, "chp"],
                dates=te.date.to_numpy(),
                weeks=((te.date - pd.Timestamp(yr, 3, 1)).dt.days // 7).to_numpy(),
                dow=te.dow.to_numpy(),
                daily=te.solar_kwh_m2.to_numpy(),
                t=te.t_mean.to_numpy(),
                actual=v,
                error=pred - v,
                rad=rad,
                nat=nat,
                cov=cov,
                night=tn,
            )
            assert np.isfinite(rad).all() and np.isfinite(nat).all()
            assert np.all(rad >= 0) and np.all(nat >= 0)
            samples.append(b)
    # The donor alternative assumes unaffected outcomes at all unlisted
    # locations outside the test trust. Leave out the entire trust at a time.
    for year in (2024, year_test):
        group = [b for b in samples if b["year"] == year]
        residuals = pd.concat(
            [
                pd.DataFrame(b["error"], index=b["dates"]).assign(trust=b["trust"])
                for b in group
                if not b["listed"]
            ]
        )
        for trust in set(b["trust"] for b in group):
            common = (
                residuals[residuals.trust != trust].drop(columns="trust").groupby(level=0).median()
            )
            for b in group:
                if b["trust"] == trust:
                    b["drift"] = common.reindex(b["dates"]).to_numpy()
                    assert np.isfinite(b["drift"]).all()
    return samples


def nuisance(b, full=True):
    n = len(b["daily"])
    if not full:
        return np.ones((n, 1))
    # Nuisance profiles can differ by day of week, calendar week, temperature
    # and concurrent overnight import. All slots receive their own coefficients.
    return np.column_stack([np.eye(10)[b["weeks"]], np.eye(8)[b["dow"]], b["t"], b["night"]])


def residualize(a, x):
    return a - x @ (np.linalg.pinv(x) @ a)


def injections(b, replay):
    shapes = sigs(b)
    assert np.min(b["actual"]) >= 0
    np.testing.assert_allclose(
        shapes[:4].mean(2), np.broadcast_to(shapes[0].mean(1), (4, len(b["daily"])))
    )
    sim = np.minimum(
        np.array(DOSES)[None, :, None, None] * shapes[:, None], b["actual"][None, None]
    )
    check = SHAPES.index("daily check")
    sim[check] = np.minimum(
        np.array(DOSES)[:, None, None] * shapes[check, None],
        b["actual"].mean(axis=1, keepdims=True),
    )
    shape_names = SHAPES
    base_template = shapes[1]
    if replay is not None:
        # External weather is the common exposure used by every detector.
        # The external target enters only the intervention simulator.
        base_template, profile = replay
        assert np.isfinite(base_template).all() and np.isfinite(profile).all()
        assert base_template.shape == profile.shape == b["actual"].shape
        assert (base_template >= 0).all() and (profile >= 0).all()
        sim = np.minimum(np.array(DOSES)[:, None, None] * profile, b["actual"])
        shape_names = ["archived PV"]
    sim = sim.reshape(-1, len(b["daily"]), 6)
    err = b["error"][None, :, :] + np.concatenate([np.zeros_like(sim[:1]), sim])
    return err, sim, base_template, shape_names


def detect(b, *, replay=None, natural=False):
    if natural:
        assert replay is None
        err = b["error"][None]
        base_template = (
            b["daily"][:, None] * b["rad"] / np.maximum(b["rad"].mean(axis=1, keepdims=True), 1e-8)
        )
        sim, shape_names = None, None
    else:
        err, sim, base_template, shape_names = injections(b, replay)
    # Include the 2024 pseudo-intervention as a negative control.
    designs = {
        "daily ridge": (np.ones((1, 6)) / 6, False, False),
        "weekday shift": (np.ones((1, 6)) / 6, False, False),
        "daily adjusted": (np.ones((1, 6)) / 6, True, False),
        "hourly": (np.eye(6), True, False),
        "hourly GLS": (np.eye(6), True, True),
        "physical GLS": (np.eye(6), True, True),
        "hourly donor GLS": (np.eye(6), True, True),
        "smooth GLS": (np.eye(6), True, True),
        "smooth hourly": (np.eye(6), True, False),
        "shape": (helmert(6), True, False),
        "shape GLS": (helmert(6), True, True),
    }
    if replay is not None:
        del designs["physical GLS"]
    if natural:
        del designs["hourly donor GLS"]
    estimates = {}
    # Leave out calendar weeks and recompute nuisance fits for the jackknife.
    for name, (P, adjust, gls) in designs.items():
        precision = np.linalg.inv(P @ b["cov"] @ P.T) if gls else np.eye(len(P))
        # The exposure is derived from weather only. National generation and
        # solar test targets never enter the detector.
        x = nuisance(b, adjust)
        score = []
        template = base_template
        if name == "physical GLS":
            template = 10 * b["rad"]
        if name.startswith("smooth"):
            # Hourly misalignment and cloud variation are approximated by a
            # fixed symmetric smoothing kernel with reflection at the edges.
            q = np.pad(template, ((0, 0), (1, 1)), mode="edge")
            template = (q[:, :-2] + 2 * q[:, 1:-1] + q[:, 2:]) / 4
        outcomes = err - b["drift"][None] if "donor" in name else err
        if name == "weekday shift":
            outcomes = err + b["shift"][None, :, None]
        for w in [-1, *np.unique(b["weeks"])]:
            ok = b["weeks"] != w
            signature = template[ok] @ P.T
            s = residualize(signature, x[ok])
            filt = (s @ precision) @ P
            assert np.max(np.abs(x[ok].T @ filt)) <= 1e-4 * max(1, np.linalg.norm(filt))
            denom = (filt * template[ok]).sum()
            assert denom > 1e-10
            score.append(np.einsum("kh,nkh->n", filt, outcomes[:, ok]) / denom)
        se = np.maximum(np.std(score[1:], axis=0) * np.sqrt(len(score) - 2), 1e-7)
        estimates[name] = (score[0], score[0] / se)
    # Unknown profile: calibrate the maximum t statistic itself, keeping the
    # same family for controls and altered sites. No shape labels in the rule.
    stacked = np.stack([estimates[k] for k in ("daily adjusted", "hourly GLS")])
    sel = stacked[:, 1].argmax(axis=0)
    estimates["adaptive"] = (
        stacked[sel, 0, np.arange(len(sel))],
        stacked[sel, 1, np.arange(len(sel))],
    )
    rows = []
    for method, (raw, tval) in estimates.items():
        for j in range(len(tval)):
            shape = shape_names[(j - 1) // len(DOSES)] if j else "untouched"
            dose = DOSES[(j - 1) % len(DOSES)] if j else 0
            rows.append(
                dict(
                    year=b["year"],
                    trust=b["trust"],
                    stable=b["stable"],
                    listed=b["listed"],
                    exact=b["exact"],
                    method=method,
                    shape=shape,
                    dose=dose,
                    score=tval[j],
                    estimate=raw[j],
                    null=tval[0],
                    null_estimate=raw[0],
                    change=sim[j - 1].mean() if j else 0.0,
                )
            )
    return rows


def aggregate(rows, year_test=2026):
    summaries = []
    for label, pool in [
        ("all", rows[~rows.listed]),
        ("stable zero solar", rows[~rows.listed & rows.stable]),
    ]:
        for model, frame in pool.groupby("method"):
            cal = frame[(frame.year == 2024) & (frame.dose == 0)]
            test = frame[(frame.year == year_test) & (frame.dose > 0)]
            for (regime, dose), d in test.groupby(["shape", "dose"]):
                t, labels = pd.factorize(d.trust)
                cut = np.array(
                    [
                        np.quantile(cal.loc[cal.trust != k, "score"], 0.95, method="higher")
                        for k in labels
                    ]
                )[t]
                control = d.null.to_numpy()
                mod = d.score.to_numpy()
                n = len(d)
                # Retrospective fixed-FPR comparisons are descriptive ROC points.
                # All operational decisions in the previous column use 2024 only.
                fixed = np.sort(control)[-(int(np.floor(0.05 * n)) + 1)]
                pairs = t[:, None] != t[None, :]
                auc = np.mean(((mod[:, None] > control) + 0.5 * (mod[:, None] == control))[pairs])
                summaries.append(
                    dict(
                        group=label,
                        method=model,
                        injection=regime,
                        dose=dose,
                        sites=n,
                        trusts=len(labels),
                        calibration=len(cal),
                        cutoff=np.median(cut),
                        untouched=int((control > cut).sum()),
                        detected=int((mod > cut).sum()),
                        fixed_untouched=int((control > fixed).sum()),
                        fixed_detected=int((mod > fixed).sum()),
                        auc=auc,
                        mean_offset=d.change.mean(),
                        median_offset=d.change.median(),
                        median_estimate=d.estimate.median(),
                        median_abs_error=np.median(np.abs(d.estimate - dose)),
                        median_abs_null=np.median(np.abs(d.null_estimate)),
                    )
                )
    return pd.DataFrame(summaries)


if __name__ == "__main__":
    data = site_data()
    print("site windows", len(data), flush=True)
    test = [b for b in data if b["year"] == 2026 and not b["listed"]]
    print("neighbour distances km", np.quantile([b["km"] for b in test], [0, 0.25, 0.5, 0.75, 1]))
    print("minimum", min(b["actual"].min() for b in data))
    stats = pd.DataFrame([row for b in data for row in detect(b)])
    table = aggregate(stats)
    print(
        table[(table.group == "all") & (table.dose == 2)][
            ["method", "injection", "sites", "untouched", "detected", "fixed_detected", "auc"]
        ].to_string(index=False),
        flush=True,
    )
    old = pd.read_csv(HERE / "power.csv")
    check = table[
        (table.injection == "daily check") & (table.method.isin(["daily ridge", "weekday shift"]))
    ].copy()
    check["model"] = check["method"].replace({"daily ridge": "night ridge"})
    compare = check.merge(
        old[(old.score == "week jackknife") & (old.solar == "actual")],
        on=["group", "dose", "model"],
        validate="one_to_one",
    )
    assert len(compare) == 16
    assert np.all(compare.detected == compare.flagged)
    np.testing.assert_allclose(compare.auc_x, compare.auc_y, atol=1e-6)
    valid = table.injection != "daily check"
    table[valid].to_csv(HERE / "detector.csv", index=False, float_format="%.7g")
