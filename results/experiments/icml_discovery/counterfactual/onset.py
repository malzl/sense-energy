"""Independent registry labels and ERIC first positive reports.

Labels are never inferred from import records. The registry gives connection
dates. The annual returns locate a first positive report within a fiscal year.
Only aggregate results are written. No location or meter IDs are exported.
"""

from datetime import timedelta

import numpy as np
import pandas as pd
from annual import code, read
from detector import detect, hourly
from masked import HERE, INTERIM_DIR, PROCESSED_DIR, load, ridge_predict

from sense_energy.data.site_context import repd_table


def registry(g):
    meters = pd.read_parquet(PROCESSED_DIR / "elec/meter/series_index.parquet").set_index(
        "series_id"
    )
    path = next((INTERIM_DIR.parent / "external").glob("nged_ecr/*/*.csv"))
    e = pd.read_csv(path, encoding="latin-1", dtype=str)
    e = e[(e.energy_source_1 == "Solar") & (e.connection_status == "Connected")].copy()
    at_postcode = e.postcode.map(code).isin(g.postcode.map(code)).sum()
    e["start"] = pd.to_datetime(e.date_connected, dayfirst=True, errors="coerce")
    e = e.assign(mpxn=e["import_mpan/msid"].str.findall(r"\d{13}")).explode("mpxn")
    rows = meters.reset_index().merge(e, left_on="series_id", right_on="mpxn")
    rows = rows[rows.start.between("2023-01-01", "2026-05-08")].copy()
    assert rows.series_id.is_unique
    assert (rows.postcode.map(code) == rows.site_code.map(g.postcode.map(code))).all()
    r = repd_table()
    r = r[(r.technology == "Solar Photovoltaics") & (r.postcode_norm.isin(g.postcode.map(code)))]
    counts = dict(
        repd_solar_at_postcodes=len(r),
        repd_operational_dates=r.operational.notna().sum(),
        nged_solar_at_postcodes=at_postcode,
        matched_meters=rows.series_id.nunique(),
        matched_sites=rows.site_code.nunique(),
    )
    return meters, rows, counts


def panels():
    out, g, features = load()
    base = out[["date", "dow"] + features[:14]].drop_duplicates("date")
    weather = pd.read_parquet(INTERIM_DIR / "weather_daily.parquet")
    daily = weather.merge(base, on="date", validate="many_to_one").dropna(subset=features)
    weather = {i: d.set_index("date").sort_index() for i, d in daily.groupby("site_code")}
    for year in (23, 24, 25):
        eric = read(year).set_index("site_code").reindex(g.index)
        g[year] = eric.solar_generated_kwh.where(eric.postcode == g.postcode.map(code))
    meters, events, counts = registry(g)
    _, sun, _ = hourly()
    return g, weather, features, sun, meters, events, counts


def readings(which):
    raw = 2 * pd.read_parquet(PROCESSED_DIR / f"elec/{which}/wide_raw.parquet")
    raw.index = pd.to_datetime(raw.index, utc=True).tz_convert("Europe/London").tz_localize(None)
    q = raw[(raw.index.hour >= 10) & (raw.index.hour < 16)]
    blocks = q.groupby(q.index.floor("h"))
    y = blocks.mean().where(blocks.count() == 2)
    q = raw[raw.index.hour < 4]
    blocks = q.groupby(q.index.normalize())
    night = blocks.mean().where(blocks.count() == 8)
    return y, night


def dataset(i, site, frame, sun, readings):
    y, night = readings
    frame = frame.loc["2023-01-01":"2026-05-08"].copy()
    frame["night"] = night[i].reindex(frame.index)
    hours = pd.DatetimeIndex(
        (frame.index.to_numpy()[:, None] + np.arange(10, 16).astype("timedelta64[h]")).ravel()
    )
    frame[list(range(6))] = y[i].reindex(hours).to_numpy().reshape(-1, 6)
    frame[list(range(6, 12))] = sun[site].reindex(hours).to_numpy().reshape(-1, 6)
    q = frame.dropna(subset=["night"] + list(range(12)))
    q = q[(q.night > 0) & (q[list(range(6))].min(axis=1) >= 0)]
    q = q.copy()
    q["day"] = q[list(range(6))].mean(axis=1)
    return q


def score(frame, features, cut, begin, n_days):
    tr = frame[(frame.index < cut) & (frame.day > 0)]
    te = frame[(frame.index >= begin) & (frame.index < begin + timedelta(days=n_days))]
    assert cut <= begin
    if len(tr) < 270 or len(te) < np.ceil(n_days * 0.65):
        return None
    scale = tr.day.median()
    x = np.column_stack([tr[features].to_numpy(), tr.night.to_numpy() / scale])
    z = np.column_stack([te[features].to_numpy(), te.night.to_numpy() / scale])
    u = tr[list(range(6))].to_numpy() * 100 / scale
    v = te[list(range(6))].to_numpy() * 100 / scale
    pred = ridge_predict(x, u, z)
    res = u - ridge_predict(x, u, x)
    med = np.median(res, axis=0)
    mad = np.maximum(1e-5, 1.4826 * np.median(np.abs(res - med), axis=0))
    clean = np.clip(res - med, -4 * mad, 4 * mad)
    cov = np.cov(clean.T)
    cov = 0.95 * cov + 0.05 * np.diag(np.maximum(np.diag(cov), 1e-6))
    shift = (tr.day - tr.night).groupby(tr.dow).median()
    simple = 100 * (te.night + te.dow.map(shift).fillna(shift.median())).to_numpy() / scale
    b = dict(
        error=pred - v,
        cov=cov,
        shift=simple - pred.mean(1),
        rad=te[list(range(6, 12))].to_numpy(),
        daily=te.solar_kwh_m2.to_numpy(),
        night=te.night.to_numpy() / scale,
        t=te.t_mean.to_numpy(),
        weeks=((te.index - begin).days // 7).to_numpy(),
        dow=te.dow.to_numpy(),
        year=begin.year,
        trust="",
        stable=False,
        listed=False,
        exact=False,
    )
    return {r["method"]: r["score"] for r in detect(b, natural=True)}


def contrast(tab):
    # Compare each labelled site to other trusts on the identical dates.
    out = []
    for (period, method), frame in tab.groupby(["period", "method"]):
        cases = frame[frame.case]
        for r in cases.itertuples():
            controls = frame[(~frame.case) & (frame.trust != r.trust)]
            assert len(controls) >= 20
            q = np.quantile(controls.score, 0.95, method="higher")
            out.append(
                dict(
                    period=period,
                    method=method,
                    trust=r.trust,
                    controls=len(controls),
                    flag=int(r.score > q),
                    null=(controls.score > q).mean(),
                    auc=np.mean((r.score > controls.score) + 0.5 * (r.score == controls.score)),
                )
            )
    return out


def summarise(records, group):
    frame = pd.DataFrame(records)
    return (
        frame.groupby(["period", "method"])
        .agg(
            cases=("trust", "size"),
            case_trusts=("trust", "nunique"),
            mean_controls=("controls", "mean"),
            flagged=("flag", "sum"),
            null_rate=("null", "mean"),
            auc=("auc", "mean"),
        )
        .reset_index()
        .assign(group=group)
    )


def nged(g, weather, features, sun, meters, events):
    # Negative controls are unlisted locations reporting zero generation in
    # every annual return. Select one meter by historical availability only.
    raw = readings("meter")
    data = {
        i: dataset(i, s, weather[s], sun, raw) for i, s in meters.site_code.items() if s in weather
    }
    control = g.index[
        (g[[23, 24, 25]] == 0).all(axis=1) & (~g.listed) & (~g.index.isin(events.site_code))
    ]
    contrasts = []
    for event in events.itertuples():
        cut = event.start - timedelta(days=69)
        match = {event.series_id: event.site_code}
        for site in control:
            candidates = [i for i in meters.index[meters.site_code == site] if i in data]
            if candidates:
                winner = max(candidates, key=lambda i: ((data[i].index < cut).sum(), i))
                match[winner] = site
        rows = []
        for i, s in match.items():
            pre = score(data[i], features, cut, cut, 69)
            post = score(data[i], features, cut, event.start + timedelta(days=1), 69)
            if pre is None or post is None:
                continue
            for method in pre:
                for period, value in [
                    ("before", pre[method]),
                    ("after", post[method]),
                    ("change", post[method] - pre[method]),
                ]:
                    rows.append(
                        dict(
                            period=period,
                            method=method,
                            score=value,
                            case=i == event.series_id,
                            trust=g.loc[s, "trust"],
                        )
                    )
        assert any(r["case"] for r in rows), "linked meter with insufficient coverage"
        contrasts.extend(contrast(pd.DataFrame(rows)))
    return summarise(contrasts, "NGED matched import meters")


def eric(g, weather, features, sun):
    raw = readings("site")
    data = {i: dataset(i, i, weather[i], sun, raw) for i in g.index if i in weather}
    contrasts = []
    paired = []
    for year in (24, 25):
        # Score the first complete window AFTER the financial year of
        # first recorded generation. No post-start demand enters fitting.
        begin = pd.Timestamp(year + 2001, 4, 1)
        cut = pd.Timestamp(year + 2000, 4, 1)
        pre_start = cut - timedelta(days=38)
        rows = []
        sensitivity = []
        for i, frame in data.items():
            scores = score(frame, features, cut, begin, 38)
            if scores is None:
                continue
            if (g.loc[i, list(range(23, year))] != 0).any() or pd.isna(g.loc[i, year]):
                continue
            case = g.loc[i, year] > 0
            for method, value in scores.items():
                rows.append(
                    dict(
                        period="after report year",
                        method=method,
                        score=value,
                        case=case,
                        trust=g.loc[i, "trust"],
                    )
                )
            pre = score(frame, features, pre_start, pre_start, 38)
            post = score(frame, features, pre_start, begin, 38)
            if pre is None or post is None:
                continue
            for method in pre:
                for period, value in [
                    ("before", pre[method]),
                    ("after", post[method]),
                    ("change", post[method] - pre[method]),
                ]:
                    sensitivity.append(
                        dict(
                            period=period,
                            method=method,
                            score=value,
                            case=case,
                            trust=g.loc[i, "trust"],
                        )
                    )
        contrasts.extend(contrast(pd.DataFrame(rows)))
        paired.extend(contrast(pd.DataFrame(sensitivity)))
    return pd.concat(
        [
            summarise(contrasts, "ERIC first positive report"),
            summarise(paired, "ERIC paired periods"),
        ]
    )


if __name__ == "__main__":
    g, weather, features, sun, meters, events, counts = panels()
    counts["positive_before_2024_25"] = (g.loc[events.site_code, 23] > 0).sum()
    print(counts, flush=True)
    table = nged(g, weather, features, sun, meters, events)
    table = pd.concat([table, eric(g, weather, features, sun)])
    print(table.round(3).to_string(index=False), flush=True)
    pd.DataFrame([counts]).to_csv(HERE / "onset_linkage.csv", index=False)
    table.to_csv(HERE / "onset.csv", index=False, float_format="%.7g")
