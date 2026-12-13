"""Score common rows, calculate paired date-block intervals and retain auditable site forecasts."""

import numpy as np
import pandas as pd
from design import DATES, load, positions
from windows import STAGES

FAMILIES = ["lgb", "tiny", "chronos2", "t0gamma", "timestral"]
SIMPLE = ["last_week", "ema", "ema_level", "sarima", "harmonic_sarima"]


def measures(e, y, site):
    codes, labels = pd.factorize(site)
    den = np.bincount(codes, weights=y)
    ok = den > 0
    ae = np.bincount(codes, weights=np.abs(e))
    se = np.bincount(codes, weights=e)
    return dict(
        rows=len(y),
        sites=int(ok.sum()),
        site_nmae=100 * np.mean(ae[ok] / den[ok]),
        median_site_nmae=100 * np.median(ae[ok] / den[ok]),
        pooled_nmae=100 * ae.sum() / den.sum(),
        site_bias=100 * np.mean(se[ok] / den[ok]),
        pooled_bias=100 * se.sum() / den.sum(),
        mae_kwh=np.abs(e).mean(),
        rmse_kwh=np.sqrt(np.square(e).mean()),
    )


def contrasts(study, f, names, group):
    # Resample whole 14-calendar-day blocks jointly across all sites, holding the cohort fixed.
    d = (f.day - f.day.min()).dt.days.to_numpy() // 14
    j, sites = pd.factorize(f.site)
    n = len(sites)
    blocks, b = np.unique(d, return_inverse=True)
    shape = (len(blocks), n)

    def accumulate(v):
        return np.bincount(b * n + j, weights=v, minlength=np.prod(shape)).reshape(shape)

    den = accumulate(f.actual)
    rng = np.random.default_rng(413)
    counts = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=2000)
    boot_y = counts @ den
    y = f.actual.to_numpy()
    errors = {m: accumulate(np.abs(f[m] - y)) for m in names}

    def ratio(a, b):
        return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)

    trusts = f[["site", "trust"]].drop_duplicates().set_index("site").reindex(sites).trust
    comps = []
    if study == "main":
        for fam in FAMILIES:
            comps += [
                (fam + "_calendar", fam + "_load"),
                (fam + "_temp_only", fam + "_load"),
                (fam + "_weather", fam + "_calendar"),
                (fam + "_weather", fam + "_load"),
            ]
        comps += [
            (m, "ema")
            for m in [
                "chronos2_load",
                "t0gamma_load",
                "timestral_load",
                "tiny_load",
                "lgb_weather",
                "harmonic_sarima",
            ]
        ]
        comps += [
            (m, "chronos2_load")
            for m in ["t0gamma_load", "timestral_load", "tiny_weather", "lgb_weather"]
        ]
    else:
        for fam in FAMILIES:
            comps += [
                (fam + "_temp_only", fam + "_load"),
                (fam + "_calendar", fam + "_load"),
                (fam + "_weather", fam + "_calendar"),
                (fam + "_visits", fam + "_weather"),
                (fam + "_traffic", fam + "_visits"),
                (fam + "_traffic", fam + "_weather"),
            ]
        comps += [("lgb_weather_roads", "lgb_weather")]
    out = []
    for a, c in comps:
        if a not in names or c not in names:
            continue
        diff = errors[a] - errors[c]
        bs = 100 * np.nanmean(ratio(counts @ diff, boot_y), axis=1)
        ds = 100 * ratio(diff.sum(axis=0), den.sum(axis=0))
        loo = (
            [np.nanmean(ds[trusts.to_numpy() != t]) for t in trusts.unique()]
            if len(trusts.unique()) > 1
            else [np.nan]
        )
        out.append(
            dict(
                sample=group,
                model=a,
                reference=c,
                sites=n,
                dates=f.day.nunique(),
                blocks=len(blocks),
                change_pp=np.nanmean(ds),
                lo=np.quantile(bs, 0.025),
                hi=np.quantile(bs, 0.975),
                sites_improved=int(np.sum(ds < 0)),
                leave_trust_out_min=np.min(loo),
                leave_trust_out_max=np.max(loo),
            )
        )
    return out


def evaluate(study):
    out, k, a = load(study)
    test = k[k.split.eq("test")].reset_index(drop=True)
    ix, mask = positions(test)
    truth = a["y"][ix, test.j.to_numpy()[:, None]]
    mask &= np.isfinite(truth)
    row, col = np.where(mask)
    f = test.iloc[row].reset_index(drop=True)
    f["actual"] = truth[mask]
    f["target_utc"] = pd.to_datetime(a["utc"][ix[mask]], unit="ns", utc=True)
    f["lead_hours"] = (f.target_utc - f.issue).dt.total_seconds() / 3600
    assert (f.lead_hours > 0).all() and not f.duplicated(["site", "target_utc"]).any()
    f["clock_hour"] = f.target_utc.dt.tz_convert("Europe/London").dt.hour
    meta = pd.read_csv(out / "roster.csv", index_col=0)
    f["trust"] = f.site.map(meta.organisation_name).fillna(f.site)
    names = SIMPLE.copy()
    for fam in FAMILIES:
        stages = (
            [*STAGES["mobility"], "weather_roads"]
            if study == "mobility" and fam == "lgb"
            else STAGES[study]
        )
        names.extend(fam + "_" + s for s in stages)
    for name in names:
        p = np.load(out / (name + ".npy"))
        assert p.shape == truth.shape and np.isfinite(p).all()
        f[name] = p[mask]
    f[
        ["issue", "target_utc", "day", "site", "trust", "lead_hours", "actual", "scheduled", *names]
    ].to_parquet(out / "forecasts.parquet", index=False)
    groups = {
        "scheduled": f.scheduled,
        "all tested dates": np.ones(len(f), bool),
        "bank holiday": f.holiday,
        "heatwave": f.heatwave,
        "cold spell": f.cold_spell,
        "maximum at least 28 C": f.t_max >= 28,
        "mean at most 2 C": f.t_mean <= 2,
        "test day weather fully available": f.scheduled & f.weather_coverage.eq(1),
    }
    # Extra event/holiday dates only enter named event rows and 'all tested dates'.
    scope = f.scheduled
    for season, months in {
        "winter": [12, 1, 2],
        "spring": [3, 4, 5],
        "summer": [6, 7, 8],
        "autumn": [9, 10, 11],
    }.items():
        groups[season] = scope & f.day.dt.month.isin(months)
    for lo, hi in [(0, 12), (12, 18), (18, 24), (24, 30), (30, 40)]:
        groups[f"lead [{lo}, {hi}) h"] = scope & f.lead_hours.between(lo, hi, inclusive="left")
    groups["weekend"] = scope & (f.day.dt.dayofweek >= 5)
    groups["weekday"] = scope & (f.day.dt.dayofweek < 5)
    groups["evening 16-20"] = scope & f.clock_hour.between(16, 19)
    groups["overnight 00-06"] = scope & (f.clock_hour < 6)
    for plant in meta.plant.unique():
        groups[plant] = scope & f.site.map(meta.plant).eq(plant)
    groups["inpatient"] = scope & f.site.map(meta.inpatient)
    groups["other clinical"] = scope & ~f.site.map(meta.inpatient)
    middle = (
        pd.Timestamp(DATES[study][4])
        + (pd.Timestamp(DATES[study][5]) - pd.Timestamp(DATES[study][4])) / 2
    )
    groups["first test half"] = scope & (f.day <= middle)
    groups["second test half"] = scope & (f.day > middle)
    if study == "mobility":
        q = k[k.split.eq("train")].groupby("site").log_visits.quantile(0.9)
        groups["high footfall"] = scope & f.log_visits.ge(f.site.map(q))
        groups["other recorded footfall"] = scope & f.log_visits.lt(f.site.map(q))
        groups["matched roads"] = scope & f.usual_flow.notna() & f.recent_flow.notna()
    scores = []

    def record(label, group, tab):
        if len(tab) == 0:
            return
        y = tab.actual.to_numpy(dtype="float64")
        for model in names:
            scores.append(
                dict(
                    category=label,
                    group=group,
                    model=model,
                    dates=tab.day.nunique(),
                    trusts=tab.trust.nunique(),
                    **measures(tab[model].to_numpy(dtype="float64") - y, y, tab.site),
                )
            )

    for group, which in groups.items():
        record("regime", group, f.loc[which])
    for key in ["site", "trust"]:
        for label, sub in f[scope].groupby(key):
            record(key, label, sub)
    scores = pd.DataFrame(scores)
    scores.to_csv(out / "scores.csv", index=False)
    comparisons = []
    for group in (
        ["scheduled", "inpatient", "test day weather fully available"]
        if study == "main"
        else ["scheduled", "matched roads", "high footfall"]
    ):
        comparisons += contrasts(study, f[groups[group]], names, group)
    pd.DataFrame(comparisons).to_csv(out / "paired.csv", index=False)
    print(
        study,
        scores[(scores.category == "regime") & (scores.group == "scheduled")]
        .sort_values("site_nmae")[["model", "site_nmae", "pooled_nmae"]]
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    for study in DATES:
        evaluate(study)
