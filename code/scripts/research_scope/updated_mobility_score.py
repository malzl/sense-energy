"""Aggregate site/day forecasts, with synchronized block intervals and event-day comparisons."""

import json

import numpy as np
import pandas as pd
from updated_mobility import DATA_DIR, DATES, OUT, evaluate, source

from sense_energy.analysis.weather_events import heat_thresholds, site_events
from sense_energy.data.strikes import strike_days
from sense_energy.experiments.features import _holiday_set

METRICS = {
    "half_hour_nmae": ("abs_error", "demand", 100),
    "peak_nmae": ("peak_error", "peak", 100),
    "peak_timing_h": ("timing", "nonflat", 1),
    "coverage80_pct": ("in80", "slots", 100),
    "crps_grid_normalized_pct": ("crps_sum", "demand", 100),
    "pinball_kw": ("pinball", "one", 1),
    "capture_pct": ("cut", "attainable", 100),
}


def main(family_only=None):
    visits, _, _, matched = source()
    own = visits[matched.to_numpy()].set_axis(matched.index, axis=1)
    typical = (
        pd.concat([own.shift(7 * i) for i in (1, 2, 3, 4)], keys=range(4)).groupby(level=1).median()
    )
    unusual = np.log(own / typical).abs() > 0.2
    category = pd.DataFrame(
        np.where(unusual, "unusual visits", "typical"), index=DATES, columns=matched.index
    )
    category.loc[DATES.isin(strike_days().date)] = "strike"
    category.loc[
        (DATES.isin(pd.DatetimeIndex(sorted(_holiday_set([2024])))))
        | ((DATES.month == 12) & (DATES.day >= 24))
    ] = "holiday or Christmas"
    category.index = category.index.strftime("%Y-%m-%d")
    kinds = category.rename_axis("day").stack().rename("kind")
    kinds.index.names = ["day", "site"]
    allrows = []
    audits = {}
    weather = pd.read_parquet(DATA_DIR / "interim/weather_daily.parquet")
    ev = site_events(weather[weather.date.dt.year == 2024], heat_thresholds())
    for family in [family_only] if family_only else ["chronos", "timestral", "t0gamma"]:
        files = sorted((OUT / "models" / family).glob("*.parquet"))
        if not files:
            continue
        f = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        if f.empty:
            continue
        assert not f.duplicated(["day", "site", "method"]).any()
        sets = f.groupby(["site", "day"]).method.nunique()
        assert sets.eq(7).all()
        f = f.join(kinds, on=["day", "site"], validate="m:1")
        assert f.kind.notna().all()
        assert f.history_source.eq("raw_available_at_issue").all() and f.in80.notna().all()
        f["crps_sum"] = 2 * f.pinball * f.slots
        f["one"] = 1
        f["heatwave"] = False
        f["cold spell"] = False
        for e in ev[ev.type.isin(["heatwave", "cold spell"])].itertuples():
            mask = (
                (f.site == e.site_code)
                & (f.day >= str(e.start.date()))
                & (f.day <= str(e.end.date()))
            )
            f.loc[mask, e.type] = True
        audits[family] = {
            "completed_site_files": len(files),
            "scored_sites": f.site.nunique(),
            "common_site_days": len(sets),
            "half_hours": int(f[f.method == "base_2016"].slots.sum()),
        }
        for subset, frame in [
            ("all", f),
            ("heatwave", f[f.heatwave]),
            ("cold spell", f[f["cold spell"]]),
            *list(f.groupby("kind")),
        ]:
            if frame.empty:
                continue
            contrasts = [(m, m, "base_" + m.split("_")[-1]) for m in sorted(frame.method.unique())]
            if subset == "all":
                contrasts.append(("six_weeks_minus_one_week", "base_2016", "base_336"))
            for label, meth, ref in contrasts:
                a = frame[frame.method == meth]
                b = frame[frame.method == ref]
                dates = pd.date_range(f.day.min(), f.day.max()).strftime("%Y-%m-%d")
                rng = np.random.default_rng(20261126)
                n = len(dates)
                draws = (
                    rng.integers(n, size=(2000, (n + 13) // 14))[:, :, None] + np.arange(14)
                ).reshape(2000, -1)[:, :n] % n
                weights = (
                    np.stack([np.bincount(d, minlength=n) for d in draws]).astype(float)
                    if subset == "all"
                    else None
                )
                for metric, (num, den, scale) in METRICS.items():

                    def mat(df, key, dates=dates):
                        return (
                            df.pivot(index="day", columns="site", values=key)
                            .reindex(dates)
                            .fillna(0)
                            .to_numpy()
                        )

                    x = mat(a, num)
                    c = mat(b, num)
                    w = mat(a, den)

                    def estimate(top, bot, metric=metric, scale=scale):
                        if metric == "capture_pct":
                            return (
                                scale
                                * top.sum(axis=-1)
                                / np.where(bot.sum(axis=-1) > 0, bot.sum(axis=-1), np.nan)
                            )
                        return scale * np.nanmean(
                            np.divide(top, bot, out=np.full(top.shape, np.nan), where=bot > 0),
                            axis=-1,
                        )

                    value = estimate(x.sum(0), w.sum(0))
                    diff = estimate((x - c).sum(0), w.sum(0))
                    samples = []
                    if weights is not None:
                        samples = estimate(weights @ (x - c), weights @ w)
                    lo, hi = (
                        np.nanquantile(samples, [0.025, 0.975])
                        if len(samples)
                        else (np.nan, np.nan)
                    )
                    allrows.append(
                        dict(
                            family=family,
                            subset=subset,
                            method=label,
                            metric=metric,
                            sites=a.site.nunique(),
                            site_days=len(a),
                            value=value,
                            delta=diff,
                            lo=lo,
                            hi=hi,
                        )
                    )
    if family_only:
        pd.DataFrame(allrows).to_csv(OUT / f"foundation_{family_only}_scores.csv", index=False)
        return
    pd.DataFrame(allrows).to_csv(OUT / "foundation_electricity_scores.csv", index=False)
    (OUT / "model_coverage.json").write_text(json.dumps(audits, indent=2))
    for family in ["timestral", "t0gamma", "chronos"]:
        fs = sorted((OUT / "visit_models" / family).glob("*.parquet"))
        if len(fs) == 40:
            evaluate([pd.read_parquet(p) for p in fs], f"national_visits_{family}")


if __name__ == "__main__":
    main()
