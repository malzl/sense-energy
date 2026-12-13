"""Verify EpICL's day-ahead forecast of daily site import as local history grows.

Run `prepare` in the study environment, `infer` with the pinned EpICL release,
and `score` in the study environment. The frozen protocol uses the twelve
previously selected monthly benchmark dates, complete original 48-slot days,
calendar and issued degree days. Each fit is local, with no hospital tuning.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "results/experiments/hospital_forecast/main"
DEST = STUDY / "epicl/site_history"
FEATURES = [
    "weekday_sin",
    "weekday_cos",
    "weekend",
    "year_sin",
    "year_cos",
    "holiday",
    "hdd",
    "cdd",
]
ARMS = ("two_weeks", "six_weeks", "twelve_weeks", "spread_same_count", "all_available")
# EpICL defines a continuous distribution; integrate its CDF through a fine quantile grid.
LEVELS = np.r_[0.00001, 0.0001, np.arange(1, 1000) / 1000, 0.9999, 0.99999]
SOURCE_REV = "10322713540cfd327ec73c97e2994d26bb582d6c"
WEIGHT_REV = "55c16395cf6a4971bef88a2be5c556aba6a6e21b"


def contexts(frame, target):
    end = pd.Timestamp(target) - pd.Timedelta(days=1)
    past = frame.loc[(frame.day < end) & frame.daily_kwh.notna()]
    # The target is issued at 16:30 on the preceding day. Its daily total is still unknown.
    dense = [past.loc[past.day >= end - pd.Timedelta(weeks=w)] for w in (2, 6, 12)]
    if any(len(part) < minimum for part, minimum in zip(dense, [10, 30, 60], strict=True)):
        return None
    spread = []
    for weekday, n in dense[0].day.dt.weekday.value_counts().items():
        candidates = dense[2].loc[dense[2].day.dt.weekday.eq(weekday)]
        pos = np.linspace(0, len(candidates) - 1, n).round().astype(int) if n > 1 else [-1]
        spread.append(candidates.iloc[pos])
    spread = pd.concat(spread).sort_values("day")
    assert sorted(spread.day.dt.weekday) == sorted(dense[0].day.dt.weekday)
    return dict(zip(ARMS, [*dense, spread, past], strict=True))


def prepare():
    roster = pd.read_csv(STUDY / "roster.csv")
    with np.load(STUDY / "panel.npz") as a:
        day = (
            pd.to_datetime(a["utc"], unit="ns", utc=True)
            .tz_convert("Europe/London")
            .tz_localize(None)
            .normalize()
        )
        obs = pd.DataFrame(a["y"], index=day)
        total = obs.groupby(level=0).sum(min_count=48)
        total = total.where(obs.groupby(level=0).count().eq(48))
        total.loc[obs.groupby(level=0).size().ne(48)] = np.nan
        holiday = pd.Series(a["calendar"][:, 4], index=day).groupby(level=0).first()
    daily = (
        total.rename_axis(index="day", columns="j")
        .stack(future_stack=True)
        .rename("daily_kwh")
        .reset_index()
    )
    daily["site"] = daily.j.map(roster.site)
    daily["holiday"] = daily.day.map(holiday)
    weekday = daily.day.dt.weekday
    angle = 2 * np.pi * daily.day.dt.dayofyear / 365.25
    daily = daily.assign(
        weekday_sin=np.sin(2 * np.pi * weekday / 7),
        weekday_cos=np.cos(2 * np.pi * weekday / 7),
        weekend=weekday.ge(5).astype(float),
        year_sin=np.sin(angle),
        year_cos=np.cos(angle),
    )
    weather = pd.read_parquet(
        ROOT / "code/data/interim/thermal/issued_daily.parquet",
        columns=["issued_run_utc", "issued_ens_hdd15_5", "issued_ens_cdd18"],
    ).reset_index()
    weather = weather.rename(
        columns={
            "date": "day",
            "site_code": "site",
            "issued_ens_hdd15_5": "hdd",
            "issued_ens_cdd18": "cdd",
        }
    )
    weather["day"] = pd.to_datetime(weather.day)
    daily = daily.merge(weather, on=["site", "day"], how="left", validate="one_to_one")
    gate = (daily.day - pd.Timedelta(days=1) + pd.Timedelta(hours=16, minutes=30)).dt.tz_localize(
        "Europe/London"
    )
    known = daily[["hdd", "cdd"]].notna().any(axis=1)
    assert (daily.loc[known, "issued_run_utc"] <= gate[known]).all()
    daily = daily.drop(columns=["site", "issued_run_utc"]).sort_values(["j", "day"])
    days = pd.read_csv(STUDY / "chronos3/context_check/schedule.csv", parse_dates=["day"]).day
    test = pd.read_parquet(STUDY / "issues.parquet").query("split == 'test'").reset_index(drop=True)
    with np.load(STUDY / "chronos3/large/d01/large_c32768.npz") as old:
        sites = test.iloc[old["row"]].copy()
        sites["chronos_daily_point"] = old["forecast"][:, :48, 6].sum(1, dtype=float)
    eligible = sites.loc[sites.day.isin(days) & sites.n.eq(48), ["day", "j", "chronos_daily_point"]]
    original = daily.loc[daily.daily_kwh.notna(), ["day", "j", "daily_kwh"]]
    cases = eligible.merge(original, on=["day", "j"], validate="one_to_one")
    by_site = dict(iter(daily.groupby("j")))
    cases = cases.loc[[contexts(by_site[r.j], r.day) is not None for r in cases.itertuples()]]
    cases = cases.sort_values(["day", "j"]).reset_index(drop=True)
    assert cases.day.nunique() == 12 and not cases.duplicated(["day", "j"]).any()
    DEST.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(DEST / "daily.parquet", index=False)
    cases.to_parquet(DEST / "cases.parquet", index=False)
    keys = cases[["day", "j"]].to_csv(index=False).encode()
    spec = dict(
        code_revision=SOURCE_REV,
        weights_revision=WEIGHT_REV,
        model="EpICL Large, plain, exact kernel, one view",
        dates=12,
        sites=int(cases.j.nunique()),
        cases=len(cases),
        case_sha256=hashlib.sha256(keys).hexdigest(),
        features=FEATURES,
        arms=ARMS,
        quantiles=LEVELS.tolist(),
        calibration="native",
        target="original daily grid import in kWh",
        comparison="maximum-history Chronos-3 Large sum of half-hour medians, point only; weekday analogue distribution on identical context",
    )
    (DEST / "protocol.json").write_text(json.dumps(spec, indent=2))
    print(
        "Fixed protocol:",
        len(cases),
        "site-days;",
        cases.j.nunique(),
        "sites;",
        spec["case_sha256"],
        flush=True,
    )


def infer(months, device):
    import torch
    from epicl import EpICLRegressor

    torch.set_num_threads(2)
    daily = pd.read_parquet(DEST / "daily.parquet")
    by_site = dict(iter(daily.groupby("j")))
    cases = pd.read_parquet(DEST / "cases.parquet")
    for month in months:
        path = DEST / f"month_{month:02d}.npz"
        selected = cases.loc[cases.day.dt.month.eq(month)]
        if path.exists():
            with np.load(path) as old:
                np.testing.assert_array_equal(old["row"], selected.index)
            continue
        qs, analogue, sigmas, counts, spans = [], [], [], [], []
        for r in selected.itertuples():
            frame = by_site[r.j]
            xq = frame.loc[frame.day.eq(r.day), FEATURES].to_numpy(dtype=float)
            arms = contexts(frame, r.day)
            assert arms is not None
            for name in ARMS:
                part = arms[name]
                matches = part.loc[part.day.dt.weekday.eq(r.day.weekday()), "daily_kwh"]
                if matches.empty:
                    matches = part.daily_kwh
                analogue.append(np.quantile(matches, LEVELS))
                model = EpICLRegressor(
                    size="large",
                    latent=False,
                    n_estimators=1,
                    random_state=0,
                    device=device,
                    n_jobs=2,
                )
                model.fit(part[FEATURES].to_numpy(dtype=float), part.daily_kwh.to_numpy())
                q = model.predict_quantiles(xq, LEVELS)[0]
                e, a, t = [
                    float(v(xq)[0])
                    for v in (model.predict_epistemic, model.predict_aleatoric, model.predict_std)
                ]
                assert (
                    np.isfinite(q).all()
                    and (np.diff(q) >= 0).all()
                    and np.isclose(e * e + a * a, t * t, rtol=1e-5, atol=1e-7)
                )
                qs.append(q)
                sigmas.append([e, a, t])
                counts.append(len(part))
                spans.append((part.day.max() - part.day.min()).days + 1)
        temp = path.with_suffix(".tmp.npz")
        shape = (len(selected), len(ARMS))
        np.savez(
            temp,
            row=selected.index.to_numpy(),
            quantiles=np.array(qs).reshape(*shape, -1),
            analogue=np.array(analogue).reshape(*shape, -1),
            sigma=np.array(sigmas).reshape(*shape, 3),
            contexts=np.array(counts).reshape(shape),
            spans=np.array(spans).reshape(shape),
            levels=LEVELS,
        )
        temp.replace(path)
        print(month, len(selected), "matched site-days complete", flush=True)


def score():
    from copula_scores import _empirical_crps
    from uncertainty import crps

    cases = pd.read_parquet(DEST / "cases.parquet")
    daily = dict(iter(pd.read_parquet(DEST / "daily.parquet").groupby("j")))
    chunks = []
    all_rows = []
    for month in range(1, 13):
        with np.load(DEST / f"month_{month:02d}.npz") as pack:
            np.testing.assert_array_equal(pack["levels"], LEVELS)
            frame = cases.iloc[pack["row"]]
            local = [contexts(daily[r.j], r.day) for r in frame.itertuples()]
            all_rows.extend(pack["row"])
            y = frame.daily_kwh.to_numpy()
            for i, arm in enumerate(ARMS):
                for method, key in [("epicl", "quantiles"), ("weekday_analogue", "analogue")]:
                    q = pack[key][:, i, :]
                    lo, med, hi = (
                        q[:, np.flatnonzero(np.isclose(LEVELS, x))[0]] for x in (0.1, 0.5, 0.9)
                    )
                    row = frame.assign(
                        method=method,
                        arm=arm,
                        n_context=pack["contexts"][:, i],
                        span=pack["spans"][:, i],
                        abs_error=abs(y - med),
                        crps=crps(y, q, LEVELS),
                        cover=(lo <= y) & (y <= hi),
                        width=hi - lo,
                    )
                    if method == "epicl":
                        e, a, t = pack["sigma"][:, i, :].T
                        row = row.assign(
                            epistemic=e, aleatoric=a, epistemic_share=e**2 / np.maximum(t**2, 1e-16)
                        )
                        trimmed = np.r_[0, np.arange(2, len(LEVELS) - 2, 5), len(LEVELS) - 1]
                        row["crps_grid_check"] = crps(y, q[:, trimmed], LEVELS[trimmed]) - row.crps
                    else:
                        exact, covers, widths = [], [], []
                        for k, r in enumerate(frame.itertuples()):
                            part = local[k][arm]
                            sample = part.loc[part.day.dt.weekday.eq(r.day.weekday()), "daily_kwh"]
                            if sample.empty:
                                sample = part.daily_kwh
                            exact.append(_empirical_crps(np.sort(sample), r.daily_kwh))
                            low, high = np.quantile(sample, [0.1, 0.9], method="inverted_cdf")
                            covers.append(low <= r.daily_kwh <= high)
                            widths.append(high - low)
                        row["crps"] = exact
                        row["cover"], row["width"] = covers, widths
                    chunks.append(row)
    np.testing.assert_array_equal(np.sort(all_rows), np.arange(len(cases)))
    raw = pd.concat(chunks, ignore_index=True)
    raw.to_parquet(DEST / "diagnostics.parquet", index=False)
    summaries = []
    for (model, arm), frame in raw.groupby(["method", "arm"]):
        g = frame.groupby("j").mean(numeric_only=True)
        summaries.append(
            dict(
                method=model,
                arm=arm,
                sites=len(g),
                dates=frame.day.nunique(),
                cases=len(frame),
                ncrps=100 * (g.crps / g.daily_kwh).mean(),
                nmae=100 * (g.abs_error / g.daily_kwh).mean(),
                crps_kwh=frame.crps.mean(),
                mae_kwh=frame.abs_error.mean(),
                coverage80=100 * frame.cover.mean(),
                width80_kwh=frame.width.mean(),
                epistemic_sd_pct=100 * (g.epistemic / g.daily_kwh).mean(),
                aleatoric_sd_pct=100 * (g.aleatoric / g.daily_kwh).mean(),
                epistemic_share_pct=100 * g.epistemic_share.mean(),
                median_context=frame.n_context.median(),
                median_context_span=frame.span.median(),
                coarse_minus_fine_crps_kwh=frame.crps_grid_check.mean(),
            )
        )
    base = cases.assign(err=(cases.chronos_daily_point - cases.daily_kwh).abs())
    g = base.groupby("j").mean(numeric_only=True)
    summaries.append(
        dict(
            method="chronos3_large_sum_of_medians",
            arm="32768_halfhours",
            sites=len(g),
            dates=base.day.nunique(),
            cases=len(base),
            nmae=100 * (g.err / g.daily_kwh).mean(),
            mae_kwh=base.err.mean(),
        )
    )
    summary = pd.DataFrame(summaries)
    summary.to_csv(DEST / "scores.csv", index=False)
    # Couple all sites in the same held-out month when resampling 12 monthly forecast dates.
    dates = sorted(raw.day.unique())
    counts = np.random.default_rng(413).multinomial(
        len(dates), np.full(len(dates), 1 / len(dates)), size=1999
    )

    def cells(frame, key):
        return frame.pivot(index="day", columns="j", values=key).reindex(dates).fillna(0).to_numpy()

    den0 = cells(base, "daily_kwh")
    den = counts @ den0
    keep = (den > 0).all(1)
    result = []
    for arm, ref, reference in [
        ("six_weeks", "two_weeks", "epicl"),
        ("twelve_weeks", "two_weeks", "epicl"),
        ("spread_same_count", "two_weeks", "epicl"),
        ("all_available", "twelve_weeks", "epicl"),
        *[(a, a, "weekday_analogue") for a in ARMS],
    ]:
        a = raw.loc[(raw.method == "epicl") & (raw.arm == arm)]
        b = raw.loc[(raw.method == reference) & (raw.arm == ref)]
        for key in ["crps", "abs_error"]:
            diff = cells(a, key) - cells(b, key)
            boots = 100 * ((counts[keep] @ diff) / den[keep]).mean(1)
            lo, hi = np.quantile(boots, [0.025, 0.975])
            result.append(
                dict(
                    arm=arm,
                    reference_arm=ref,
                    reference_model=reference,
                    metric=key,
                    change_pp=100 * (diff.sum(0) / den0.sum(0)).mean(),
                    lo=lo,
                    hi=hi,
                    draws=int(keep.sum()),
                )
            )
    pd.DataFrame(result).to_csv(DEST / "paired.csv", index=False)
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "infer", "score"])
    parser.add_argument(
        "--months", type=int, nargs="+", default=list(range(1, 13)), choices=range(1, 13)
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.step == "prepare":
        prepare()
    elif args.step == "infer":
        infer(args.months, args.device)
    else:
        score()
