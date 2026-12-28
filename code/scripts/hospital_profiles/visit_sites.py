"""Audit heterogeneity in the 2024 visit forecasts. Private files stay on the scoring host."""

import argparse

import numpy as np
import pandas as pd
from visit_forecasts import (
    ACUTE,
    ATTRIBUTION,
    DEST,
    MAIN,
    MODELS,
    PRIV,
    RUNS,
    daily_masks,
    score_arrays,
)

WORK = PRIV / "visit_score_audit"


def save(frame, path):
    frame = frame.copy()
    frame["attribution"] = ATTRIBUTION
    frame.to_csv(path, index=False, float_format="%.8g")


def local_signals(a, day):
    # Before model validation or testing. These are potential site descriptors,
    # never used as inputs to either of the models.
    x = np.expm1(a["visits"].astype(float))
    y = a["y"].reshape(len(day), 48, -1).sum(axis=1)
    keep = (day >= "2024-04-01") & (day < "2024-09-30") & ~a["holiday"][::48].astype(bool)
    data = []
    for j in range(len(x[0])):
        f = pd.DataFrame({"y": y[:, j], "x": x[:, j]}, index=day)
        f = f.loc[keep].dropna()
        wk = f.index.weekday < 5
        rec = {"observed_days": len(f)}
        for k in ["x", "y"]:
            rec["weekend_drop_" + k] = 100 * (1 - f.loc[~wk, k].mean() / f.loc[wk, k].mean())
        for lag in (0, 1, 2, 7):
            z = f.y.to_frame()
            z["x"] = f.x.reindex(
                f.index.to_numpy(dtype="datetime64[ns]") - np.timedelta64(lag, "D")
            ).to_numpy()
            z = z.dropna()
            e = z - z.groupby([z.index.month, z.index.weekday]).transform("mean")
            rec[f"r_lag{lag}"] = e.x.corr(e.y) if len(z) >= 40 else np.nan
        data.append(rec)
    return pd.DataFrame(data)


def audit(a):
    WORK.mkdir(exist_ok=True, mode=0o700)
    origins, tar, valid, scores = score_arrays(a, [0])
    issue = origins // 48
    assert (origins % 48 == 33).all()
    assert len(origins) == 61 and valid.sum() == 582157
    # Collapse within each issue date, target date and site only. Keep the
    # counts, paired sums and target date for exact reaggregation and omissions.
    ii, tt = np.unique(
        np.column_stack([np.nonzero(valid.any(2))[0], tar[valid.any(2)] // 48]), axis=0
    ).T
    sizes = []
    sums = []
    for i, t in zip(ii, tt, strict=True):
        select = tar[i] // 48 == t
        sizes.append(valid[i, select].sum(0))
        sums.append(np.stack([scores[key][i, select].sum(0) for key in RUNS]))
    np.savez_compressed(WORK / "scores.npz", n=sizes, sums=sums, i=issue[ii], t=tt)
    print("Verified 103-quantile scores", len(ii), flush=True)


def analyse(a, r):
    days = pd.to_datetime(a["wall"][::48])
    sid = np.array(
        [f"V{x:02d}" for x in np.random.default_rng(20261222).permutation(np.arange(1, 32))]
    )
    save(pd.DataFrame({"code": sid, "site": r.site}), WORK / "key.csv")
    acute = r.site_use_type.isin(ACUTE).to_numpy()
    mental = r.site_use_type.str.startswith("Mental Health").to_numpy()
    service = np.where(acute, "acute", np.where(r.inpatient, "other_inpatient", "other_clinical"))
    assert not (mental & (service != "other_inpatient")).any()
    trust = a["trust"]
    np.testing.assert_array_equal(
        pd.factorize(r.organisation_name.str.strip(), sort=True)[0], trust
    )
    features = local_signals(a, days)
    area = a["area"]
    sel = {
        "all": np.ones(len(r), bool),
        **{s: service == s for s in np.unique(service)},
        "mental_health": mental,
        "reported_chp": (r.chp_units > 0).to_numpy(),
        "reported_no_chp": (r.chp_units == 0).to_numpy(),
        "reported_heat_pump": (r.heat_pumps > 0).to_numpy(),
        "reported_no_heat_pump": (r.heat_pumps == 0).to_numpy(),
        "larger_area": area >= np.nanmedian(area),
        "smaller_area": area < np.nanmedian(area),
        "linked23": r.site.isin(pd.read_csv(MAIN / "roster.csv").site).to_numpy(),
    }
    for k in ("weekend_drop_x", "weekend_drop_y", "r_lag0", "r_lag2", "r_lag7"):
        v = features[k].to_numpy()
        sel["above_" + k] = v > np.nanmedian(v)
        sel["below_" + k] = v <= np.nanmedian(v)
    with np.load(WORK / "scores.npz") as f:
        n, sums, i, t = [f[k] for k in ("n", "sums", "i", "t")]
    assert n.sum() == 582157 and sums.shape == (len(i), 6, 31)
    realized = daily_masks(a, r)
    masks = {k: v[t] for k, v in realized.items()}
    assert (days[t].year == 2024).all()
    mon = days[t].month.to_numpy()
    origmon = days[i].month.to_numpy()
    # Yesterday's count was known at each 16:30 issue. Compare to the same
    # weekday a week earlier and to the preceding four matching weekdays.
    visits = a["visits"]
    gap = visits[i - 1] - visits[i - 8]
    anomaly = visits[i - 1] - np.median(
        np.stack([visits[i - 1 - 7 * d] for d in range(1, 5)]), axis=0
    )
    assert np.isfinite(gap + anomaly).all()
    masks.update(
        prior_rise=gap >= np.log(1.25),
        prior_fall=gap <= np.log(0.75),
        prior_above_four=anomaly >= np.log(1.25),
        prior_below_four=anomaly <= np.log(0.75),
    )
    for k in ["rain_10mm", "snow_1mm", "minimum_below_zero", "cold"]:
        v = realized[k]
        for lag in (1, 2, 3):
            masks[f"{k}_lag{lag}"] = v[t - lag]
    masks.update(
        frost_wet=masks["minimum_below_zero"] & ~masks["dry"],
        frost_dry=masks["minimum_below_zero"] & masks["dry"],
        rain_busy=masks["rain_10mm"] & masks["high_visits"],
        rain_other=masks["rain_10mm"] & ~masks["high_visits"],
    )

    # All issues are after the autumn clock change. Four temperature
    # snapshots and four six-hour total precipitation bins from the original
    # 00 UTC control run, days 1--6 fully within each 16:30 forecast.
    run_ix = (a["utc"][i * 48 + 33] - a["wall"][0]) // 1800000000000
    np.testing.assert_array_equal(run_ix, 48 * i + 33)
    np.testing.assert_array_equal((run_ix - 16) // 48, i)
    start = (t - i) * 4

    def slots(wx, k, offset=0):
        zz = wx[k][
            i[:, None, None],
            np.arange(31)[None, :, None],
            start[:, None, None] + np.arange(4) + offset,
        ]
        assert np.isfinite(zz).all()
        return zz

    scope = np.broadcast_to(((t > i) & (t - i <= 6))[:, None], n.shape)
    with np.load(PRIV / "visit_weather.npz") as wx:
        temp = slots(wx, "temp")
        pre = slots(wx, "rain", 1).sum(2)
        fro = temp.min(2) < 0
        masks.update(
            issued_freeze=fro,
            issued_cold=temp.mean(2) <= 5,
            issued_precip10=pre >= 10,
            issued_wet_freeze=fro & (pre >= 1),
            issued_wind6=slots(wx, "wind").mean(2) >= 6,
            issued_humid90=slots(wx, "humidity").mean(2) >= 0.9,
            issued_solar1=slots(wx, "sun", 1).sum(2) * 0.006 < 1,
            issued_mean_freeze=slots(wx, "temp_mean").min(2) < 0,
            issued_mean_precip10=slots(wx, "rain_mean", 1).sum(2) >= 10,
            issued_freeze_fall=fro & masks["prior_fall"],
            issued_freeze_rise=fro & masks["prior_rise"],
            issued_precip10_fall=(pre >= 10) & masks["prior_fall"],
            issued_precip10_rise=(pre >= 10) & masks["prior_rise"],
            issued_check_actual=realized["minimum_below_zero"][t],
        )
    first_spell = ((days[t] >= "2024-11-18") & (days[t] <= "2024-11-21"))[:, None]
    masks["exclude_spell_freeze"] = masks["minimum_below_zero"]
    masks["exclude_spell_issued"] = fro
    masks["exclude_spell_snow"] = masks["snow_1mm"]

    def avg(sel):
        sums_sel = np.einsum("ibs,is->bs", sums, sel)
        num = (sel * n).sum(0)
        return sums_sel / np.where(num > 0, num, np.nan)

    def delta(m):
        return m[[1, 4]] - m[[0, 3]]

    allmask = np.ones_like(n, dtype=bool)
    week = avg(allmask)
    diff = delta(week)
    nov = delta(avg(allmask & (mon == 11)[:, None]))
    dec = delta(avg(allmask & (mon == 12)[:, None]))
    fresh = delta(avg(allmask & (origmon == 12)[:, None]))
    ok = np.isfinite(fresh[0] + nov[0] + dec[0])
    xmas = ((days[t] >= "2024-12-24") & (days[t] <= "2024-12-26"))[:, None]
    nox = avg(allmask & ~xmas)
    noxmas = avg(allmask & ~((days[t] >= "2024-12-24") & (days[t] <= "2024-12-31"))[:, None])
    nov0 = avg(allmask & (mon == 11)[:, None])[[0, 3]]
    dec0 = avg(allmask & (mon == 12)[:, None])[[0, 3]]
    strict = (nov / nov0 <= -0.01) & (dec / dec0 <= -0.01)
    assert np.isfinite(nov0).all()
    assert (days[t[origmon == 12]].month == 12).all()
    # Same validation of both models against Supplementary Table 14.
    check = pd.read_csv(DEST / "forecast_comparisons.csv")
    for g, model in enumerate(MODELS):
        cx = (
            check[check.model == model]
            .query(
                'category=="all" and selection=="week" and refresh_minutes==1440 and run in ["visits","cpu_visits"]'
            )
            .iloc[0]
        )
        np.testing.assert_allclose(
            [week[g * 3].mean(), diff[g].mean()], [cx.reference, cx.difference_pp], atol=1e-6
        )
    blocks = (i - i.min()) // 14
    omit = np.array([delta(avg(allmask & (blocks != b)[:, None])) for b in np.unique(blocks)])
    wins = np.array([delta(avg(allmask & (blocks == b)[:, None])) for b in np.unique(blocks)])
    rr = []
    ss = []
    main = []
    cross = []
    bg = []
    linked = []
    for g, model in enumerate(MODELS):
        f = pd.DataFrame(
            dict(
                code=sid,
                service=service,
                model=model,
                reference=week[3 * g],
                with_visits=week[3 * g + 1],
                week=diff[g],
                relative=100 * diff[g] / week[3 * g],
                stale=week[3 * g + 2] - week[3 * g],
                nov=nov[g],
                dec=dec[g],
                dec_disjoint=fresh[g],
                nov_rel=100 * nov[g] / nov0[g],
                dec_rel=100 * dec[g] / dec0[g],
                no_dec24_26=delta(nox)[g],
                rel_no_dec24_26=100 * delta(nox)[g] / nox[3 * g],
                rel_no_dec24_31=100 * delta(noxmas)[g] / noxmas[3 * g],
                nov_cases=n[mon == 11].sum(0),
                dec_cases=n[mon == 12].sum(0),
                wins=(wins[:, g] < 0).sum(axis=0),
                blocks=np.isfinite(wins[:, g]).sum(axis=0),
                min_omit=omit[:, g].min(0),
                max_omit=omit[:, g].max(0),
            )
        )
        main.append(f)
        for k in features.columns[1:]:
            v = features[k].to_numpy()
            if k.startswith("weekend"):
                v = np.where(features.observed_days >= 40, v, np.nan)
            linked.append(
                dict(
                    model=model,
                    feature=k,
                    sites=np.isfinite(v).sum(),
                    rank_r=pd.Series(v).corr(pd.Series(diff[g]), method="spearman"),
                )
            )
        for typ, s in sel.items():
            b = s & ok
            base = week[3 * g, s].mean()
            d = diff[g, s]
            gain = diff[g] / week[3 * g]

            def trust_range(d, s):
                vals = [d[s & (trust != j)].mean() for j in np.unique(trust[s])]
                return min(vals), max(vals)

            lo, hi = trust_range(diff[g], s)
            first = b & (nov[g] < 0)
            ctrl = b & ~first
            rr.append(
                dict(
                    service=typ,
                    model=model,
                    sites=s.sum(),
                    trusts=len(np.unique(trust[s])),
                    reference=base,
                    with_visits=base + d.mean(),
                    change=d.mean(),
                    median=np.median(d),
                    improved=(d < 0).sum(),
                    improved_both_models=(diff[:, s] < 0).all(0).sum(),
                    rel_1pct=(gain[s] <= -0.01).sum(),
                    rel_worse_1pct=(gain[s] >= 0.01).sum(),
                    stable_omit=(omit[:, g, s].max(0) < 0).sum(),
                    all_blocks=(wins[:, g, s] < 0).all(0).sum(),
                    paired_sites=b.sum(),
                    both_months_1pct=strict[g, b].sum(),
                    no_dec24_26=delta(nox)[g, s].mean(),
                    no_dec24_31=delta(noxmas)[g, s].mean(),
                    nov_mean=nov[g, b].mean(),
                    dec_mean=dec[g, b].mean(),
                    better_nov=first.sum(),
                    better_dec=(dec[g, b] < 0).sum(),
                    both_months=(dec[g, first] < 0).sum(),
                    stable_1pct=((nov[g, b] < 0) & (dec[g, b] < 0) & (gain[b] <= -0.01)).sum(),
                    disjoint_dec=fresh[g, b].mean(),
                    both_disjoint=(fresh[g, first] < 0).sum(),
                    disjoint_after_gain=fresh[g, first].mean() if first.sum() >= 4 else np.nan,
                    disjoint_after_loss=fresh[g, ctrl].mean() if ctrl.sum() >= 4 else np.nan,
                    min_omit_trust=lo,
                    max_omit_trust=hi,
                    stale=(week[g * 3 + 2, s] - week[g * 3, s]).mean(),
                )
            )
    periods = []
    for label, mask in masks.items():
        support = (
            scope if label.startswith("issued_") or label == "exclude_spell_issued" else allmask
        )
        if label.startswith("exclude_spell_"):
            support = support & ~first_spell
        off = avg(support & ~mask)
        mask = support & mask
        on = avg(mask)
        if label in [
            "issued_freeze",
            "issued_mean_freeze",
            "issued_precip10",
            "minimum_below_zero",
            "rain_10mm",
            "snow_1mm",
        ]:
            for name, take in {
                "nov": mon == 11,
                "dec": mon == 12,
                "first_spell": first_spell[:, 0],
                "other": ~first_spell[:, 0],
                "days1_2": (t - i <= 2) & (t > i),
                "days3_4": (t - i >= 3) & (t - i <= 4),
                "days5_6": (t - i >= 5) & (t - i <= 6),
            }.items():
                m = mask & take[:, None]
                use = avg(m)
                rest = avg(support & ~mask & take[:, None])
                d = delta(use)
                for typ in ("all", "acute", "other_clinical", "other_inpatient", "mental_health"):
                    v = sel[typ] & np.isfinite(d[0] + rest[0])
                    if v.sum() < 4:
                        continue
                    dd = np.unique(t[(m[:, v] & (n[:, v] > 0)).any(1)])
                    for g, model in enumerate(MODELS):
                        periods.append(
                            dict(
                                service=typ,
                                model=model,
                                condition=label,
                                period=name,
                                sites=v.sum(),
                                trusts=len(np.unique(trust[v])),
                                dates=len(dd),
                                cases=(n[:, v] * m[:, v]).sum(),
                                improved=(d[g, v] < 0).sum(),
                                on=d[g, v].mean(),
                                off=delta(rest)[g, v].mean(),
                                stale=(use[3 * g + 2, v] - use[3 * g, v]).mean(),
                            )
                        )
        yes = delta(on)
        no = delta(off)
        counts = np.array([((n > 0) & mask & (t[:, None] == j)).any(0) for j in np.unique(t)])
        for g, model in enumerate(MODELS):
            ss.append(
                pd.DataFrame(
                    dict(
                        model=model,
                        code=sid,
                        condition=label,
                        days=counts.sum(0),
                        on=yes[g],
                        off=no[g],
                        gap=yes[g] - no[g],
                    )
                )
            )
        for typ in (
            "all",
            "acute",
            "other_inpatient",
            "other_clinical",
            "mental_health",
            "reported_chp",
            "reported_no_chp",
        ):
            v = sel[typ] & np.isfinite(yes[0] + no[0])
            if v.sum() < 4:
                continue
            u = (mask[:, v] & (n[:, v] > 0)).any(1)
            dates = np.unique(t[u])
            # Drop each event date, using the original set of sites only when all still have event scores.
            jack = []
            if len(dates) <= 24:
                for date in dates:
                    val = delta(avg(mask & (t != date)[:, None]))[:, v]
                    if np.isfinite(val).all():
                        jack.append(val.mean(1))
            for g, model in enumerate(MODELS):
                gap0 = yes[g] - no[g]
                d = yes[g, v]
                control = no[g, v]
                jt = [val[g] for val in jack]
                use3 = v & (counts.sum(0) >= 3)
                cross.append(
                    dict(
                        service=typ,
                        condition=label,
                        model=model,
                        sites=v.sum(),
                        trusts=len(np.unique(trust[v])),
                        dates=len(dates),
                        cases=(n[:, v] * mask[:, v]).sum(),
                        scope_cases=(n[:, v] * support[:, v]).sum(),
                        december_site_days=counts[days[np.unique(t)].month == 12][:, v].sum(),
                        nov_dates=(days[dates].month == 11).sum(),
                        dec_dates=(days[dates].month == 12).sum(),
                        site_days=counts[:, v].sum(),
                        median_days=np.median(counts[:, v].sum(0)),
                        reference=on[3 * g, v].mean(),
                        on=d.mean(),
                        off=control.mean(),
                        gap=d.mean() - control.mean(),
                        median_gap=np.median(gap0[v]),
                        improved=(d < 0).sum(),
                        improved_off=(control < 0).sum(),
                        stronger_on=(gap0[v] < 0).sum(),
                        both_models=(yes[:, v] < 0).all(0).sum(),
                        stale=(on[g * 3 + 2, v] - on[g * 3, v]).mean(),
                        sites_min3=use3.sum(),
                        on_min3=yes[g, use3].mean() if use3.sum() >= 4 else np.nan,
                        omitted_dates=len(jt),
                        min_omit=min(jt) if jt else np.nan,
                        max_omit=max(jt) if jt else np.nan,
                    )
                )
        if label in ["minimum_below_zero", "rain_10mm", "snow_1mm", "cold"]:
            for date in np.unique(t[(mask & (n > 0)).any(1)]):
                val = delta(avg(mask & (t == date)[:, None]))
                for g, model in enumerate(MODELS):
                    if np.isfinite(val[g]).sum() >= 4:
                        bg.append(
                            dict(
                                model=model,
                                condition=label,
                                date=days[date].date(),
                                sites=np.isfinite(val[g]).sum(),
                                improved=(val[g] < 0).sum(),
                                mean=np.nanmean(val[g]),
                            )
                        )
    site = pd.concat(main).sort_values(["code", "model"])
    assert len(site) == 62
    save(site, WORK / "sites.csv")
    save(pd.concat(ss), WORK / "conditions.csv")
    save(pd.DataFrame(rr), DEST / "repeatability.csv")
    save(pd.DataFrame(cross), DEST / "condition_contrasts.csv")
    save(pd.DataFrame(periods), DEST / "weather_periods.csv")
    save(pd.DataFrame(bg), DEST / "event_dates.csv")
    save(pd.DataFrame(linked), DEST / "prior_signals.csv")
    print(
        "Sites contributing in both periods",
        ok.sum(),
        "min pretest days",
        features.observed_days.min(),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--score", action="store_true", help="Recompute from the host score cache")
    opt = cli.parse_args()
    with np.load(PRIV / "visit.npz") as archive:
        a = dict(archive)
    roster = pd.read_csv(MAIN.parent / "hospital_forecast/mobility/roster.csv")
    if opt.score:
        audit(a)
    analyse(a, roster)
