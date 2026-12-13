"""Measure the information in a new temperature forecast beyond recent weather and load.

Each split is chronological. All temperature summaries (including the seven previous
target days) come from earlier, issue-specific archived control forecasts.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "code/scripts/hospital_forecast"))
from design import positions  # noqa: E402
from engineered_calibration import inputs, site_scales, train_history  # noqa: E402
from engineered_scores import SitePanel  # noqa: E402
from engineered_weather_ecc import control, ridge  # noqa: E402
from horizon_design import TZ, path_for  # noqa: E402
from horizon_weather import temperature  # noqa: E402
from uncertainty import crps  # noqa: E402


def weather_days(hist, test, a, lead):
    """Apply the same issue convention and local-day length to each lagged forecast."""
    local = pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert(TZ)
    clock = pd.DataFrame(
        {"first": np.arange(len(local)), "day": local.tz_localize(None).normalize()}
    )
    all_keys = pd.concat([hist[["day", "site"]], test[["day", "site"]]]).drop_duplicates()
    keys = pd.concat(
        [
            all_keys.assign(
                day=all_keys.day.to_numpy(dtype="datetime64[ns]") - np.timedelta64(i, "D")
            )
            for i in range(8)
        ]
    )
    keys = keys.drop_duplicates().reset_index(drop=True)
    lengths = (
        clock.groupby("day")["first"]
        .agg(["min", "count"])
        .rename(columns={"min": "first", "count": "n"})
    )
    keys = keys.join(lengths, on="day")
    t = temperature(keys, a, lead)
    _, valid = positions(keys)
    assert np.isfinite(t[valid]).all()
    measures = {
        "temperature": t,
        "heating": np.maximum(15.5 - t, 0),
        "cooling": np.maximum(t - 18, 0),
    }
    stats = pd.DataFrame(
        {
            name: np.where(valid, x, 0).sum(axis=1) / valid.sum(axis=1)
            for name, x in measures.items()
        },
        index=pd.MultiIndex.from_frame(keys[["day", "site"]]),
    )

    def align(frame):
        today = stats.reindex(pd.MultiIndex.from_frame(frame[["day", "site"]])).to_numpy()
        recent = np.mean(
            [
                stats.reindex(
                    pd.MultiIndex.from_arrays(
                        [
                            frame.day.to_numpy(dtype="datetime64[ns]") - np.timedelta64(i, "D"),
                            frame.site,
                        ]
                    )
                ).to_numpy()
                for i in range(1, 8)
            ],
            axis=0,
        )
        return today, recent

    return align(hist), align(test)


def regress(keys, hist, design, scale):
    js = keys.j.to_numpy()
    y = (hist["y"] - hist["q"][:, :, 6]) / scale[js, None]
    valid = np.isfinite(y)
    assert np.isfinite(design[valid]).all()
    pooled = ridge(design[valid], y[valid], np.zeros(design.shape[-1]))
    coefs = np.tile(pooled, (len(scale), 1))
    for j in np.unique(js):
        group = js == j
        selected = valid[group]
        days = selected.any(axis=1).sum()
        if days < 8:
            continue
        site = ridge(design[group][selected], y[group][selected], pooled)
        coefs[j] = pooled + days / (14 + days) * (site - pooled)
    return coefs


def design_matrix(control_inputs, wx, stage):
    today, recent = wx
    features = [control_inputs]
    if stage >= 1:
        features.append(np.broadcast_to((recent[:, None, 1:] / 5), (*control_inputs.shape[:2], 2)))
    if stage == 2:
        delta = (today[:, 1:] - recent[:, 1:]) / 5
        features.append(np.broadcast_to(delta[:, None, :], (*control_inputs.shape[:2], 2)))
    return np.concatenate(features, axis=2)


def date_weighted(loss, site, day, scale, take):
    """Equal date, equal site within date, % of fixed historical site mean import."""
    cells = pd.DataFrame(
        {"date": day[take], "site": site[take], "loss": 100 * loss[take] / scale[site[take]]}
    )
    pairs = cells.groupby(["date", "site"]).loss.mean().groupby("date").mean()
    groups = (pairs.index - pd.Timestamp(day.min())).days // 14
    blocks = pairs.groupby(groups).agg(["sum", "count"])
    weights = np.random.default_rng(413).multinomial(
        len(blocks), np.full(len(blocks), 1 / len(blocks)), size=999
    )
    q = np.quantile((weights @ blocks["sum"]) / (weights @ blocks["count"]), [0.025, 0.975])
    return {
        "date_equal_delta_training_normalised_crps": pairs.mean(),
        "date_equal_lo": q[0],
        "date_equal_hi": q[1],
    }


def compare(loss, med, y, site, day, take):
    """Ratio-of-sums within site, equal site weight, fully paired temporal bootstrap."""
    if not take.any():
        return {}
    s, d, obs = site[take], day[take], y[take]
    _, s = np.unique(s, return_inverse=True)
    _, block = np.unique(
        (d - day.min()).astype("timedelta64[D]").astype(int) // 14, return_inverse=True
    )
    nb, ns = block.max() + 1, s.max() + 1

    def collect(v):
        return np.bincount(block * ns + s, weights=v, minlength=nb * ns).reshape(nb, ns)

    den = collect(obs)
    active = den.sum(axis=0) > 0
    draws = np.random.default_rng(413).multinomial(nb, np.full(nb, 1 / nb), size=999)
    draws = draws[(draws @ den[:, active] > 0).all(axis=1)]

    def score(metric):
        num = collect(metric[take])[:, active]
        base = den[:, active]
        return 100 * (num.sum(axis=0) / base.sum(axis=0))

    signed_site_adjustment = score(med)
    adjustment_quartiles = np.percentile(signed_site_adjustment, [25, 50, 75])
    per_site = score(loss)
    x = collect(loss[take])[:, active]
    if nb >= 4 and len(draws) >= 100:
        sampled = 100 * ((draws @ x) / (draws @ den[:, active])).mean(axis=1)
        lo, hi = np.quantile(sampled, [0.025, 0.975])
    else:
        lo, hi = np.nan, np.nan
    return {
        "rows": int(take.sum()),
        "sites": int(active.sum()),
        "dates": len(np.unique(d)),
        "blocks": nb,
        "usable_bootstraps": len(draws),
        "delta_ncrps_pp": per_site.mean(),
        "lo": lo,
        "hi": hi,
        "sites_improved": int((per_site < 0).sum()),
        "median_site_delta_ncrps": np.median(per_site),
        "delta_bias_pp": signed_site_adjustment.mean(),
        "sites_adjusted_up": (signed_site_adjustment > 0).sum(),
        "site_adjustment_p25_pct": adjustment_quartiles[0],
        "site_adjustment_median_pct": adjustment_quartiles[1],
        "site_adjustment_p75_pct": adjustment_quartiles[2],
        "halfhours_adjusted_up_pct": 100 * (med[take] > 0).mean(),
        "absolute_change_median_forecast_pct": score(np.abs(med)).mean(),
    }


def within_site_rate(values, site, denominator):
    numerator = np.bincount(site, weights=values, minlength=len(denominator))
    active = denominator > 0
    return 100 * (numerator[active] / denominator[active]).mean()


def main():
    out, a, test, candidate, keep, cutoff = train_history("main")
    hist = candidate[keep].reset_index(drop=True)
    panel = SitePanel(test, a)
    row = np.where(panel.mask)[0]
    assert (len(row), test.day.iloc[row].nunique()) == (239703, 69)
    roster = pd.read_csv(out / "roster.csv").set_index("site")
    j = test.j.to_numpy()[row]
    day = test.day.to_numpy(dtype="datetime64[D]")[row]
    plant = roster.loc[test.site, "plant"].to_numpy()[row]
    inpatient = roster.loc[test.site, "inpatient"].to_numpy()[row]
    res, profiles, interactions = [], [], []
    for lead in (1, 2):
        history_quant = np.load(path_for(out, "chronos2_load", lead, history=True), mmap_mode="r")[
            keep
        ]
        q = np.load(path_for(out, "chronos2_load", lead), mmap_mode="r")
        past = inputs(hist, history_quant, a)
        scale = site_scales(past, len(roster))
        wh, wt = weather_days(hist, test, a, lead)
        xh, xt = control(hist, a, history_quant, scale), control(test, a, q, scale)
        models = {"raw_chronos": q[panel.mask]}
        shifts = {}
        slopes = None
        for stage, name in enumerate(("chrono_control", "chrono_recent", "chrono_issued")):
            train_x, test_x = design_matrix(xh, wh, stage), design_matrix(xt, wt, stage)
            coef = regress(hist, past, train_x, scale)
            offset = np.einsum("ntf,nf->nt", test_x, coef[test.j.to_numpy()])[panel.mask] * scale[j]
            shifts[name] = offset
            models[name] = np.maximum(0, models["raw_chronos"] + offset[:, None])
            if stage == 2:
                slopes = 100 * coef[:, -2:] / 5
        weather_increment = shifts["chrono_issued"] - shifts["chrono_recent"]
        models["chrono_weather_increment"] = np.maximum(
            0, models["raw_chronos"] + weather_increment[:, None]
        )
        for name in ("lgb_q_weather", "lgb_q_calendar"):
            models[name] = np.load(path_for(out, name, lead), mmap_mode="r")[panel.mask]
        vals = {name: crps(panel.y, arr) for name, arr in models.items()}
        for arr in models.values():
            assert np.isfinite(arr).all() and (np.diff(arr, axis=1) >= 0).all()
        current, previous = wt
        temp = current[row, 0]
        change = temp - previous[row, 0]
        groups = {
            "All": np.ones(len(j), dtype=bool),
            "Cooling by at least 3 C": change <= -3,
            "Within 3 C": np.abs(change) < 3,
            "Warming by at least 3 C": change >= 3,
            "Warming to at most 10 C": (change >= 3) & (temp <= 10),
            "Warming to >10 and <18 C": (change >= 3) & (temp > 10) & (temp < 18),
            "Warming to at least 18 C": (change >= 3) & (temp >= 18),
            "At or below 5 C": temp <= 5,
            "From 5 to 18 C": (temp > 5) & (temp < 18),
            "At or above 18 C": temp >= 18,
            "Inpatient": inpatient,
            "Other clinical": ~inpatient,
        }
        for threshold in (2, 4):
            groups[f"Warming by at least {threshold} C"] = change >= threshold
            groups[f"Within {threshold} C"] = abs(change) < threshold
            groups[f"Cooling by at least {threshold} C"] = change <= -threshold
        groups.update({f"Plant: {s}": plant == s for s in np.unique(plant)})
        pairs = [
            ("lgb_q_weather", "lgb_q_calendar"),
            ("chrono_issued", "chrono_recent"),
            ("chrono_issued", "chrono_control"),
            ("chrono_recent", "chrono_control"),
            ("chrono_issued", "raw_chronos"),
            ("chrono_control", "raw_chronos"),
            ("chrono_weather_increment", "raw_chronos"),
        ]
        for model, ref in pairs:
            shift = models[model][:, 6] - models[ref][:, 6]
            for label, valid in groups.items():
                loss = vals[model] - vals[ref]
                values = compare(loss, shift, panel.y, j, day, valid)
                den = np.bincount(j[valid], weights=panel.y[valid], minlength=panel.ns)
                values["ref_ncrps"] = within_site_rate(vals[ref][valid], j[valid], den)
                values["model_ncrps"] = within_site_rate(vals[model][valid], j[valid], den)
                values["ref_bias_pct"] = within_site_rate(
                    models[ref][valid, 6] - panel.y[valid], j[valid], den
                )
                values["model_bias_pct"] = within_site_rate(
                    models[model][valid, 6] - panel.y[valid], j[valid], den
                )
                values["ref_coverage80"] = 100 * np.mean(
                    (models[ref][valid, 1] <= panel.y[valid])
                    & (panel.y[valid] <= models[ref][valid, 11])
                )
                values["model_coverage80"] = 100 * np.mean(
                    (models[model][valid, 1] <= panel.y[valid])
                    & (panel.y[valid] <= models[model][valid, 11])
                )
                numerator = panel.collect(np.where(valid, loss, 0))
                values["contribution_all_site_ncrps"] = panel.estimate("site_ncrps", numerator)
                sampled = 100 * (
                    (panel.draws[panel.keep] @ numerator[:, panel.active]) / panel.norms
                ).mean(axis=1)
                values["contribution_lo"], values["contribution_hi"] = np.quantile(
                    sampled, [0.025, 0.975]
                )
                values.update(date_weighted(loss, j, day, scale, valid))
                res.append(dict(lead=lead, model=model, ref=ref, group=label, **values))
            for threshold in (2, 3, 4):
                cells = {}
                site_estimates = []
                accepted = np.ones(len(panel.draws), bool)
                for regime in (f"Warming by at least {threshold} C", f"Within {threshold} C"):
                    bit = groups[regime]
                    den = panel.collect(np.where(bit, panel.y, 0))
                    num = panel.collect(np.where(bit, vals[model] - vals[ref], 0))
                    active = den.sum(axis=0) > 0
                    site_values = np.full(len(active), np.nan)
                    site_values[active] = (
                        100 * num[:, active].sum(axis=0) / den[:, active].sum(axis=0)
                    )
                    site_estimates.append(site_values)
                    cells[regime] = num[:, active], den[:, active]
                    accepted &= ((panel.draws @ den[:, active]) > 0).all(axis=1)
                estimates, bootstrap = [], []
                for num, den in cells.values():
                    estimates.append(100 * (num.sum(axis=0) / den.sum(axis=0)).mean())
                    bootstrap.append(
                        100
                        * ((panel.draws[accepted] @ num) / (panel.draws[accepted] @ den)).mean(
                            axis=1
                        )
                    )
                contrast = estimates[0] - estimates[1]
                site_difference = site_estimates[0] - site_estimates[1]
                same_site = np.isfinite(site_difference)
                trust = roster.loc[panel.names, "organisation_name"].str.strip().to_numpy()
                leave_trust = [
                    np.mean(site_difference[same_site & (trust != label)])
                    for label in np.unique(trust[same_site])
                ]
                lo, hi = (
                    np.quantile(bootstrap[0] - bootstrap[1], [0.025, 0.975])
                    if accepted.sum() >= 100
                    else (np.nan, np.nan)
                )
                interactions.append(
                    dict(
                        lead=lead,
                        model=model,
                        ref=ref,
                        threshold_c=threshold,
                        warming_minus_stable_pp=contrast,
                        common_sites=int(same_site.sum()),
                        common_site_contrast=site_difference[same_site].mean(),
                        common_site_median_contrast=np.median(site_difference[same_site]),
                        common_sites_negative=int(np.sum(site_difference[same_site] < 0)),
                        leave_one_trust_min_on_common_sites=min(leave_trust),
                        leave_one_trust_max_on_common_sites=max(leave_trust),
                        lo=lo,
                        hi=hi,
                        blocks=panel.nb,
                        usable_bootstraps=accepted.sum(),
                    )
                )
        for typ, coefficients in zip(("heating", "cooling"), slopes.T, strict=True):
            for label, where in [
                ("All", np.ones(len(slopes), bool)),
                ("Inpatient", roster.inpatient.to_numpy()),
                ("Other clinical", ~roster.inpatient.to_numpy()),
            ]:
                x = coefficients[where]
                p10, p25, p50, p75, p90 = np.percentile(x, [10, 25, 50, 75, 90])
                profiles.append(
                    dict(
                        lead=lead,
                        predictor=typ,
                        group=label,
                        sites=len(x),
                        p10=p10,
                        p25=p25,
                        median=p50,
                        p75=p75,
                        p90=p90,
                        positive=int((x > 0).sum()),
                        historical_dates=hist.day.nunique(),
                        history_last=str(hist.day.max().date()),
                        first_test_issue=str(cutoff),
                    )
                )
    pd.DataFrame(res).to_csv(HERE / "weather_contrasts.csv", index=False)
    pd.DataFrame(interactions).to_csv(HERE / "weather_interactions.csv", index=False)
    pd.DataFrame(profiles).to_csv(HERE / "weather_responses.csv", index=False)


if __name__ == "__main__":
    main()
