"""Stratified sampling, scaled TreeSHAP estimates and independent numerical checks."""

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from common import MEDIAN, OUT, WIS_INDEX
from score import Panel
from trees import TEMP

SEED, DRAW = 413, 4
GROUPS = {
    "Clock and weekday": ["lead_halfhours", "clock_sin", "clock_cos", "weekday_sin", "weekday_cos"],
    "Holiday indicators": ["holiday", "day_before_holiday", "day_after_holiday"],
    "Earlier holiday imports": ["holiday_profile"],
    "Temperature": TEMP,
}
STRATA = ["site", "day_type", "weather", "band"]


def sample(test, a, roster, X, names):
    """SRS without replacement in each non-empty site x day x temperature x six-hour stratum."""
    panel = Panel(test, a, roster)
    assert (panel.mask.sum(), (panel.mask.sum(1) > 0).sum(), len(panel.sites)) == (
        1199016,
        25206,
        77,
    )
    day = pd.DatetimeIndex(a["day"][::48])
    ref = (day >= "2023-06-01") & (day < "2025-06-01") & ~a["clock_change"][::48].astype(bool)
    assert ref.sum() == 727
    with np.load(OUT / "inputs" / "temperature_test_d01.npz") as f:
        assert np.array_equal(f["day"], test.day) and np.array_equal(f["j"], test.j)
        path = f["past"].reshape(-1, 48, len(roster)).mean(1, dtype=float)
        assert np.isfinite(path).all()
        lo, hi = np.quantile(path[ref], [0.1, 0.9], axis=0)
        temp = path[test["first"].to_numpy() // 48, test.j.to_numpy()]
        np.testing.assert_allclose(X[::48, names.index("temp_day_mean")], temp, atol=2e-5)
    weather = np.select([temp < lo[test.j], temp > hi[test.j]], ["Cold", "Hot"], default="Middle")
    kind = np.select(
        [test.holiday, test.weekday.ge(5)], ["Bank holiday", "Weekend"], default="Ordinary weekday"
    )
    population = pd.DataFrame(
        {
            "site": panel.site,
            "day_type": pd.Categorical(kind[panel.case]),
            "weather": pd.Categorical(weather[panel.case]),
            "band": panel.slotpos // 12,
            "slot": panel.case * 48 + panel.slotpos,
            "day": panel.day,
            "scale": panel.scale,
        }
    )
    groups = population.groupby(STRATA, observed=True, sort=True)
    rng = np.random.default_rng(SEED)
    selections = []
    for h, idx in enumerate(groups.indices.values()):
        n = len(idx)
        k = min(DRAW, n)
        chosen = population.iloc[rng.choice(idx, size=k, replace=False)]
        selections.append(chosen.assign(stratum=h, N=n, k=k))
    s = pd.concat(selections, ignore_index=True)
    assert not s.slot.duplicated().any()
    assert np.isclose((s.N / s.k).sum(), len(population))
    assert s.site.nunique() == len(roster) == 77
    return population, s


def groups_and_features(names):
    features = {key: key for key in names}
    used = sum(GROUPS.values(), [])
    assert len(used) == len(set(used)) and set(used) <= set(features)
    meter = [name for name in names if name not in used]
    groups = {"Meter history": meter, **GROUPS}
    assert [len(g) for g in groups.values()] == [20, 5, 3, 1, 8]
    combined = {
        "Calendar": groups["Clock and weekday"] + groups["Holiday indicators"],
        "Holiday indicators and earlier holiday imports": groups["Holiday indicators"]
        + groups["Earlier holiday imports"],
    }
    return groups, combined


def estimate(s, values):
    """Equal-site estimate, standard error from the stratified draw only."""
    # The summary subsets retain entire strata. A row represents N/k scored slots of its site.
    sample_w = s.N / s.k
    site_n = sample_w.groupby(s.site).transform("sum")
    site_count = s.site.nunique()
    est = (sample_w / site_n / site_count).to_numpy() @ values
    # Finite-population correction for independent simple random sampling per stratum.
    # A singleton stratum is a census and contributes zero sampling variance.
    stat = pd.DataFrame(values).groupby(s.stratum.to_numpy(), sort=False).var(ddof=1).fillna(0)
    weight = (s.N / site_n / site_count) ** 2 * (1 - s.k / s.N) / s.k
    w = weight.groupby(s.stratum, sort=False).first()
    assert w.index.equals(stat.index)
    se = np.sqrt(np.maximum(0, w.to_numpy() @ stat.to_numpy()))
    return est, se


def tables(population, sample_rows, values, names, dest):
    contrib, base_kwh = values[:, :-1], values[:, -1]
    groups, combined = groups_and_features(names)
    all_specs = {**groups, **combined, **{n: [n] for n in names}}
    members = {n: g for g, cols in groups.items() for n in cols}
    phi = np.column_stack(
        [contrib[:, [names.index(n) for n in cols]].sum(axis=1) for cols in all_specs.values()]
    )
    np.testing.assert_allclose(phi[:, : len(groups)].sum(axis=1), contrib.sum(axis=1), atol=1e-10)
    scaled = 100 * phi / sample_rows.scale.to_numpy()[:, None]
    reference = 100 * base_kwh / sample_rows.scale.to_numpy()
    tables = {"groups": [], "features": [], "combined": []}
    components = []
    subsets = [
        (None, "All"),
        ("day_type", "Ordinary weekday"),
        ("day_type", "Weekend"),
        ("day_type", "Bank holiday"),
        ("weather", "Cold"),
        ("weather", "Middle"),
        ("weather", "Hot"),
    ]
    for attr, label in subsets:
        take = (
            np.ones(len(sample_rows), bool)
            if attr is None
            else sample_rows[attr].eq(label).to_numpy()
        )
        s = sample_rows[take]
        pop = population if attr is None else population[population[attr].eq(label)]
        assert s.site.nunique() == pop.site.nunique()
        assert np.isclose((s.N / s.k).sum(), len(pop))
        base = dict(
            subset=label,
            sites=s.site.nunique(),
            dates=pop.day.nunique(),
            site_days=(pop.slot // 48).nunique(),
            slots=len(pop),
            sample_slots=len(s),
        )
        val, sigma = estimate(s, np.column_stack([scaled[take], np.abs(scaled[take])]))
        signed, absolute = np.split(val, 2)
        err_signed, err_absolute = np.split(sigma, 2)
        fitted = reference[take] + scaled[take, : len(groups)].sum(axis=1)
        (baseline, median), _ = estimate(s, np.column_stack([reference[take], fitted]))
        np.testing.assert_allclose(baseline + signed[: len(groups)].sum(), median, atol=1e-10)
        components.append(
            dict(
                **base,
                baseline_pct=baseline,
                median_model_pct=median,
                **dict(zip(groups, signed[: len(groups)], strict=True)),
            )
        )
        for i, (name, cols) in enumerate(all_specs.items()):
            key = "groups" if name in groups else "combined" if name in combined else "features"
            extra = dict(group=members[name]) if key == "features" else dict(features=len(cols))
            tables[key].append(
                dict(
                    **base,
                    name=name,
                    **extra,
                    mean_abs_pct=absolute[i],
                    sample_se_abs_pct=err_absolute[i],
                    mean_signed_pct=signed[i],
                    sample_se_signed_pct=err_signed[i],
                )
            )
    pd.DataFrame(components).to_csv(dest / "decomposition.csv", index=False, float_format="%.10g")
    for key, rows in tables.items():
        tab = pd.DataFrame(rows)
        tab.to_csv(dest / (key + ".csv"), index=False, float_format="%.10g")
        if key == "groups":
            print(
                tab[["subset", "name", "mean_abs_pct", "mean_signed_pct"]]
                .round(3)
                .to_string(index=False),
                flush=True,
            )


def explain_and_check(model, X, L, test, a, roster, record, threads, names, dest):
    """Check all forecast rows against the seven archived knots, explain sampled raw medians."""
    population, s = sample(test, a, roster, X, names)
    print("TreeSHAP sample", len(s), "in", s.stratum.nunique(), "strata", flush=True)
    best = int(model.best_iteration)
    pred = model.predict(X, num_iteration=best, num_threads=threads)
    kwh = pred * np.repeat(L, 48)
    clipped = np.maximum(0, kwh).astype("float32")
    archived = np.load(OUT / "forecasts/d01/lgb_long_temp.npy", mmap_mode="r")
    assert archived.shape == (len(test), 48, 13)
    q = archived.reshape(-1, 13)
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()
    same = clipped == q[:, MEDIAN]
    any_knot = (clipped[:, None] == q[:, WIS_INDEX]).any(axis=1)
    gain_ref = np.array([record["gain"][n] for n in names])
    gain = model.feature_importance(importance_type="gain", iteration=best)
    check = {
        "lightgbm": lgb.__version__,
        "seed_sampling": SEED,
        "max_per_stratum": DRAW,
        "best_iteration": best,
        "original_best_iteration": record["best_iteration"],
        "validation_pinball": float(model.best_score["validation"]["quantile"]),
        "original_validation_pinball": record["validation_pinball_level_units"],
        "max_abs_gain_error": float(np.max(np.abs(gain - gain_ref))),
        "test_slots": len(kwh),
        "scored_slots": len(population),
        "sample_slots": len(s),
        "strata": int(s.stratum.nunique()),
        "test_slots_clipped": int((kwh < 0).sum()),
        "clipped_raw_median_matches_archived_median": int(same.sum()),
        "clipped_raw_median_matches_any_archived_fitted_quantile": int(any_knot.sum()),
        "scored_median_disagreements": int((~same[population.slot]).sum()),
        "sample_median_disagreements": int((~same[s.slot]).sum()),
        "mean_absolute_median_discrepancy_kwh": float(np.abs(clipped - q[:, MEDIAN]).mean()),
        "max_absolute_median_discrepancy_kwh": float(np.abs(clipped - q[:, MEDIAN]).max()),
    }
    print(json.dumps(check, indent=2), flush=True)
    check["archive_reproduced"] = bool(
        abs(check["validation_pinball"] - check["original_validation_pinball"]) < 1e-10
        and np.allclose(gain, gain_ref, rtol=1e-9, atol=1e-8)
        and best == record["best_iteration"]
        and any_knot.all()
    )
    # Restrict native TreeSHAP to sampled scored observations. Feature contributions
    # refer to the unmodified fitted median, before clipping and quantile sorting.
    chunks = []
    idx = s.slot.to_numpy()
    t0 = time.monotonic()
    for start in range(0, len(s), 1000):
        batch = idx[start : start + 1000]
        chunks.append(
            model.predict(X[batch], pred_contrib=True, num_iteration=best, num_threads=threads)
        )
        print(
            "Explained",
            start + len(batch),
            "slots in",
            round(time.monotonic() - t0, 1),
            "s",
            flush=True,
        )
    raw = np.vstack(chunks)
    assert raw.shape == (len(s), len(names) + 1) and np.isfinite(raw).all()
    level = L[idx // 48]
    values = raw * level[:, None]
    error = values.sum(axis=1) - kwh[idx]
    check.update(
        {
            "expected_value_level_units": float(raw[0, -1]),
            "max_baseline_variation_level_units": float(np.ptp(raw[:, -1])),
            "max_abs_additivity_residual_kwh": float(np.abs(error).max()),
            "max_abs_additivity_residual_level_units": float(
                np.abs(raw.sum(axis=1) - pred[idx]).max()
            ),
        }
    )
    np.testing.assert_allclose(raw[:, -1], raw[0, -1], atol=1e-10, rtol=0)
    np.testing.assert_allclose(values.sum(axis=1), kwh[idx], atol=1e-8, rtol=1e-10)
    tables(population, s, values, names, dest)
    (dest / "checks.json").write_text(json.dumps(check, indent=2) + "\n")
    assert check["archive_reproduced"], "Treat all estimates as a separate fit. See checks.json."
