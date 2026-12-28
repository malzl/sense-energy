"""Engineering counterfactual on matched hospitals. Realised weather enters evaluation only."""

import sys

import numpy as np
import pandas as pd
from decisions import (
    FIX,
    ROLL,
    SEASON_ID,
    TREE,
    TYPE,
    adaptive,
    best,
    dot,
    expected_saving,
    gains,
    meta,
    paired,
    period_peak,
    summarize,
)
from study import BASE, V2, acute, cohorts, masks, native13, paths, r, readmodel, w, write

sys.path.insert(0, str(BASE / "electrification"))
import scenarios as sc


def inputs():
    # Reapply annual energy and demand screens prior to scheduling.
    screens = pd.read_csv(V2 / "sensitivity/eric_years.csv")
    matched = pd.read_csv(sc.HERE / "matched.csv")
    for year in (2024, 2025):
        e = sc.eric(year).reindex(r.site).reset_index(drop=True)
        s = screens[screens.year.str.startswith(str(year))].set_index("j")
        fy = (w.date >= f"{year}-04") & (w.date < f"{year + 1}-04")
        selected = [
            j
            for j in acute
            if sc.eligible(e.loc[j], s.loc[j], np.nanmax(w.y[fy, j]) * 2) == "included"
        ]
        ref = matched[matched.year == year]
        assert selected == [acute[int(k[1:]) - 1] for k in ref.label]
        if year == 2024:
            sites = selected
            anchor = e
            yearmask = fy
        else:
            assert sites == selected
    # The 2024/25 screen alone selects the same six. Later data are not an input.
    assert len(sites) == 6
    with np.load(V2 / "panel.npz") as z:
        realised = sc.temperatures(r.site.iloc[sites], z["utc"])
    t = {j: realised[r.site.iloc[j]].reshape(-1, 48) for j in sites}
    with np.load(V2 / "inputs/temperature_test_d01.npz") as z:
        issued = z["past"].reshape(-1, 48, 77).transpose(0, 2, 1).astype(float)
    return sites, anchor, yearmask, t, issued


def profile(
    e, fy, t, t_issue, retire=True, f=sc.F, flow=55, dispatch="flat", gas_shape=False, eff=0.85
):
    chp = e.chp_units > 0
    gas = e.gas_kwh - (e.chp_gas_input_kwh if chp else 0)
    useful = (
        (e.chp_thermal_output_kwh - e.chp_thermal_wasted_kwh - e.exported_thermal_kwh) if chp else 0
    )
    gen = (e.chp_elec_output_kwh - e.exported_elec_kwh) if chp and retire else 0
    qty = eff * gas + retire * useful
    slope = (
        pd.read_csv(sc.HERE / "gas_shape.csv").relative_slope.to_numpy()
        if gas_shape
        else np.ones(48)
    )

    def degrees(temp):
        return np.maximum(sc.B - (temp.mean(1, keepdims=True) if gas_shape else temp), 0)

    norm = (degrees(t[fy]) * slope).sum()
    assert t[fy].size == 17520
    # For heat-led CHP operation allocate the same annual production
    # according to heating degree hours plus a 3 degree baseline, capped at nameplate.
    if gen and dispatch == "heat":
        cap = e.chp_elec_kw
        lo, hi = 0, cap
        drive = degrees(t[fy]) + 3
        for _ in range(60):
            mid = (lo + hi) / 2
            if np.minimum(cap, mid * drive).sum() / 2 > gen:
                hi = mid
            else:
                lo = mid

    def transform(temp):
        h = 2 * qty * f * degrees(temp) * slope / norm
        lift = np.clip(flow - temp, 15.0, 60.0)
        cop = 6.81 - 0.121 * lift + 0.000630 * lift**2
        lost = np.full_like(temp, gen / 8760)
        if gen and dispatch == "heat":
            lost = np.minimum(cap, mid * (degrees(temp) + 3))
        return lost, h, cop

    actual = transform(t)
    forecast = transform(t_issue)
    np.testing.assert_allclose(actual[0][fy].sum() / 2, gen)
    np.testing.assert_allclose(actual[1][fy].sum() / 2, qty * f)
    target, cop = sc.heat(
        t[fy].flatten(),
        slope,
        gas,
        useful,
        retire=retire,
        f=f,
        flow=flow,
        eff=eff,
        shape="donor" if gas_shape else "hourly",
    )
    np.testing.assert_allclose(target, actual[1][fy].ravel())
    np.testing.assert_allclose(cop, actual[2][fy].ravel())
    return actual, forecast, transform


def thermal(x, h, cop):
    """Idealised direct withdrawal from a daily cyclic store, energy balanced in kWh thermal.
    Shift up to 10% of in-window imports, limited to heat-pump load. Replenish over
    the other 40 slots at a uniform thermal rate. No power limits or standing losses.
    """
    assert x.shape == h.shape == cop.shape
    shift = np.minimum(h, 0.1 * x * cop)
    assert (h / cop <= x + 1e-6).all()
    result = []
    peak = x.max(1)
    for i in range(41):
        outside = (np.arange(48) < i) | (np.arange(48) >= i + 8)
        move = shift[:, i : i + 8]
        inside = (x[:, i : i + 8] - move / cop[:, i : i + 8]).max(1)
        charge = move.sum(1, keepdims=True) / 40
        rest = (x[:, outside] + charge / cop[:, outside]).max(1)
        result.append(peak - np.maximum(inside, rest))
    return np.column_stack(result)


def replay(use_archive=False):
    sites, e, fy, t, tc = inputs()
    _, test, all_days = w.panel()
    s = all_days[all_days.j.isin(acute)]
    sub = s[s.j.isin(sites)]
    site = sub.j.to_numpy()
    day = sub.d.to_numpy()
    c3 = readmodel(w.MODELS[w.ISSUED]) if use_archive else native13(test, s)
    draws = {
        k: 2 * paths(test, sub, m)[0]
        for k, m in [("Chronos", c3), (TREE, readmodel(w.MODELS[TREE]))]
    }
    observed = 2 * w.y[day, site]
    status = cohorts(site)
    with np.load(V2 / "inputs/temperature_test_d01.npz") as z:
        np.testing.assert_allclose(tc[day, site], z["future"][sub.index, -48:])
    hot = tc[:, :, 24:36].mean(2)
    ref = (w.date >= "2023-06") & (w.date < "2025-06") & ~w.clock
    weather = masks(
        sub,
        False,
        {
            "all": np.ones(len(day), bool),
            "hot afternoon": hot[day, site] > np.quantile(hot[ref], 0.9, axis=0)[site],
        },
    )
    options = {
        "current": dict(f=0, retire=False),
        "retire only": dict(f=0),
        "boiler only": dict(retire=False),
        "joint": {},
        "joint 30%": dict(f=0.3),
        "joint 70%": dict(f=0.7),
        "joint 45C": dict(flow=45),
        "joint heat-led": dict(dispatch="heat"),
        "joint gas shape": dict(gas_shape=True),
    }
    rows = []
    comparisons = []
    maximum = []
    for name, args in options.items():
        actual = {}
        forecast = {}
        adjusted = {}
        scenario_power = {}
        profile_choices = {
            k: np.zeros((len(sub), 41))
            for k in (
                "thermal fixed",
                "thermal season",
                "thermal ensemble",
                "thermal issued",
                "thermal tree",
                "thermal analogue",
            )
        }
        corrected_power = {}
        for j in sites:
            actual[j], forecast[j], convert = profile(e.loc[j], fy, t[j], tc[:, j], **args)
            # Fixed library of past weather errors from the anchor financial year.
            # Pair 28 nearest issued profiles with demand paths via a seeded permutation.
            library = fy & ~w.clock
            history = tc[library, j]
            days = day[site == j]
            assert w.date[library].max() < w.date[days].min()
            now = tc[days, j]
            distance = ((now[:, None, :] - history[None, :, :]) ** 2).mean(-1)
            donors = distance.argsort(1, kind="stable")[:, :28]
            order = np.random.default_rng(413 + int(j)).random(donors.shape).argsort(1)
            offsets = (t[j][library] - history)[np.take_along_axis(donors, order, axis=1)]
            future = now[:, None, :] + offsets
            for store, temp in [
                (scenario_power, future),
                (corrected_power, future.mean(1, keepdims=True)),
            ]:
                a, b, c = convert(temp.reshape(-1, 48))
                if store is scenario_power and args.get("f", sc.F) > 0:
                    net = draws["Chronos"][site == j].transpose(0, 2, 1).reshape(-1, 48)
                    # Maximise expected kW reduction for an active four-hour shift.
                    values = thermal(net + a + b / c, b, c).reshape(len(days), 28, 41)
                    profile_choices["thermal ensemble"][site == j] = best(values.mean(1))
                    # Same scenarios and objective, two alternatives for the base import.
                    # Sample 28 most recent complete days of the same day type by the issue.
                    past = np.empty((len(days), 28, 48))
                    for di, d in enumerate(days):
                        available = np.flatnonzero(
                            w.valid[: d - 1, j] & (TYPE[: d - 1] == TYPE[d])
                        )[-28:]
                        assert len(available) == 28 and available.max() <= d - 2
                        past[di] = 2 * w.y[available, j]
                    tree = draws[TREE][site == j].transpose(0, 2, 1).reshape(-1, 48)
                    for rule, load in [
                        ("thermal analogue", past.reshape(-1, 48)),
                        ("thermal tree", tree),
                    ]:
                        outcome = thermal(load + a + b / c, b, c).reshape(len(days), 28, 41)
                        profile_choices[rule][site == j] = best(outcome.mean(1))
                    # Same Chronos paths and objective, one uncorrected weather trajectory.
                    l0, h0, c0 = convert(now)
                    l0, h0, c0 = [np.repeat(y, 28, axis=0) for y in (l0, h0, c0)]
                    val = thermal(net + l0 + h0 / c0, h0, c0).reshape(len(days), 28, 41)
                    profile_choices["thermal issued"][site == j] = best(val.mean(1))
                store[j] = (a + b / c).reshape(len(days), -1, 48).transpose(0, 2, 1)
            replaced, h, c = actual[j]
            adjusted[j] = 2 * w.y[:, j] + replaced + h / c
            if args.get("f", sc.F) > 0:
                prior = w.valid[:, j] & (w.date < "2025-06")
                outcomes = thermal(adjusted[j][prior], h[prior], c[prior])
                profile_choices["thermal fixed"][site == j] = best(outcomes.mean(0, keepdims=True))
                code = SEASON_ID * 3 + TYPE
                for season in np.unique(code[days]):
                    vals = outcomes[code[prior] == season]
                    assert len(vals)
                    profile_choices["thermal season"][(site == j) & (code[day] == season)] = best(
                        vals.mean(0, keepdims=True)
                    )

        def select(store):
            return [
                np.stack([store[j][k][d] for d, j in zip(day, site, strict=True)]) for k in range(3)
            ]

        lost, h, cop = select(actual)
        fl, fh, fc = select(forecast)
        x = observed + lost + h / cop
        assert np.isfinite(x).all()
        if name == "current":
            np.testing.assert_array_equal(x, observed)
        high = np.zeros(len(sub), bool)
        for j in sites:
            ref = w.valid[:, j] & (w.date < "2025-06")
            high[site == j] = x[site == j].max(1) > np.quantile(adjusted[j][ref].max(1), 0.9)
        groups = {**weather, "high peak": high}
        p = adaptive(sub, False, adjusted)
        choices = {k: w.windows(v, 4, "uniform") for k, v in p.items()}
        for k, raw in draws.items():
            adjusted_draws = raw + (fl + fh / fc)[:, :, None]
            choices[k] = w.windows(w.timing(adjusted_draws).mean(2), 4, "uniform")
            if k == "Chronos":
                for nm, store in [
                    ("weather scenarios", scenario_power),
                    ("weather corrected", corrected_power),
                ]:
                    sampled = raw.copy()
                    for j in sites:
                        sampled[site == j] += store[j]
                    choices[nm] = w.windows(w.timing(sampled).mean(2), 4, "uniform")
                # Diagnostic upper-information comparison. Never classed as a forecast.
                oracle = raw + (lost + h / cop)[:, :, None]
                choices["realised weather diagnostic"] = w.windows(
                    w.timing(oracle).mean(2), 4, "uniform"
                )
                choices["unadjusted Chronos"] = w.windows(w.timing(raw).mean(2), 4, "uniform")
                choices["forecast reduction"] = best(expected_saving(adjusted_draws))
                # Optimise ideal heat shifting on the issue-time median load.
                if args.get("f", sc.F) > 0:
                    choices["thermal median"] = best(
                        thermal(np.median(raw, axis=2) + fl + fh / fc, fh, fc)
                    )
        if args.get("f", sc.F) > 0:
            choices.update(profile_choices)
        for choice in choices.values():
            np.testing.assert_allclose(choice.sum(1), 1)
        m = gains(x)
        pk = x.max(1)
        heat_drop = thermal(x, h, cop)
        m.update(
            thermal_pct=100 * heat_drop / pk[:, None],
            thermal_kw=heat_drop,
            worse=100 * (heat_drop < -1e-7),
        )
        choices["hindsight"] = best(m["reduction"])
        if h.sum() > 0:
            choices["thermal hindsight"] = best(heat_drop)
        y = w.timing(x)
        interest = [
            "capture",
            "reduction",
            "saved_kw",
            "full",
            "thermal_pct",
            "thermal_kw",
            "worse",
        ]
        table = {
            k: np.column_stack([dot(prob, m[z]) for z in interest]) for k, prob in choices.items()
        }
        tests = period_peak(sub, x, choices)
        for g in ["acute", "generating", "no unit"]:
            incl = status[g]
            for i, k in enumerate(choices):
                vals = tests[cohorts(np.unique(site))[g], i]
                maximum.append(
                    dict(
                        scenario=name,
                        group=g,
                        rule=k,
                        n=len(vals),
                        kw=vals[:, 0].mean(),
                        pct=vals[:, 1].mean(),
                    )
                )
            for regime, take in groups.items():
                sel = take & incl
                if not sel.any():
                    continue
                head = dict(scenario=name, group=g, sample=regime, **meta(sub, sel))
                summary = summarize(
                    sub,
                    sel,
                    np.column_stack(
                        [pk, pk - observed.max(1), 100 * y[:, 16:24].sum(1), 100 * (h.sum(1) > 0)]
                    ),
                )
                for k, v in table.items():
                    rows.append(
                        dict(
                            **head,
                            rule=k,
                            mean_peak_kw=summary[0],
                            change_kw=summary[1],
                            morning=summary[2],
                            heat_days=summary[3],
                            **dict(zip(interest, summarize(sub, sel, v), strict=True)),
                        )
                    )
                if g == "acute" and regime in ("all", "Oct-Mar", "cold day", "high peak"):
                    for comp, refname in [
                        ("Chronos", FIX),
                        ("Chronos", ROLL),
                        ("Chronos", "unadjusted Chronos"),
                        ("thermal median", FIX),
                        ("thermal ensemble", "thermal tree"),
                        ("thermal ensemble", "thermal analogue"),
                        ("thermal ensemble", "thermal issued"),
                        ("thermal ensemble", "weather scenarios"),
                        ("thermal ensemble", "thermal fixed"),
                        ("thermal ensemble", "thermal season"),
                        ("thermal ensemble", FIX),
                        ("weather scenarios", FIX),
                        ("weather corrected", FIX),
                    ]:
                        if comp not in table:
                            continue
                        stats = paired(sub, sel, table[comp] - table[refname])
                        for i, key in enumerate(interest):
                            comparisons.append(
                                dict(
                                    **head,
                                    rule=comp,
                                    reference=refname,
                                    metric=key,
                                    **stats.iloc[i].to_dict(),
                                )
                            )
        print(name, len(sub), flush=True)
    for label, values in [
        ("heat", rows),
        ("heat_comparisons", comparisons),
        ("heat_maximum", maximum),
    ]:
        write(("private/" if use_archive else "") + label, values)


if __name__ == "__main__":
    replay("--check" in sys.argv)
