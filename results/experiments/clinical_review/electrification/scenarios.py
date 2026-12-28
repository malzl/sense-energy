"""Reconstruct conditional electricity requirements over two financial years.

Use only supported import intervals for the main comparisons. Gas, capacity and
CHP are annual ERIC fields. All power calculations use kW and all energy kWh.
"""

import json

import numpy as np
import pandas as pd
from heat_profiles import DATA, HERE, H, eric, temperatures

with open("results/experiments/estates/summary.json") as source:
    BASE = json.load(source)["heat_model"]
F = 1 - BASE["base_share"]
B = BASE["base_temp_c"]
SCENARIOS = {
    "observed": dict(f=0, retire=False),
    "retire only": dict(f=0),
    "heat only": dict(retire=False),
    "joint": {},
    "half of weather heat": dict(f=F / 2),
    "all modelled heat": dict(f=F, baseload=1 - F),
    "gas donor share": dict(
        f=pd.read_csv(HERE / "gas_validation.csv").median_weather_share_train.iloc[0]
    ),
    "lower share": dict(f=0.30),
    "higher share": dict(f=0.70),
    "45 C": dict(flow=45),
    "constant COP 3": dict(cop_fixed=3.0),
    "base 13.5 C": dict(base=13.5),
    "base 17 C": dict(base=17),
    "daily profile": dict(shape="donor"),
    "daily mean": dict(shape="daily"),
    "six hour mean": dict(shape="moving"),
    "lower case": dict(f=0.30, base=17, eff=0.75, flow=45, shape="daily"),
    "lower case retain CHP": dict(f=0.30, base=17, eff=0.75, flow=45, shape="daily", retire=False),
    "upper case": dict(f=0.70, base=13.5, eff=0.95, flow=55),
}


def eligible(e, t, measured):
    if t.flag != "ok":
        return "annual import mismatch or limited data"
    if t.coverage_fy < 0.90:
        return "under 90% coverage"
    if not (e.gas_kwh > 0 and e.chp_units >= 0):
        return "missing gas or CHP status"
    if not (e.max_demand_kw > 0 and 0.8 <= measured / e.max_demand_kw <= 1.2):
        return "peak mismatch or absent"
    if e.chp_units:
        terms = [
            e.chp_elec_output_kwh,
            e.chp_thermal_output_kwh,
            e.chp_gas_input_kwh,
            e.chp_other_input_kwh,
            e.exported_elec_kwh,
            e.exported_thermal_kwh,
            e.chp_thermal_wasted_kwh,
            e.chp_elec_kw,
            e.chp_elec_purchased_kwh,
            e.chp_thermal_purchased_kwh,
        ]
        if not np.all(np.isfinite(terms)) or min(terms) < 0:
            return "CHP missing fields"
        out, th, fuel, other, ex, ext, waste, kw, elecp, thp = terms
        if elecp + thp + other > 0 or ex + ext > 0:
            return "purchased, other fuels or exported"
        if fuel > e.gas_kwh or out + th > fuel or th < waste or out > kw * 8760:
            return "CHP balance"
    return "included"


def peak_limits(x, c, g):
    """Limits on max over observed slots, with unobserved slots free to absorb generation.
    x is imports with electric heat but before the loss of CHP electricity.
    """
    ok = np.isfinite(x)
    a = x[ok]
    lo = a.max()
    hi = lo + min(2 * g, c)
    required = max(2 * g - (~ok).sum() * c, 0.0)
    if required == 0 or np.minimum(lo - a, c).sum() >= required:
        return lo, hi
    up = hi
    for _ in range(32):
        m = (lo + up) / 2
        if np.minimum(m - a, c).sum() < required:
            lo = m
        else:
            up = m
    return up, hi


def storage_peak(x, h, cop, hours):
    """Ideal lossless cyclic tank, h thermal kW, store holds hours*max(h) kWh.
    Production can modulate from zero to max(h). Curtailment is free.
    """
    low = x.max()
    high = (x + h / cop).max()
    size = hours * h.max()
    for _ in range(30):
        m = (low + high) / 2
        deficit = 0.5 * (h - np.minimum(h.max(), (m - x) * cop))
        # Under maximum production, a net deficit around the cycle is infeasible.
        cs = np.r_[0.0, np.cumsum(deficit)]
        if cs[-1] > 1.0e-7:
            low = m
            continue
        # Max sum of a contiguous deficit, including intervals across year end.
        worst = max(
            (cs - np.minimum.accumulate(cs)).max(), cs[-1] + (np.maximum.accumulate(cs) - cs).max()
        )
        if worst <= size + 1.0e-7:
            high = m
        else:
            low = m
    return high


def heat(
    T,
    slope,
    gas,
    useful,
    retire=True,
    f=F,
    baseload=0.0,
    eff=0.85,
    base=B,
    flow=55.0,
    cop_fixed=None,
    shape="hourly",
):
    # If CHP stays in service, displace the boiler component alone.
    qty = eff * gas + retire * useful
    if shape == "moving":
        temp = pd.Series(T).rolling(12, min_periods=1).mean().to_numpy()
    elif shape in ["daily", "donor"]:
        temp = np.repeat(T.reshape(-1, 48).mean(axis=1), 48)
    else:
        temp = T
    d = np.maximum(base - temp, 0.0)
    if shape == "donor":
        d *= np.tile(slope, len(d) // 48)
    q = 2 * qty * (f * d / d.sum() + baseload / len(d))
    dt = np.clip(flow - T, 15.0, 60.0)
    cop = 6.81 - 0.121 * dt + 0.000630 * dt**2 if cop_fixed is None else np.full_like(T, cop_fixed)
    assert np.isclose(q.sum() / 2, qty * (f + baseload)) and cop.min() > 1
    return q, cop


def filling(x, dates):
    """Median by weekday and local time within the same calendar month."""
    tmp = pd.Series(x, index=dates)
    by = [dates.month, dates.weekday, dates.hour * 2 + dates.minute // 30]
    for keys in [by, by[1:], by[2:]]:
        tmp = tmp.fillna(tmp.groupby(keys).transform("median"))
    assert np.isfinite(tmp).all() and tmp.max() == np.nanmax(x)
    return tmp.to_numpy()


def main():
    a = np.load(H / "panel.npz")
    r = pd.read_csv(H / "roster.csv").sort_values("j").reset_index(drop=True)
    wall = pd.to_datetime(a["wall"], unit="ns")
    ts = temperatures(r.site, a["utc"])
    screens = pd.read_csv(H / "sensitivity/eric_years.csv")
    slope = pd.read_csv(HERE / "gas_shape.csv").relative_slope.to_numpy()
    rows = []
    sel = []
    tanks = []
    cross = []
    samples = []
    for y in (2024, 2025):
        e = eric(y).reindex(r.site).reset_index(drop=True)
        raw = pd.read_csv(
            next((DATA / f"external/eric_{y}_{str(y + 1)[-2:]}").glob("*Site*csv")),
            encoding="latin-1",
            header=int(y == 2025),
            low_memory=False,
        )
        raw.columns = [" ".join(col.split()) for col in raw.columns]
        raw = raw.drop_duplicates("Site Code").set_index("Site Code").reindex(r.site)
        billed = raw[
            ["Electricity - green electricity consumed (kWh)", "Electricity - other consumed (kWh)"]
        ]
        grid = billed.apply(
            lambda col: pd.to_numeric(col.astype(str).str.replace(",", ""), errors="coerce")
        ).sum(axis=1, min_count=1)
        s = screens[screens.year.str.startswith(str(y))].sort_values("j").reset_index(drop=True)
        assert np.array_equal(s.j, r.j) and np.array_equal(s.acute, r.acute)
        m = (wall >= f"{y}-04") & (wall < f"{y + 1}-04")
        assert m.sum() == 17520
        dates = wall[m]
        for j, z in r.iterrows():
            x = 2 * a["y"][m, j].astype(float)
            p0 = np.nanmax(x)
            u = e.loc[j]
            t = s.loc[j]
            ratio = np.nanmean(x) * 8760 / grid.iloc[j] if grid.iloc[j] > 0 else np.nan
            alt = t.copy()
            alt.flag = "ok" if 0.65 <= ratio <= 1.5 else "outside"
            reason = eligible(u, t, p0)
            if z.acute:
                assert (eligible(u, alt, p0) == "included") == (reason == "included")
            sel.append(dict(year=y, acute=z.acute, reason=reason))
            if reason != "included":
                continue
            chp = bool(u.chp_units)
            gas = u.gas_kwh - (u.chp_gas_input_kwh if chp else 0)
            useful = (
                u.chp_thermal_output_kwh - u.chp_thermal_wasted_kwh - u.exported_thermal_kwh
                if chp
                else 0
            )
            gen = u.chp_elec_output_kwh - u.exported_elec_kwh if chp else 0
            kw = u.chp_elec_kw if chp else 0
            cap = u.capacity_kva if u.capacity_kva > 0 else np.nan
            T = ts[z.site][m]
            obs = np.isfinite(x)
            assert abs(obs.mean() - t.coverage_fy) < 1e-5
            strict = obs.mean() >= 0.95 and 0.8 <= t.energy_ratio <= 1.2
            # Labels allow matched two-year checks without storing trust or site identifiers.
            code = "H" + str(int(r.acute.iloc[: j + 1].sum())).zfill(2) if z.acute else "other"
            attr = dict(
                year=y,
                acute=z.acute,
                label=code,
                chp=chp,
                strict=strict,
                grid_strict=obs.mean() >= 0.95 and 0.8 <= ratio <= 1.2,
            )
            samples.append(
                dict(
                    **attr,
                    coverage=obs.mean(),
                    peak_to_eric=p0 / u.max_demand_kw,
                    energy_to_eric=t.energy_ratio,
                    grid_ratio=ratio,
                    mean_chp_kw=gen / 8760,
                    nameplate_kw=kw,
                    heat_GWh=(0.85 * gas + useful) / 1e6,
                    cap_kva=cap,
                    peak_kw=p0,
                    clipped_above_60_pct=100 * np.mean(55 - T > 60),
                )
            )
            for key, params in SCENARIOS.items():
                q, cop = heat(T, slope, gas, useful, **params)
                retire = params.get("retire", True)
                add = q / cop
                lost = gen / 8760 * retire
                total = x + add + lost
                loc = np.nanargmax(total)
                peak = total[loc]
                low, high = peak_limits(x + add, kw * retire, gen * retire)
                assert low - 1e-4 <= peak <= high + 1e-4
                d = dates[loc]
                cold = T.reshape(-1, 48).mean(axis=1)
                row = dict(
                    **attr,
                    scenario=key,
                    baseline=p0 / 1000,
                    peak=peak / 1000,
                    extra=(peak - p0) / 1000,
                    pct=100 * (peak / p0 - 1),
                    lower=low / 1000,
                    upper=high / 1000,
                    lower_extra=(low - p0) / 1000,
                    upper_extra=(high - p0) / 1000,
                    morning=8 <= d.hour < 12,
                    afternoon=12 <= d.hour < 18,
                    winter=d.month in (12, 1, 2),
                    cold_day=cold[loc // 48] <= np.quantile(cold, 0.10),
                    peak_T=T[loc],
                    cop=q.sum() / add.sum() if add.sum() > 0 else np.nan,
                    pump_gwh=add.sum() / 2e6,
                    lost_gwh=gen * retire / 1e6,
                )
                rows.append(row)
                for pf in (1.0, 0.95, 0.80):
                    if not np.isfinite(cap):
                        continue
                    limit = cap * pf
                    cross.append(
                        dict(
                            **attr,
                            scenario=key,
                            pf=pf,
                            already=p0 > limit,
                            eric_already=u.max_demand_kw > limit,
                            exceed=peak > limit,
                            hours=np.sum(total > limit) / 2,
                            even_minimum=low > limit,
                            shortfall_MW=max(peak - limit, 0) / 1000,
                            annual_mean_exceeds=(np.nanmean(x) + add.mean() + lost) > limit,
                            measured_energy_floor=(np.nansum(x) + add.sum() + 2 * gen * retire)
                            / len(x)
                            > limit,
                        )
                    )
                if key == "joint" and z.acute:
                    filled = filling(x, dates)
                    p = (filled + lost + add).max()
                    # Exclude an increase in the unmodelled base load from the storage comparison.
                    for h in (0, 2, 6, 24):
                        val = storage_peak(filled + lost, q, cop, h)
                        if h == 0:
                            assert abs(p - val) < 1e-4
                        assert val + 1e-3 >= max(
                            (filled + lost).max(), (filled + lost).mean() + q.mean() / cop.max()
                        )
                        tanks.append(
                            dict(
                                **attr,
                                hours=h,
                                size_MWh=h * q.max() / 1000,
                                no_storage=p / 1000,
                                peak=val / 1000,
                                extra=(val - p0) / 1000,
                                saving=(p - val) / 1000,
                                pct=100 * (1 - val / p),
                                above_unity=val > cap,
                            )
                        )
    pd.DataFrame(sel).value_counts().rename("n").reset_index().to_csv(
        HERE / "screen.csv", index=False
    )
    sample = pd.DataFrame(samples)
    sample[sample.acute].to_csv(HERE / "matched.csv", index=False)
    d = pd.DataFrame(rows)
    d[d.acute].to_csv(HERE / "acute.csv", index=False)
    c = pd.DataFrame(cross)
    c[c.acute].to_csv(HERE / "capacity_acute.csv", index=False)
    storage = pd.DataFrame(tanks)
    storage.to_csv(HERE / "storage.csv", index=False)
    assert (storage.groupby(["year", "label"]).peak.diff().dropna() <= 1.0e-6).all()

    def summarise(df, cap):
        g = df.groupby(["year", "scenario"], sort=False)
        out = g.agg(
            n=("extra", "size"),
            chp=("chp", "sum"),
            baseline=("baseline", "median"),
            peak=("peak", "median"),
            extra=("extra", "median"),
            pct=("pct", "median"),
            min_extra=("extra", "min"),
            max_extra=("extra", "max"),
            low=("lower_extra", "median"),
            high=("upper_extra", "median"),
            winter=("winter", "sum"),
            cold=("cold_day", "sum"),
            morning=("morning", "sum"),
            cop=("cop", "median"),
            pump_gwh=("pump_gwh", "median"),
        )
        b = cap[~cap.already & ~cap.eric_already].groupby(["year", "scenario", "pf"])
        cs = b.agg(
            eligible=("exceed", "size"),
            new=("exceed", "sum"),
            even_minimum=("even_minimum", "sum"),
            above_mean_floor=("measured_energy_floor", "sum"),
            shortfall=("shortfall_MW", "median"),
        )
        return out, cs

    for nm, cond in [
        ("acute", "acute"),
        ("acute_strict", "acute and strict"),
        ("acute_chp", "acute and chp"),
        ("acute_no_chp", "acute and not chp"),
        ("acute_grid_strict", "acute and grid_strict"),
        ("other", "not acute"),
    ]:
        out, cs = summarise(d.query(cond), c.query(cond))
        out.to_csv(HERE / (nm + "_summary.csv"))
        cs.to_csv(HERE / (nm + "_capacity.csv"))
        if nm == "acute":
            print(out.round(2).to_string())
    print(
        storage.groupby(["year", "hours"])[
            ["size_MWh", "no_storage", "peak", "extra", "saving", "pct"]
        ]
        .median()
        .round(3)
    )


if __name__ == "__main__":
    main()
