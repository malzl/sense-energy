"""H1 Spark spread: does daily grid import at CHP sites fall when the spark spread is high?

Hypothesis (stated before the test): a CHP plant run on the margin between power and gas
prices generates more, and the site imports less, on days with a high spark spread. At sites
without CHP the spark spread has no effect (placebo).

Spark spread (GBP for each MWh of electricity) = day mean of the Elexon market index price
minus the National Gas System Average Price (SAP) of that gas day divided by an assumed CHP
electrical efficiency of 0.35 (0.30 and 0.45 as checks).

Primary design: daily log mean import on the spark spread for each group, with site x
year-month and site x weekday effects, a cold dose (HDD14) and heat dose (CDD20) for each site
(same day and the day before), and bank holidays and Christmas for each group. Coefficients:
% change in import for each GBP 10/MWh. 95% intervals: Driscoll-Kraay over days (lag 14,
``weather_causal.site_vcov``). The CHP-minus-placebo difference comes from one regression with
a spark x CHP interaction.

Second confirmations: (a) split sample (Dec 2022 to Dec 2023, 2024 to May 2026), sunshine and
wind for each site added, and the step days of h2_chp_steps (possible outages) left out; (b) the two
price components entered separately (a price-following plant reacts to the power price);
(c) efficiencies 0.30 and 0.45; (d) month-to-month variation: 30-day trailing spark spread with
site x calendar-month and site x weekday effects and a linear trend for each site.

Writes results/experiments/drivers/plant/h1_spark_coefficients.csv, h1_spark_sites.csv and the
"h1_spark" block of summary.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import OUT as OUT_DIR  # noqa: E402
from common import (  # noqa: E402
    classification,
    daily_panel,
    ensure_out,
    spark_daily,
    update_summary,
)

from sense_energy.analysis import weather_causal as wc  # noqa: E402

SCALE = 10.0  # GBP/MWh
Z = 1.96


def build(eff: float = 0.35) -> tuple[pd.DataFrame, list[str], list[str]]:
    df, chp, non = daily_panel()
    sp = spark_daily(eff)
    sp = sp.sort_values("date")
    sp["spark30"] = sp.spark_gbp_mwh.rolling(30, min_periods=20).mean()
    df = df.merge(sp, on="date", how="inner")
    cl = classification()
    pf = set(cl.index[cl.price_following])
    hl = set(cl.index[cl.heat_led & ~cl.price_following])
    df["grp"] = np.select(
        [
            df.site_code.isin(pf),
            df.site_code.isin(hl),
            df.site_code.isin(chp),
        ],
        ["price-following CHP", "heat-led CHP", "other CHP"],
        default="no CHP",
    )
    df["fe_cal"] = df.site_code + "|" + df.date.dt.strftime("%m")
    df["trend"] = (df.date - df.date.min()).dt.days / 365.25
    df = df.dropna(subset=["log_kw", "hdd14", "cdd20", "hdd14_lag1", "cdd20_lag1"])
    df = df[np.isfinite(df.log_kw)].reset_index(drop=True)
    return df, chp, non


WEATHER = ("hdd14", "cdd20", "hdd14_lag1", "cdd20_lag1")
WEATHER_PLUS = (*WEATHER, "solar_kwh_m2", "wind_mean")


def _controls(df: pd.DataFrame, trend: bool = False, weather=WEATHER) -> dict[str, np.ndarray]:
    cols = {}
    sites = df.site_code.to_numpy()
    for i, s in enumerate(np.unique(sites)):
        m = (sites == s).astype(float)
        for v in weather:
            cols[f"{v}__s{i}"] = df[v].to_numpy() * m
        if trend:
            cols[f"trend__s{i}"] = df.trend.to_numpy() * m
    for v in ("holiday", "christmas"):
        cols[f"{v}__chp"] = df[v].to_numpy() * df.is_chp.to_numpy()
        cols[f"{v}__non"] = df[v].to_numpy() * (1 - df.is_chp.to_numpy())
    return cols


def fit(
    df: pd.DataFrame, terms: dict[str, np.ndarray], fe: str, trend: bool = False, weather=WEATHER
):
    import pyfixest as pf

    cols = terms | _controls(df, trend, weather)
    data = pd.concat(
        [
            df[["site_code", "date", "fe_month", "fe_dow", "fe_cal"]].reset_index(drop=True),
            pd.DataFrame(cols),
        ],
        axis=1,
    )
    data["y"] = df.log_kw.to_numpy()
    vcov, kw = wc.site_vcov(data)
    rhs = " + ".join(cols)
    f = pf.feols(f"y ~ {rhs} | {fe}", data=data, vcov=vcov, vcov_kwargs=kw)
    t = f.tidy()
    out = []
    for n in terms:
        b, se = t.loc[n, "Estimate"], t.loc[n, "Std. Error"]
        out.append(
            {
                "term": n,
                "pct": 100 * b,
                "lo": 100 * (b - Z * se),
                "hi": 100 * (b + Z * se),
                "se": 100 * se,
                "p": t.loc[n, "Pr(>|t|)"],
            }
        )
    return pd.DataFrame(out), int(f._N)


def group_terms(df: pd.DataFrame, var: str, by: str) -> dict[str, np.ndarray]:
    x = df[var].to_numpy() / SCALE
    return {
        f"{var}__{g.replace(' ', '_').replace('-', '_')}": x * (df[by] == g).to_numpy()
        for g in sorted(df[by].unique())
    }


def run() -> dict:
    out = ensure_out()
    rows = []

    def add(spec, table, n, sample):
        for r in table.itertuples(index=False):
            var, _, grp = r.term.partition("__")
            rows.append(
                {
                    "spec": spec,
                    "sample": sample,
                    "variable": var,
                    "group": grp,
                    "pct_per_gbp10": r.pct,
                    "lo": r.lo,
                    "hi": r.hi,
                    "se": r.se,
                    "p": r.p,
                    "n": n,
                }
            )

    fe_main = "fe_month + fe_dow"
    df, chp, non = build(0.35)
    df["chp_lbl"] = np.where(df.is_chp > 0, "chp", "non")

    # primary: CHP pooled and placebo, then the difference
    t, n = fit(df, group_terms(df, "spark_gbp_mwh", "chp_lbl"), fe_main)
    add("primary", t, n, "all")
    x = df.spark_gbp_mwh.to_numpy() / SCALE
    t, n = fit(df, {"spark_gbp_mwh__all": x, "spark_gbp_mwh__chpminusnon": x * df.is_chp}, fe_main)
    add("primary_difference", t, n, "all")
    # by dispatch group
    t, n = fit(df, group_terms(df, "spark_gbp_mwh", "grp"), fe_main)
    add("primary_groups", t, n, "all")

    # (a) split sample
    for label, m in (
        ("2022-12 to 2023-12", df.date < "2024-01-01"),
        ("2024-01 to 2026-05", df.date >= "2024-01-01"),
    ):
        sub = df[m].reset_index(drop=True)
        t, n = fit(sub, group_terms(sub, "spark_gbp_mwh", "chp_lbl"), fe_main)
        add("split", t, n, label)
        xs = sub.spark_gbp_mwh.to_numpy() / SCALE
        t, n = fit(
            sub,
            {"spark_gbp_mwh__all": xs, "spark_gbp_mwh__chpminusnon": xs * sub.is_chp},
            fe_main,
        )
        add("split_difference", t, n, label)

    # (a2) sunshine and wind for each site as well (dark, still days are high-price days)
    sub = df.dropna(subset=["solar_kwh_m2", "wind_mean"]).reset_index(drop=True)
    xs = sub.spark_gbp_mwh.to_numpy() / SCALE
    t, n = fit(
        sub,
        {"spark_gbp_mwh__all": xs, "spark_gbp_mwh__chpminusnon": xs * sub.is_chp},
        fe_main,
        weather=WEATHER_PLUS,
    )
    add("weather_plus_difference", t, n, "all")

    # (a3) without the step days of h2_chp_steps (possible outages), when that file exists
    steps = OUT_DIR / "h2_step_events.csv"
    if steps.exists():
        ev = pd.read_csv(steps, parse_dates=["start", "end"])
        flagged = {
            (r.site_code, day)
            for r in ev.itertuples()
            for day in pd.date_range(r.start, r.end + pd.Timedelta(days=1))
        }
        keep = [(a, b) not in flagged for a, b in zip(df.site_code, df.date, strict=True)]
        sub = df[np.asarray(keep)].reset_index(drop=True)
        xs = sub.spark_gbp_mwh.to_numpy() / SCALE
        t, n = fit(
            sub,
            {"spark_gbp_mwh__all": xs, "spark_gbp_mwh__chpminusnon": xs * sub.is_chp},
            fe_main,
        )
        add("no_step_days_difference", t, n, "all")

    # (b) components
    terms = group_terms(df, "power_gbp_mwh", "chp_lbl") | group_terms(df, "gas_gbp_mwh", "chp_lbl")
    t, n = fit(df, terms, fe_main)
    add("components", t, n, "all")
    terms = group_terms(df, "power_gbp_mwh", "grp")
    t, n = fit(df, terms, fe_main)
    add("components_groups_power", t, n, "all")

    # (c) efficiencies
    for eff in (0.30, 0.45):
        d2, _, _ = build(eff)
        d2["chp_lbl"] = np.where(d2.is_chp > 0, "chp", "non")
        t, n = fit(d2, group_terms(d2, "spark_gbp_mwh", "chp_lbl"), fe_main)
        add(f"efficiency_{eff:.2f}", t, n, "all")

    # (d) month-to-month: 30-day trailing spark spread
    sub = df.dropna(subset=["spark30"]).reset_index(drop=True)
    t, n = fit(sub, group_terms(sub, "spark30", "chp_lbl"), "fe_cal + fe_dow", trend=True)
    add("monthly_trailing30", t, n, "all")

    tab = pd.DataFrame(rows)
    tab.to_csv(out / "h1_spark_coefficients.csv", index=False)

    # per-site coefficients (CHP sites) with the placebo pooled
    import pyfixest as pf  # noqa: F401

    site_terms = {}
    xs = df.spark_gbp_mwh.to_numpy() / SCALE
    for i, s in enumerate(chp):
        site_terms[f"spark__c{i}"] = xs * (df.site_code == s).to_numpy()
    site_terms["spark__non"] = xs * (1 - df.is_chp.to_numpy())
    t, n = fit(df, site_terms, fe_main)
    t["site_code"] = [
        chp[int(k[1:])] if k != "non" else "non" for k in t.term.str.split("__").str[1]
    ]
    cl = classification()
    t = t.merge(
        cl[["heat_led", "price_following", "red_band_avoiding", "chp_elec_kw"]],
        left_on="site_code",
        right_index=True,
        how="left",
    )
    t.to_csv(out / "h1_spark_sites.csv", index=False)

    def pick(spec, var, grp, sample="all"):
        r = tab[
            (tab.spec == spec)
            & (tab.variable == var)
            & (tab.group == grp)
            & (tab["sample"] == sample)
        ].iloc[0]
        return {"pct": r.pct_per_gbp10, "lo": r.lo, "hi": r.hi, "p": r.p}

    chp_sites = t[t.site_code != "non"]
    summary = {
        "unit": "% change in daily import for each GBP 10/MWh of spark spread",
        "efficiency": 0.35,
        "chp_sites": len(chp),
        "non_chp_sites": len(non),
        "days": int(df.date.nunique()),
        "first_day": df.date.min(),
        "last_day": df.date.max(),
        "spark_sd_within_month": float(
            df.drop_duplicates("date")
            .groupby(df.drop_duplicates("date").date.dt.to_period("M"))
            .spark_gbp_mwh.transform(lambda v: v - v.mean())
            .std()
        ),
        "spark_mean": float(df.drop_duplicates("date").spark_gbp_mwh.mean()),
        "chp": pick("primary", "spark_gbp_mwh", "chp"),
        "no_chp": pick("primary", "spark_gbp_mwh", "non"),
        "chp_minus_no_chp": pick("primary_difference", "spark_gbp_mwh", "chpminusnon"),
        "groups": {
            g: pick("primary_groups", "spark_gbp_mwh", g.replace(" ", "_").replace("-", "_"))
            for g in ("price-following CHP", "heat-led CHP", "other CHP", "no CHP")
        },
        "split_difference": {
            s: pick("split_difference", "spark_gbp_mwh", "chpminusnon", s)
            for s in ("2022-12 to 2023-12", "2024-01 to 2026-05")
        },
        "weather_plus_difference": pick("weather_plus_difference", "spark_gbp_mwh", "chpminusnon"),
        "no_step_days_difference": pick("no_step_days_difference", "spark_gbp_mwh", "chpminusnon")
        if (OUT_DIR / "h2_step_events.csv").exists()
        else None,
        "power_chp": pick("components", "power_gbp_mwh", "chp"),
        "power_non": pick("components", "power_gbp_mwh", "non"),
        "gas_chp": pick("components", "gas_gbp_mwh", "chp"),
        "gas_non": pick("components", "gas_gbp_mwh", "non"),
        "eff030_chp": pick("efficiency_0.30", "spark_gbp_mwh", "chp"),
        "eff045_chp": pick("efficiency_0.45", "spark_gbp_mwh", "chp"),
        "monthly_chp": pick("monthly_trailing30", "spark30", "chp"),
        "monthly_non": pick("monthly_trailing30", "spark30", "non"),
        "sites_negative_significant": int((chp_sites.hi < 0).sum()),
        "sites_positive_significant": int((chp_sites.lo > 0).sum()),
    }
    update_summary("h1_spark", summary)
    print(tab.to_string())
    return summary


if __name__ == "__main__":
    run()
