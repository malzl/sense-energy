"""Three hypotheses on site and trust factors, stated before the tests (user request 2026-12-07).

H1  Air conditioning explains the hot-day misses. Primary: at sites without on-site generation
    (CHP), the extra under-forecast of Chronos-3 Large one day ahead on hot test days (issued
    daily mean 18 C or more) minus mild days (5 to 18 C), against the certificate floor share
    whose building environment is air conditioning, mixed mode or mechanical ventilation
    ("cooled or ventilated share"). Second check: the placebo-corrected heat-wave reaction of
    the event audit (whole record) against the same share, with the gas-to-electricity ratio
    held fixed. The floor share in buildings with any air-conditioning unit (dec_ac_share, the
    event study's measure) is a further check; it was run first and is 1.0 at most sites.
H2  Older buildings react more to cold. Primary: the placebo-corrected cold-spell reaction
    against the mean build year of the estates return, with the gas-to-electricity ratio held
    fixed (sites without CHP). Second check: the extra error on cold test days (5 C or less).
H3  Busier, fuller trusts are harder to forecast. Primary: within trusts, the monthly
    site-scaled CRPS of Chronos-3 Large (one day ahead) against the log of the month's A&E
    attendances, with trust and calendar-month effects (acute trusts with A&E returns,
    June 2025 to March 2026). Secondary: across trusts, the CRPS against the mean general and
    acute bed occupancy of KH03, July 2023 to June 2024 (the last published quarters).

Slopes are per standard deviation of the factor across the sites (or trusts) in the test, in
percentage points of the outcome. 95% intervals: 3,999 draws of whole trusts (sites of one trust
share weather and management). Errors: reading minus median forecast, in % of the site's import
that day (figures_weather_maps.site_days); above zero, the forecast was too low.

Sources: extreme_events/sites.csv (certificate and estates-return descriptors), event_audit/
site_effect_tests.csv (placebo-corrected reactions), the native Chronos-3 Large and tree archives
of the main test panel, interim/nhs_activity_*.parquet (A&E monthly, KH03 quarterly).
Writes main/site_factors/*.csv, figures/site_factors_heat.pdf, figures/site_factors_cold.pdf,
figures/site_factors_trusts.pdf and site_factors_values.tex (macros \\Sf...).
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures_explain_benchmark as fx  # noqa: E402

style = fx.style
ROOT = HERE.parents[2]
EXPERIMENTS = ROOT / "results/experiments"
OUT = fx.STUDY / "site_factors"
INTERIM = ROOT / "code/data/interim"
DRAWS = 3999
HOT, COLD = 18.0, 5.0
VALUES = {}


def value(name, text):
    assert name.isalpha(), name
    VALUES["Sf" + name] = text


def tex_signed(x, digits=1):
    x = round(float(x), digits) + 0.0
    return f"{x:+.{digits}f}".replace("-", "$-$")


# ------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------


def site_table():
    sites = pd.read_csv(EXPERIMENTS / "extreme_events/sites.csv")
    eff = pd.read_csv(EXPERIMENTS / "event_audit/site_effect_tests.csv")
    for kind, tag in (("heatwave", "heat"), ("cold spell", "cold")):
        part = eff[eff.type.eq(kind)].set_index("site_code")
        sites[f"{tag}_effect"] = sites.site_code.map(part.effect_pct)
        sites[f"{tag}_se"] = sites.site_code.map(part.se_pct)
    roster = pd.read_csv(fx.STUDY / "roster.csv")
    sites["main"] = sites.site_code.isin(roster.site)
    sites["no_chp"] = sites.chp.eq("no on-site generation")
    sites["trust"] = sites.trust.str.strip()
    dec = pd.read_parquet(INTERIM / "dec_sites.parquet").set_index("site_code")
    sites["cooled_vent"] = sites.site_code.map(dec.dec_cooled_share + dec.dec_mech_vent_share)
    return sites


def test_days():
    """Per site and test day: issued temperature, errors of three models, CRPS and import."""
    cache = OUT / "site_days.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    import figures_weather_maps as wm

    r = wm.load_readings()
    g = wm.site_days(r)
    r = r.assign(day=pd.to_datetime(r.day))
    crps = r.groupby(["day", "site"], as_index=False).agg(crps=("large_crps1", "sum"))
    g = g.merge(crps, on=["day", "site"])
    OUT.mkdir(parents=True, exist_ok=True)
    g.to_parquet(cache, index=False)
    return g


def extra_errors(days):
    """Each site's mean error on hot and on cold test days minus its mean on mild days."""
    days = days.assign(
        cls=np.select([days.temp >= HOT, days.temp <= COLD], ["hot", "cold"], "mild")
    )
    rows = []
    for site, g in days.groupby("site"):
        mild = g[g.cls.eq("mild")]
        row = dict(site_code=site, mild_days=len(mild))
        for cls in ("hot", "cold"):
            part = g[g.cls.eq(cls)]
            row[f"{cls}_days"] = len(part)
            for model in ("Large", "Wtree", "Tree"):
                col = f"e_{model}"
                row[f"{cls}_extra_{model}"] = (
                    part[col].mean() - mild[col].mean()
                    if len(part) >= 3 and len(mild) >= 10
                    else np.nan
                )
            row[f"{cls}_rise"] = part.rise.mean() if len(part) >= 3 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def trust_months(days):
    """Monthly site-scaled CRPS and bias of Chronos-3 Large for each trust, with A&E counts."""
    trusts = pd.read_parquet(INTERIM / "nhs_activity_trusts.parquet")
    trusts["organisation_name"] = trusts.organisation_name.str.strip()
    code = trusts.set_index("organisation_name").ods_code
    d = days.assign(
        month=days.day.dt.to_period("M").dt.to_timestamp(), trust=days.trust.str.strip()
    )
    site = d.groupby(["trust", "site", "month"], as_index=False).agg(
        crps=("crps", "sum"), y=("y", "sum"), bias=("e_Large", "mean"), days=("day", "nunique")
    )
    site["ncrps"] = 100 * site.crps / site.y
    tm = site.groupby(["trust", "month"], as_index=False).agg(
        ncrps=("ncrps", "mean"), bias=("bias", "mean"), sites=("site", "nunique")
    )
    tm["ods_code"] = tm.trust.map(code)
    ae = pd.read_parquet(INTERIM / "nhs_activity_ae_monthly.parquet")
    att = [c for c in ae.columns if c.startswith("a_e_attendances_") and "booked" not in c]
    ae = ae.assign(attendances=ae[att].fillna(0).sum(axis=1), month=pd.to_datetime(ae.period))
    ae = ae.groupby(["ods_code", "month"], as_index=False).attendances.sum()
    tm = tm.merge(ae, on=["ods_code", "month"], how="left")
    kh = pd.read_parquet(INTERIM / "nhs_activity_kh03_quarterly.parquet")
    kh = kh[kh.sector.eq("General & Acute") & kh.snapshot.between("2023-07-01", "2024-06-30")]
    kh = kh.groupby("ods_code").agg(
        occupied=("beds_occupied", "sum"), available=("beds_available", "sum")
    )
    kh = kh[kh.available > 0]
    tm["occupancy"] = tm.ods_code.map(100 * kh.occupied / kh.available)
    tm["beds"] = tm.ods_code.map(kh.available / 4)
    return tm


# ------------------------------------------------------------------------------------------
# Tests: slopes per standard deviation, whole-trust bootstrap
# ------------------------------------------------------------------------------------------


def _ols(y, x):
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return beta


def slope_test(frame, outcome, factor, controls=(), rng=None):
    """Slope of the outcome per SD of the factor (controls held fixed); trust bootstrap."""
    d = frame.dropna(subset=[outcome, factor, *controls]).reset_index(drop=True)
    z = (d[factor] - d[factor].mean()) / d[factor].std()

    def design(idx):
        cols = [np.ones(len(idx)), z.to_numpy()[idx]]
        for c in controls:
            v = d[c].to_numpy()[idx]
            cols.append((v - v.mean()) / (v.std() or 1))
        return np.column_stack(cols)

    every = np.arange(len(d))
    est = _ols(d[outcome].to_numpy(), design(every))[1]
    rho = spearmanr(d[factor], d[outcome]).statistic
    groups = d.groupby("trust").indices
    names = list(groups)
    boots, rhos = [], []
    rng = rng or np.random.default_rng(1207)
    for _ in range(DRAWS):
        pick = rng.choice(len(names), len(names))
        idx = np.concatenate([groups[names[i]] for i in pick])
        if np.ptp(z.to_numpy()[idx]) == 0:
            continue
        boots.append(_ols(d[outcome].to_numpy()[idx], design(idx))[1])
        rhos.append(spearmanr(d[factor].to_numpy()[idx], d[outcome].to_numpy()[idx]).statistic)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    rlo, rhi = np.nanquantile(rhos, [0.025, 0.975])
    return dict(
        outcome=outcome,
        factor=factor,
        controls="+".join(controls) or "none",
        n=len(d),
        trusts=len(names),
        slope=est,
        lo=lo,
        hi=hi,
        rho=rho,
        rho_lo=rlo,
        rho_hi=rhi,
        sd=d[factor].std(),
    )


def within_trust_test(tm, outcome, rng=None):
    """Outcome against log attendances with trust and calendar-month effects; trust bootstrap."""
    d = tm.dropna(subset=[outcome, "attendances"]).query("attendances > 0").reset_index(drop=True)
    d["log_att"] = np.log(d.attendances)
    sd = d.log_att.sub(d.groupby("trust").log_att.transform("mean")).std()

    def fit(frame):
        x = pd.get_dummies(frame[["tid", "month"]].astype(str), drop_first=True).astype(float)
        x.insert(0, "log_att", frame.log_att / sd)
        x.insert(0, "const", 1.0)
        return _ols(frame[outcome].to_numpy(), x.to_numpy())[1]

    est = fit(d.assign(tid=d.trust))
    groups = d.groupby("trust").indices
    names = list(groups)
    rng = rng or np.random.default_rng(1207)
    boots = []
    for _ in range(DRAWS):
        pick = rng.choice(len(names), len(names))
        parts = [d.iloc[groups[names[i]]].assign(tid=f"{k}") for k, i in enumerate(pick)]
        boots.append(fit(pd.concat(parts, ignore_index=True)))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return dict(
        outcome=outcome,
        factor="log A&E attendances (within trust)",
        controls="trust+month",
        n=len(d),
        trusts=len(names),
        slope=est,
        lo=lo,
        hi=hi,
        rho=np.nan,
        rho_lo=np.nan,
        rho_hi=np.nan,
        sd=sd,
    )


def compute():
    OUT.mkdir(parents=True, exist_ok=True)
    sites = site_table()
    days = test_days()
    extra = extra_errors(days)
    sites = sites.merge(extra, on="site_code", how="left")
    sites.to_csv(OUT / "sites.csv", index=False)
    tm = trust_months(days)
    tm.to_csv(OUT / "trust_months.csv", index=False)

    base = sites[sites.no_chp]
    test = sites[sites.no_chp & sites.main]
    gas = ("gas_to_elec",)
    rows = []

    def add(hyp, role, result):
        rows.append(dict(hypothesis=hyp, role=role, **result))

    add("H1", "primary", slope_test(test, "hot_extra_Large", "cooled_vent"))
    add("H1", "check", slope_test(test, "hot_extra_Wtree", "cooled_vent"))
    add("H1", "check", slope_test(test, "hot_rise", "cooled_vent"))
    add("H1", "check", slope_test(base, "heat_effect", "cooled_vent"))
    add("H1", "check", slope_test(base, "heat_effect", "cooled_vent", gas))
    add("H1", "any_ac", slope_test(test, "hot_extra_Large", "dec_ac_share"))
    add("H1", "any_ac", slope_test(test, "hot_rise", "dec_ac_share"))
    add("H1", "any_ac", slope_test(base, "heat_effect", "dec_ac_share"))
    add("H1", "any_ac", slope_test(base, "heat_effect", "dec_ac_share", gas))
    add("H2", "primary", slope_test(base, "cold_effect", "mean_build_year", gas))
    add("H2", "check", slope_test(base, "cold_effect", "mean_build_year"))
    add("H2", "check", slope_test(base, "cold_effect", "gas_to_elec", ("mean_build_year",)))
    add("H2", "check", slope_test(test, "cold_rise", "mean_build_year"))
    add("H2", "check", slope_test(test, "cold_rise", "mean_build_year", gas))
    add("H2", "check", slope_test(test, "cold_extra_Large", "mean_build_year"))
    add("H2", "check", slope_test(test, "cold_extra_Wtree", "mean_build_year"))
    add("H3", "primary", within_trust_test(tm, "ncrps"))
    add("H3", "check", within_trust_test(tm, "bias"))
    trusts = tm.groupby("trust", as_index=False).agg(
        ncrps=("ncrps", "mean"),
        occupancy=("occupancy", "first"),
        beds=("beds", "first"),
        attendances=("attendances", "mean"),
    )
    trusts["per_bed"] = trusts.attendances / trusts.beds
    trusts.to_csv(OUT / "trusts.csv", index=False)
    add("H3", "secondary", slope_test(trusts, "ncrps", "occupancy"))
    add("H3", "check", slope_test(trusts, "ncrps", "per_bed"))
    tests = pd.DataFrame(rows)
    tests.to_csv(OUT / "tests.csv", index=False)
    cols = [
        "hypothesis",
        "role",
        "outcome",
        "factor",
        "controls",
        "n",
        "trusts",
        "slope",
        "lo",
        "hi",
        "rho",
    ]
    print(tests[cols].round(3).to_string(index=False))
    return sites, tm, trusts, tests


# ------------------------------------------------------------------------------------------
# Figures and slide values
# ------------------------------------------------------------------------------------------

POINT = style.BLUE


def _line(ax, x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    b = np.polyfit(x[ok], y[ok], 1)
    xs = np.linspace(np.nanmin(x[ok]), np.nanmax(x[ok]), 20)
    ax.plot(xs, np.polyval(b, xs), color=style.CHARCOAL, lw=0.9)


def _scatter(ax, x, y, xlabel, ylabel):
    ax.scatter(x, y, s=9, color=POINT, alpha=0.75, lw=0)
    _line(ax, np.asarray(x, float), np.asarray(y, float))
    ax.axhline(0, color=style.ASH, lw=0.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y")


def _row(tests, hyp, outcome, factor, controls="none"):
    t = tests[
        (tests.hypothesis == hyp)
        & (tests.outcome == outcome)
        & (tests.factor == factor)
        & (tests.controls == controls)
    ]
    assert len(t) == 1, (hyp, outcome, factor, controls)
    return t.iloc[0]


def _panel_note(ax, r, scale, unit):
    k = scale / r.sd
    ax.text(
        0.0,
        1.03,
        f"Slope: {r.slope * k:+.1f} {unit} ({r.lo * k:+.1f} to {r.hi * k:+.1f})".replace("-", "−"),
        transform=ax.transAxes,
        fontsize=5.8,
        va="bottom",
        color=style.ASH,
    )


def explain(sites, tm, trusts, tests):
    fig = fx.new_figure()
    blocks = [
        (
            "H1   Air conditioning and heat",
            "Hypothesis: sites with cooled or mechanically\nventilated floor are under-forecast more on\nhot days.",
            "Data: certificate building environment\n(air conditioning, mixed mode, mechanical\nventilation), share of floor area.",
            f"Test: {int(_row(tests, 'H1', 'hot_extra_Large', 'cooled_vent').n)} sites without CHP; hot-day minus\nmild-day error of Chronos-3 Large.",
        ),
        (
            "H2   Building age and cold",
            "Hypothesis: older buildings raise their import\nmore in cold spells.",
            "Data: estates return age profile, mean build\nyear of the floor area; gas-to-electricity\nratio held fixed.",
            f"Test: {int(_row(tests, 'H2', 'cold_effect', 'mean_build_year', 'gas_to_elec').n)} sites without CHP; cold-spell\nreaction over the whole record.",
        ),
        (
            "H3   Busy and full trusts",
            "Hypothesis: busier months and fuller trusts\nare harder to forecast.",
            "Data: A&E attendances (monthly, trust) and\ngeneral and acute bed occupancy (quarterly,\ntrust); not published for sites.",
            f"Test: {int(_row(tests, 'H3', 'ncrps', 'log A&E attendances (within trust)', 'trust+month').n)} trust-months; monthly CRPS within\ntrusts, calendar months removed.",
        ),
    ]
    for i, (head, *lines) in enumerate(blocks):
        x = 0.005 + i * 0.335
        fig.text(x, 0.96, head, weight="bold", fontsize=6.9, va="top")
        y = 0.80
        for text in lines:
            fig.text(x, y, text, fontsize=6.0, va="top", linespacing=1.35)
            y -= 0.255
    fx.save(fig, "site_factors_explain", "Three site and trust hypotheses")


def draw(sites, tm, trusts, tests):
    explain(sites, tm, trusts, tests)
    test = sites[sites.no_chp & sites.main]
    base = sites[sites.no_chp]

    # Heat: rise and extra error against the cooled or ventilated share
    fig = fx.new_figure()
    ax = fig.add_axes([0.075, 0.24, 0.38, 0.62])
    _scatter(
        ax,
        100 * test.cooled_vent,
        test.hot_rise,
        "Floor cooled or ventilated (%)",
        "Above usual on hot days (%)",
    )
    _panel_note(ax, _row(tests, "H1", "hot_rise", "cooled_vent"), 1, "points, none to all")
    fx.heading(fig, 0.005, "a   Import on hot test days against usual days")
    ax = fig.add_axes([0.585, 0.24, 0.38, 0.62])
    _scatter(
        ax,
        100 * test.cooled_vent,
        test.hot_extra_Large,
        "Floor cooled or ventilated (%)",
        "Extra error on hot days (points)",
    )
    _panel_note(ax, _row(tests, "H1", "hot_extra_Large", "cooled_vent"), 1, "points, none to all")
    fx.heading(fig, 0.51, "b   Chronos-3 Large: hot-day minus mild-day error")
    fx.save(fig, "site_factors_heat", "Cooled or ventilated floor share and hot days")

    # Cold: event reaction and extra error against build year
    fig = fx.new_figure()
    ax = fig.add_axes([0.075, 0.24, 0.38, 0.62])
    _scatter(
        ax,
        base.mean_build_year,
        base.cold_effect,
        "Mean build year of the floor area",
        "Cold-spell reaction (%)",
    )
    _panel_note(
        ax,
        _row(tests, "H2", "cold_effect", "mean_build_year", "gas_to_elec"),
        10,
        "per 10 years newer, gas held fixed",
    )
    fx.heading(fig, 0.005, "a   Import in cold spells, whole record")
    ax = fig.add_axes([0.585, 0.24, 0.38, 0.62])
    _scatter(
        ax,
        test.mean_build_year,
        test.cold_extra_Large,
        "Mean build year of the floor area",
        "Extra error on cold days (points)",
    )
    _panel_note(
        ax, _row(tests, "H2", "cold_extra_Large", "mean_build_year"), 10, "per 10 years newer"
    )
    fx.heading(fig, 0.51, "b   Chronos-3 Large: cold-day minus mild-day error")
    fx.save(fig, "site_factors_cold", "Build year and cold days")

    # Trusts: busy months within trusts, occupancy across trusts
    fig = fx.new_figure()
    ax = fig.add_axes([0.075, 0.24, 0.38, 0.62])
    d = tm.dropna(subset=["ncrps", "attendances"]).query("attendances > 0").copy()
    d["log_att"] = np.log(d.attendances)
    for col in ("log_att", "ncrps"):
        d[col + "_r"] = d[col] - d.groupby("trust")[col].transform("mean")
        d[col + "_r"] -= d.groupby("month")[col + "_r"].transform("mean")
    _scatter(
        ax,
        100 * d.log_att_r,
        d.ncrps_r,
        "A&E attendances against the trust's usual (%)",
        "Monthly CRPS against usual (points)",
    )
    _panel_note(
        ax,
        _row(tests, "H3", "ncrps", "log A&E attendances (within trust)", "trust+month"),
        np.log(1.1),
        "points per 10% more",
    )
    fx.heading(fig, 0.005, "a   Busier months within each trust")
    ax = fig.add_axes([0.585, 0.24, 0.38, 0.62])
    _scatter(
        ax,
        trusts.occupancy,
        trusts.ncrps,
        "General and acute beds occupied, 2023/24 (%)",
        "Site-scaled CRPS, test year (%)",
    )
    ax.axhline(0, color="none")
    _panel_note(ax, _row(tests, "H3", "ncrps", "occupancy"), 5, "points per 5 points fuller")
    fx.heading(fig, 0.51, "b   Fuller trusts")
    fx.save(fig, "site_factors_trusts", "Hospital activity and forecast error")
    values(sites, tm, trusts, tests)


def values(sites, tm, trusts, tests):
    test = sites[sites.no_chp & sites.main]

    def put(tag, r, scale, digits=1):
        k = scale / r.sd
        value(tag, tex_signed(r.slope * k, digits))
        value(tag + "Lo", tex_signed(r.lo * k, digits))
        value(tag + "Hi", tex_signed(r.hi * k, digits))
        value(tag + "N", f"{int(r.n)}")
        value(tag + "Trusts", f"{int(r.trusts)}")

    put("HotRise", _row(tests, "H1", "hot_rise", "cooled_vent"), 1)
    put("HotMiss", _row(tests, "H1", "hot_extra_Large", "cooled_vent"), 1)
    put("HotMissTree", _row(tests, "H1", "hot_extra_Wtree", "cooled_vent"), 1)
    put("HeatEvent", _row(tests, "H1", "heat_effect", "cooled_vent"), 1)
    put("HeatEventGas", _row(tests, "H1", "heat_effect", "cooled_vent", "gas_to_elec"), 1)
    put("AnyAcEvent", _row(tests, "H1", "heat_effect", "dec_ac_share"), 1)
    put("AnyAcMiss", _row(tests, "H1", "hot_extra_Large", "dec_ac_share"), 1)
    put("ColdAge", _row(tests, "H2", "cold_effect", "mean_build_year", "gas_to_elec"), 10)
    put("ColdAgeRaw", _row(tests, "H2", "cold_effect", "mean_build_year"), 10)
    put("ColdMiss", _row(tests, "H2", "cold_extra_Large", "mean_build_year"), 10)
    put("ColdRise", _row(tests, "H2", "cold_rise", "mean_build_year"), 10)
    put("ColdRiseGas", _row(tests, "H2", "cold_rise", "mean_build_year", "gas_to_elec"), 10)
    r = _row(tests, "H2", "cold_effect", "gas_to_elec", "mean_build_year")
    put("ColdGas", r, r.sd)
    put(
        "BusyCrps",
        _row(tests, "H3", "ncrps", "log A&E attendances (within trust)", "trust+month"),
        np.log(1.1),
        2,
    )
    put(
        "BusyBias",
        _row(tests, "H3", "bias", "log A&E attendances (within trust)", "trust+month"),
        np.log(1.1),
        2,
    )
    put("Occupancy", _row(tests, "H3", "ncrps", "occupancy"), 5, 2)
    value("CooledMean", f"{100 * test.cooled_vent.mean():.0f}")
    value("HotDaysMedian", f"{test.hot_days.median():.0f}")
    value("ColdDaysMedian", f"{test.cold_days.median():.0f}")
    value("BuildMedian", f"{test.mean_build_year.median():.0f}")
    value("TrustMonths", f"{len(tm.dropna(subset=['attendances']))}")
    value("AeTrusts", f"{tm.dropna(subset=['attendances']).trust.nunique()}")
    value("OccTrusts", f"{trusts.occupancy.notna().sum()}")
    value("HotExtraMean", tex_signed(test.hot_extra_Large.mean()))
    value("ColdExtraMean", tex_signed(test.cold_extra_Large.mean()))


def write_values():
    lines = ["% Written by figures_site_factors.py; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(VALUES.items())]
    (HERE / "site_factors_values.tex").write_text("\n".join(lines) + "\n")
    print("wrote site_factors_values.tex with", len(VALUES), "values")


def load_cached():
    sites = pd.read_csv(OUT / "sites.csv")
    tm = pd.read_csv(OUT / "trust_months.csv", parse_dates=["month"])
    trusts = pd.read_csv(OUT / "trusts.csv")
    tests = pd.read_csv(OUT / "tests.csv")
    return sites, tm, trusts, tests


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", nargs="?", default="draw", choices=("compute", "draw"))
    stage = parser.parse_args().stage
    parts = compute() if stage == "compute" or not (OUT / "tests.csv").exists() else load_cached()
    draw(*parts)
    write_values()
