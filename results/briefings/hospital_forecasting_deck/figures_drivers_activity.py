"""Daily hospital activity and electricity import: six hypotheses (drivers thread, 2026-12-09).

Reads the frozen results of code/scripts/drivers/activity/analysis.py (results/experiments/
drivers/activity/): tests.csv, shift_nulls.csv, trust_days.parquet, test_days.csv,
trust_months_dm01.csv, trusts.csv and summary.json. No fitting beyond the demeaning needed to
draw within-trust scatters.

explain    one acute trust in one winter: G&A beds occupied and import, each against its usual
           level (same weekday 1-3 weeks either side); the test asks whether they move together
daily      H1-H3: (a) import against usual by tenth of the occupancy deviation, trust, weekday
           and month effects and weather removed; (b) the import change on a day one standard
           deviation busier than usual, for six activity measures, with the 28-day placebo
forecast   H4-H6: (a) Chronos-3 Large absolute error on winter test days against the absolute
           occupancy deviation; (b) monthly import against MRI tests within trusts; (c) test-year
           CRPS across trusts against KH03 2025-26 G&A occupancy

Trusts, sites and postcodes are not named. Intervals: 3,999 draws of whole trusts.
Writes figures/drivers_activity_{explain,daily,forecast}.pdf (+ _data.csv) and
drivers_activity_values.tex (macros \\Da...).
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "code/scripts/drivers/activity"))
import figures_explain_benchmark as fx  # noqa: E402
from analysis import _codes, _demean  # noqa: E402

style = fx.style
RES = ROOT / "results/experiments/drivers/activity"
VALUES = {}
MINUS = "−"
POINT = style.BLUE
PLACEBO = style.MID_GREY


def value(name, text):
    assert name.isalpha(), name
    VALUES["Da" + name] = text


def tex_signed(x, digits=2):
    x = round(float(x), digits) + 0.0
    return f"{x:+.{digits}f}".replace("-", "$-$")


def signed(x, digits=2):
    return f"{x:+.{digits}f}".replace("-", MINUS)


def load():
    tests = pd.read_csv(RES / "tests.csv")
    nulls = pd.read_csv(RES / "shift_nulls.csv")
    days = pd.read_parquet(RES / "trust_days.parquet")
    test_days = pd.read_csv(RES / "test_days.csv", parse_dates=["day"])
    dm = pd.read_csv(RES / "trust_months_dm01.csv", parse_dates=["month"])
    trusts = pd.read_csv(RES / "trusts.csv")
    summary = json.loads((RES / "summary.json").read_text())
    return tests, nulls, days, test_days, dm, trusts, summary


def row(tests, hyp, label):
    t = tests[(tests.hypothesis == hyp) & (tests.label == label)]
    assert len(t) == 1, (hyp, label)
    return t.iloc[0]


def null_row(nulls, hyp, label):
    t = nulls[(nulls.hypothesis == hyp) & (nulls.label == label)]
    assert len(t) == 1, (hyp, label)
    return t.iloc[0]


def residual(frame, cols, fe):
    """Columns with the fixed effects removed (alternating projections)."""
    m = _demean(frame[cols].to_numpy(float), _codes(frame, fe))
    return pd.DataFrame(m, columns=cols, index=frame.index)


def _note(ax, text):
    ax.text(0.0, 1.03, text, transform=ax.transAxes, fontsize=5.8, va="bottom", color=style.ASH)


def _zero(ax, horizontal=True):
    (ax.axhline if horizontal else ax.axvline)(0, color=style.ASH, lw=0.6, ls="--")


def _fit_line(ax, x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    b = np.polyfit(x[ok], y[ok], 1)
    xs = np.linspace(np.nanquantile(x[ok], 0.01), np.nanquantile(x[ok], 0.99), 20)
    ax.plot(xs, np.polyval(b, xs), color=style.CHARCOAL, lw=0.9)


# ------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------


def explain(days):
    """One acute trust in one winter (the trust-winter with most complete days)."""
    d = days.dropna(subset=["occ_dev", "dev_y"])
    d = d[d.dev_y.abs() <= 25]
    pick = d.groupby(["ods_code", "winter"]).size().idxmax()
    g = d[(d.ods_code == pick[0]) & (d.winter == pick[1])].sort_values("date")
    line = g.set_index("date").reindex(pd.date_range(g.date.min(), g.date.max(), freq="D"))
    fig = fx.new_figure()
    for k, (col, label, head) in enumerate(
        (
            ("occ_dev", "Beds occupied against usual (%)", "a   General and acute beds occupied"),
            ("dev_y", "Import against usual (%)", "b   Electricity import, same trust and days"),
        )
    ):
        x0 = 0.075 + 0.51 * k
        ax = fig.add_axes([x0, 0.24, 0.38, 0.62])
        ax.plot(line.index, line[col], color=POINT, lw=0.9, marker="o", ms=1.8)
        _zero(ax)
        ax.set_ylabel(label)
        ax.grid(axis="y")
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
        sd = g[col].std()
        _note(ax, f"Standard deviation {sd:.1f}%; gaps: holidays and missing days")
        fx.heading(fig, 0.005 + 0.505 * k, head)
    fx.save(fig, "drivers_activity_explain", "Occupancy and import against usual, one trust")
    g[["date", "occ_dev", "dev_y"]].to_csv(
        HERE / "figures/drivers_activity_explain_data.csv", index=False
    )
    value("ExampleDays", f"{len(g)}")
    value("ExampleOccSd", f"{g.occ_dev.std():.1f}")
    value("ExampleImportSd", f"{g.dev_y.std():.1f}")
    value("ExampleWinter", f"{int(pick[1])}--{int(pick[1]) + 1 - 2000:02d}")
    value("ExampleCorr", tex_signed(g[["occ_dev", "dev_y"]].corr().iloc[0, 1], 2))


MEASURES = (
    ("G&A beds occupied", "H1", "G&A occupancy, sites without CHP", "occupancy 28 days later"),
    ("Adult critical care occupied", "H1", "adult critical care occupancy", None),
    ("Escalation beds open", "H2", "escalation beds open (% of core)", "escalation 28 days later"),
    ("Norovirus bed closures", "H2", "D&V closures (% of G&A beds)", "D&V 28 days later"),
    ("Flu patients in beds", "H3", "flu beds (% of G&A beds), winters", "flu beds 28 days later"),
    (
        "COVID-19 patients in beds",
        "H3",
        "COVID-19 beds (% of G&A beds), year-round",
        "COVID-19 beds 28 days later",
    ),
)


def daily(tests, days):
    fig = fx.new_figure()
    # (a) binned import deviation by tenth of the occupancy deviation, effects removed
    d = days.dropna(subset=["occ_dev", "dev_y", "d_hdd", "d_cdd", "d_solar"])
    d = d[d.dev_y.abs() <= 25].copy()
    d["dow"] = d.date.dt.dayofweek
    d["ym"] = d.date.dt.strftime("%Y-%m")
    r = residual(d, ["dev_y", "occ_dev", "d_hdd", "d_solar"], ("ods_code", "dow", "ym"))
    w = r[["d_hdd", "d_solar"]].to_numpy()
    beta, *_ = np.linalg.lstsq(w, r.dev_y.to_numpy(), rcond=None)
    r["y_adj"] = r.dev_y - w @ beta
    r["bin"] = pd.qcut(r.occ_dev, 10, labels=False)
    b = r.groupby("bin").agg(
        x=("occ_dev", "mean"), y=("y_adj", "mean"), se=("y_adj", "sem"), n=("y_adj", "size")
    )
    ax = fig.add_axes([0.075, 0.24, 0.36, 0.62])
    ax.errorbar(b.x, b.y, yerr=1.96 * b.se, fmt="o", ms=3, color=POINT, lw=0.8, capsize=0)
    _zero(ax)
    ax.set_xlabel("Beds occupied against usual (%)")
    ax.set_ylabel("Import against usual (%)")
    ax.grid(axis="y")
    p = row(tests, "H1", "G&A occupancy, sites without CHP")
    _note(
        ax,
        f"Slope {signed(p.slope)} % for each 1% ({signed(p.lo)} to {signed(p.hi)}), "
        f"{int(p.n):,} trust-days",
    )
    fx.heading(fig, 0.005, "a   Import by tenth of the occupancy deviation")
    b.to_csv(HERE / "figures/drivers_activity_daily_bins_data.csv")

    # (b) one-standard-deviation day for each measure, with the 28-day placebo
    ax = fig.add_axes([0.66, 0.24, 0.32, 0.62])
    rows = []
    for k, (name, hyp, label, placebo) in enumerate(MEASURES):
        t = row(tests, hyp, label)
        y = len(MEASURES) - 1 - k
        ax.errorbar(
            t.slope * t.sd_x,
            y + 0.12,
            xerr=[[t.slope * t.sd_x - t.lo * t.sd_x], [t.hi * t.sd_x - t.slope * t.sd_x]],
            fmt="o",
            ms=3,
            color=POINT,
            lw=0.9,
            capsize=0,
        )
        rows.append(
            dict(
                measure=name,
                kind="same day",
                est=t.slope * t.sd_x,
                lo=t.lo * t.sd_x,
                hi=t.hi * t.sd_x,
                sd=t.sd_x,
            )
        )
        if placebo:
            q = row(tests, hyp, placebo)
            ax.errorbar(
                q.slope * t.sd_x,
                y - 0.12,
                xerr=[[q.slope * t.sd_x - q.lo * t.sd_x], [q.hi * t.sd_x - q.slope * t.sd_x]],
                fmt="o",
                ms=2.6,
                color=PLACEBO,
                lw=0.8,
                capsize=0,
            )
            rows.append(
                dict(
                    measure=name,
                    kind="28 days later",
                    est=q.slope * t.sd_x,
                    lo=q.lo * t.sd_x,
                    hi=q.hi * t.sd_x,
                    sd=t.sd_x,
                )
            )
    ax.set_yticks(range(len(MEASURES)))
    ax.set_yticklabels([m[0] for m in MEASURES][::-1])
    _zero(ax, horizontal=False)
    ax.set_xlabel("Import change, day one SD busier (%)")
    ax.grid(axis="x")
    ax.plot([], [], "o", color=POINT, ms=3, label="same day")
    ax.plot([], [], "o", color=PLACEBO, ms=2.6, label="placebo: 28 days later")
    fig.legend(loc="lower center", bbox_to_anchor=(0.78, -0.02), ncol=2, frameon=False, fontsize=6)
    fx.heading(fig, 0.45, "b   Six activity measures, one standard deviation each")
    fx.save(fig, "drivers_activity_daily", "Daily hospital activity and import")
    pd.DataFrame(rows).to_csv(HERE / "figures/drivers_activity_daily_data.csv", index=False)


def forecast(tests, test_days, dm, trusts):
    fig = fx.new_figure()
    # (a) H4: absolute error against absolute occupancy deviation, winter test days
    ax = fig.add_axes([0.06, 0.24, 0.25, 0.62])
    d = test_days.dropna(subset=["abs_occ", "abs_e"])
    ax.scatter(d.abs_occ, d.abs_e, s=7, color=POINT, alpha=0.7, lw=0)
    _fit_line(ax, d.abs_occ.to_numpy(), d.abs_e.to_numpy())
    ax.set_xlabel("Occupancy distance from usual (%)")
    ax.set_ylabel("Absolute error, Chronos-3 Large (%)")
    ax.grid(axis="y")
    t = row(tests, "H4", "|error| vs |occupancy deviation|")
    _note(ax, f"{signed(t.slope)} for each 1% ({signed(t.lo)} to {signed(t.hi)})")
    fx.heading(fig, 0.0, "a   Winter test days, one day ahead")

    # (b) H5: monthly import against MRI tests, both within trusts
    ax = fig.add_axes([0.395, 0.24, 0.25, 0.62])
    m = dm.dropna(subset=["log_kwh", "log_mri", "hdd", "cdd"]).copy()
    m["ym"] = m.month.dt.strftime("%Y-%m")
    r = residual(m, ["log_kwh", "log_mri"], ("ods_code", "ym"))
    ax.scatter(100 * r.log_mri, 100 * r.log_kwh, s=7, color=POINT, alpha=0.7, lw=0)
    _fit_line(ax, 100 * r.log_mri.to_numpy(), 100 * r.log_kwh.to_numpy())
    _zero(ax)
    ax.set_xlabel("MRI tests against trust's usual (%)")
    ax.set_ylabel("Import against usual (%)")
    ax.grid(axis="y")
    t = row(tests, "H5", "MRI tests (elasticity)")
    _note(
        ax,
        f"{signed(10 * t.slope, 1)}% for each 10% more ({signed(10 * t.lo, 1)} to {signed(10 * t.hi, 1)})",
    )
    fx.heading(fig, 0.335, "b   MRI tests, monthly, within trusts")

    # (c) H6: test-year CRPS across trusts against KH03 2025-26 occupancy
    ax = fig.add_axes([0.73, 0.24, 0.25, 0.62])
    c = trusts.dropna(subset=["kh03_2526", "ncrps"])
    ax.scatter(c.kh03_2526, c.ncrps, s=9, color=POINT, alpha=0.8, lw=0)
    _fit_line(ax, c.kh03_2526.to_numpy(), c.ncrps.to_numpy())
    ax.set_xlabel("G&A beds occupied, 2025/26 (%)")
    ax.set_ylabel("Site-scaled CRPS, test year (%)")
    ax.grid(axis="y")
    t = row(tests, "H6", "CRPS across trusts vs kh03_2526 occupancy")
    _note(ax, f"{signed(t.slope)} for each 5 points ({signed(t.lo)} to {signed(t.hi)})")
    fx.heading(fig, 0.67, "c   Fuller trusts, test year")
    fx.save(fig, "drivers_activity_forecast", "Activity, forecast error and imaging")
    pd.concat(
        [
            d[["ods_code", "day", "abs_occ", "abs_e"]].assign(panel="a"),
            pd.DataFrame({"mri_dev": 100 * r.log_mri, "import_dev": 100 * r.log_kwh}).assign(
                panel="b"
            ),
            c[["kh03_2526", "ncrps"]].assign(panel="c"),
        ]
    ).drop(columns=["ods_code"]).to_csv(
        HERE / "figures/drivers_activity_forecast_data.csv", index=False
    )


# ------------------------------------------------------------------------------------------
# Slide values
# ------------------------------------------------------------------------------------------


def values(tests, nulls, days, test_days, dm, trusts, summary):
    def put(tag, r, scale=1.0, digits=2):
        value(tag, tex_signed(r.slope * scale, digits))
        value(tag + "Lo", tex_signed(r.lo * scale, digits))
        value(tag + "Hi", tex_signed(r.hi * scale, digits))
        if np.isfinite(r.dk_lo):
            value(tag + "DkLo", tex_signed(r.dk_lo * scale, digits))
            value(tag + "DkHi", tex_signed(r.dk_hi * scale, digits))
        value(tag + "N", f"{int(r.n):,}".replace(",", "{,}"))
        value(tag + "Trusts", f"{int(r.trusts)}")

    def sd_day(tag, r, digits=2):
        value(tag + "Sd", f"{r.sd_x:.1f}")  # a percentage: one decimal
        value(tag + "SdDay", tex_signed(r.slope * r.sd_x, digits))
        value(tag + "SdDayLo", tex_signed(r.lo * r.sd_x, digits))
        value(tag + "SdDayHi", tex_signed(r.hi * r.sd_x, digits))

    def put_null(tag, r):
        value(tag + "NullLo", tex_signed(r.null_lo))
        value(tag + "NullHi", tex_signed(r.null_hi))
        value(tag + "NullP", f"{r.p_value:.2f}")
        value(tag + "Shifts", f"{int(r.shifts)}")

    occ = row(tests, "H1", "G&A occupancy, sites without CHP")
    put("Occ", occ)
    sd_day("Occ", occ)
    put("OccPlacebo", row(tests, "H1", "occupancy 28 days later"))
    put("OccOther", row(tests, "H1", "another trust's occupancy, same day"))
    put("OccAcute", row(tests, "H1", "acute inpatient sites without CHP"))
    put("OccDate", row(tests, "H1", "date fixed effects"))
    put("OccAll", row(tests, "H1", "all sites incl. CHP, trimmed"))
    put("OccUntrimmed", row(tests, "H1", "untrimmed"))
    put("OccLag", row(tests, "H1", "previous day's occupancy"))
    cc = row(tests, "H1", "adult critical care occupancy")
    put("Cc", cc, digits=3)
    sd_day("Cc", cc)
    put("OccSeason", row(tests, "H1", "without 15 Dec to 7 Jan"))
    for winter, tag in ((2022, "A"), (2023, "B"), (2024, "C"), (2025, "D")):
        label = f"winter {winter}-{winter + 1 - 2000}"
        for suffix, extra in (("", ""), ("Season", " without 15 Dec to 7 Jan")):
            t = tests[(tests.hypothesis == "H1") & (tests.label == label + extra)]
            if len(t):
                put("Winter" + tag + suffix, t.iloc[0])
    put_null("Occ", null_row(nulls, "H1", "G&A occupancy"))

    esc = row(tests, "H2", "escalation beds open (% of core)")
    put("Esc", esc)
    sd_day("Esc", esc)
    dv = row(tests, "H2", "D&V closures (% of G&A beds)")
    put("Dv", dv)
    sd_day("Dv", dv)
    put("EscPlacebo", row(tests, "H2", "escalation 28 days later"))
    put("DvPlacebo", row(tests, "H2", "D&V 28 days later"))
    put("EscDate", row(tests, "H2", "escalation, date fixed effects"))
    put("DvDate", row(tests, "H2", "D&V, date fixed effects"))
    put("DvAny", row(tests, "H2", "any D&V closure (day vs usual share)"))
    put_null("Esc", null_row(nulls, "H2", "escalation beds"))
    put_null("Dv", null_row(nulls, "H2", "D&V closures"))

    cov = row(tests, "H3", "COVID-19 beds (% of G&A beds), year-round")
    put("Covid", cov)
    sd_day("Covid", cov)
    flu = row(tests, "H3", "flu beds (% of G&A beds), winters")
    put("Flu", flu)
    sd_day("Flu", flu)
    put("CovidPlacebo", row(tests, "H3", "COVID-19 beds 28 days later"))
    put("CovidOther", row(tests, "H3", "another trust's COVID-19 beds, same day"))
    put("CovidDate", row(tests, "H3", "COVID-19 beds, date fixed effects"))
    put("CovidSeason", row(tests, "H3", "COVID-19 beds without 15 Dec to 7 Jan"))
    put("CovidAdm", row(tests, "H3", "COVID-19 admissions (% of G&A beds)"))
    put("CovidAcute", row(tests, "H3", "COVID-19 beds, acute sites without CHP"))
    put("FluPlacebo", row(tests, "H3", "flu beds 28 days later"))
    put("FluDate", row(tests, "H3", "flu beds, date fixed effects"))
    put("FluRegion", row(tests, "H3", "regional flu admission rate (weekly, per 100,000)"))
    put_null("Covid", null_row(nulls, "H3", "COVID-19 beds"))
    put_null("Flu", null_row(nulls, "H3", "flu beds"))
    for year, tag in ((2023, "A"), (2024, "B"), (2025, "C"), (2026, "D")):
        t = tests[(tests.hypothesis == "H3") & (tests.label == f"COVID-19 beds, {year}")]
        if len(t):
            put("CovidYear" + tag, t.iloc[0])

    put("TestOcc", row(tests, "H4", "|error| vs |occupancy deviation|"), digits=2)
    put("TestOccCrps", row(tests, "H4", "CRPS vs |occupancy deviation|"))
    put("TestOccSigned", row(tests, "H4", "signed error vs occupancy deviation"))
    put("TestOccLag", row(tests, "H4", "|error| vs previous day's |deviation|"))
    put("TestCovid", row(tests, "H4", "|error| vs |COVID-19 beds deviation|, test year"))
    put("TestCovidCrps", row(tests, "H4", "CRPS vs |COVID-19 beds deviation|, test year"))
    put_null("TestOcc", null_row(nulls, "H4", "|error| vs |occupancy deviation|"))
    put_null("TestCovid", null_row(nulls, "H4", "|error| vs |COVID-19 beds deviation|"))

    put("Mri", row(tests, "H5", "MRI tests (elasticity)"), scale=10, digits=1)
    put("Ct", row(tests, "H5", "CT tests (elasticity)"), scale=10, digits=1)
    put("AllTests", row(tests, "H5", "all DM01 tests"), scale=10, digits=1)
    put(
        "Audiology",
        row(tests, "H5", "audiology assessments (negative control)"),
        scale=10,
        digits=1,
    )
    put("MriAll", row(tests, "H5", "MRI tests, all sites incl. CHP"), scale=10, digits=1)
    put("CtAll", row(tests, "H5", "CT tests, all sites incl. CHP"), scale=10, digits=1)
    put("MriKwh", row(tests, "H5", "kWh for each extra MRI exam"), digits=0)
    put("CtKwh", row(tests, "H5", "kWh for each extra CT exam"), digits=0)

    put("Kh", row(tests, "H6", "CRPS across trusts vs kh03_2526 occupancy"))
    put("KhSitrep", row(tests, "H6", "CRPS across trusts vs sitrep_2526 occupancy"))
    put("KhOld", row(tests, "H6", "CRPS across trusts vs kh03_2324 occupancy"))
    put("KhMonthly", row(tests, "H6", "monthly CRPS within trusts vs month's occupancy"))
    kh = trusts.dropna(subset=["kh03_2526"])
    value("KhMin", f"{kh.kh03_2526.min():.0f}")
    value("KhMax", f"{kh.kh03_2526.max():.0f}")

    s = summary["daily"]
    value("Trusts", f"{s['trusts']}")
    value("TrustDays", f"{s['trust_days']:,}".replace(",", "{,}"))
    value("DroppedShare", f"{100 * s['dropped_share']:.1f}")
    value("WinterTrustDays", f"{s['winter_trust_days_with_occupancy']:,}".replace(",", "{,}"))
    value("OccSdAll", f"{s['occ_dev_sd']:.1f}")
    value("ImportSd", f"{s['dev_y_sd']:.1f}")
    value("AcuteTrusts", f"{s['acute_only_trusts']}")
    t = summary["test_days"]
    value("TestTrustDays", f"{t['with_occupancy']}")
    value("TestTrusts", f"{t['trusts_with_occupancy']}")
    m = summary["dm01"]
    value("DmTrustMonths", f"{m['trust_months']}")
    value("DmTrusts", f"{m['trusts']}")
    value("MriPerDay", f"{m['mri_per_day_median']:.0f}")
    value("KhTrusts", f"{summary['cross_section']['trusts_kh03']}")


def write_values():
    lines = ["% Written by figures_drivers_activity.py; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(VALUES.items())]
    (HERE / "drivers_activity_values.tex").write_text("\n".join(lines) + "\n")
    print("wrote drivers_activity_values.tex with", len(VALUES), "values")


if __name__ == "__main__":
    tests, nulls, days, test_days, dm, trusts, summary = load()
    explain(days)
    daily(tests, days)
    forecast(tests, test_days, dm, trusts)
    values(tests, nulls, days, test_days, dm, trusts, summary)
    write_values()
