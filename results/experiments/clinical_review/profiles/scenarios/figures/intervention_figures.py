"""Panels on interventions, free grid capacity and SHAP values (reports interventions_report.pdf and shap_supplement.pdf).

    .venv/bin/python intervention_figures.py [name ...]      writes out/int_<name>.pdf at print size
Data: hospital_extremes/{intervention_baseline,intervention_cooling,shap_models,shap_reaction}.py, estates/{intervention_effects,intervention_checks,shap_sites}.py.
"""

import sys
from pathlib import Path

from city_figures import NIGHT
from night import HOME, LABEL, LW, MODELS, TICK, F, N, mark, np, pd, title
from panels import COLD, HOT
from report_figures import BLACK, BLUE, GREY, dot, inside

INT, SHAP = HOME / "interventions", HOME / "shap"
KEEP = Path("/dev/shm/sense-extremes-1018/shap")


def forest(ax, labels, sets, step=0.3, ms=3.8):
    """Horizontal estimates with intervals; sets = list of (frame with value, lo, hi in the order of labels, colour, marker, filled)."""
    y = np.arange(len(labels))
    for q, (t, c, m, full) in enumerate(sets):
        yy = y + (q - (len(sets) - 1) / 2) * step
        ax.hlines(yy, t.lo, t.hi, color=c, lw=LW, zorder=3)
        mark(ax, t.value, yy, (c, m, full), ms=ms)
    ax.set(ylim=(len(labels) - 0.45, -0.55), yticks=y)
    ax.set_yticklabels(labels, linespacing=0.95)
    ax.tick_params(axis="y", length=0)


def steps():
    t = pd.read_csv(INT / "baseline_steps.csv").query("forecast == 'temperature' and from_day >= 0")
    names = ["0–3", "3–7", "7–14", "14–28", "28–56"]
    fig = F.figure(72.0, 46.0)
    ax = F.axes_mm(fig, 12.0, 9.5, 58.0, 32.5)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    for q, (lead, c, m) in enumerate(((7, BLACK, "s"), (1, BLUE, "o"))):
        s = t[t.lead.eq(lead)].sort_values("from_day")
        x = np.arange(5) + (q - 0.5) * 0.16
        ax.plot(x, 100 * s.share, color=c, lw=LW)
        ax.vlines(x, 100 * s.lo, 100 * s.hi, color=c, lw=LW)
        mark(ax, x, 100 * s.share, (c, m, True), ms=3.8)
    ax.set(
        xlim=(-0.4, 4.4),
        xticks=range(5),
        ylim=(-8, 80),
        yticks=[0, 20, 40, 60, 80],
        xlabel="Days since the change",
        ylabel="Change still missed by\nthe forecast (%)",
    )
    ax.set_xticklabels(names)
    ax.tick_params(axis="x", length=0)
    inside(ax, [dot(BLACK, "seven days ahead", "s"), dot(BLUE, "one day ahead")])
    title(ax, "Lasting changes in the level of demand")
    N.save(fig, "int_steps")


def equipment():
    t = pd.read_csv(INT / "equipment.csv").rename(columns={"effect": "value"})
    fig = F.figure(92.0, 46.0)
    rows = [
        ("one year", "same year"),
        ("two years", "within two years"),
        ("three years", "within three years"),
        ("before the change (placebo)", "year before (check)"),
    ]
    for k, (cause, text, lim, ticks) in enumerate(
        (
            ("led", "LED share, ten points more", (-1.7, 1.3), [-1, 0, 1]),
            ("pump_new", "First heat pump", (-14, 26), [-10, 0, 10, 20]),
        )
    ):
        ax = F.axes_mm(fig, 26.0 + 34.0 * k, 9.5, 30.0, 32.5)
        N.style_axis(ax)
        ax.axvline(0, **N.REFERENCE_LINE)
        s = (
            t[t.cause.eq(cause) & t.outcome.eq("electricity")]
            .set_index("design")
            .reindex([r for r, _ in rows])
        )
        forest(ax, [v for _, v in rows] if not k else [""] * 4, [(s, BLUE, "o", True)])
        ax.set(xlim=lim, xticks=ticks)
        title(ax, text)
    fig.text(
        59.0 / 92.0,
        1.4 / 46.0,
        "Change in electricity use (%)",
        ha="center",
        va="bottom",
        fontsize=LABEL,
    )
    N.save(fig, "int_equipment")


def cooling():
    t = (
        pd.read_csv(INT / "cooling.csv")
        .query("sample == 'without acute CHP'")
        .rename(columns={"difference": "value"})
    )
    kinds = [
        ("cooled share of the area", "area with cooling"),
        ("cooled or mechanically ventilated", "cooling or ventilation"),
        ("any air conditioning (share of buildings)", "buildings with any\nair conditioning"),
    ]
    out = [
        ("readings, daily mean", BLACK, "o"),
        ("error of the forecast without weather (day 3)", BLUE, "D"),
    ]
    fig = F.figure(80.0, 46.0)
    ax = F.axes_mm(fig, 32.0, 9.5, 46.0, 32.5)
    N.style_axis(ax)
    ax.axvline(0, **N.REFERENCE_LINE)
    forest(
        ax,
        [v for _, v in kinds],
        [
            (t[t.outcome.eq(o)].set_index("cooling").reindex([k for k, _ in kinds]), c, m, True)
            for o, c, m in out
        ],
    )
    ax.set(
        xlim=(-1.6, 4.2),
        xticks=[-1, 0, 1, 2, 3, 4],
        xlabel="Difference in the rise of demand (% per °C)",
    )
    inside(
        ax,
        [dot(BLACK, "meter readings"), dot(BLUE, "forecast as baseline", "D")],
        loc="center right",
        bbox_to_anchor=(1.0, 0.56),
    )
    title(ax, "Sites with cooling against sites without")
    N.save(fig, "int_cooling")


def grid():
    t = pd.read_csv(INT / "links.csv").rename(columns={"slope": "value"})
    t = t[t.outcome.eq("used") & t.trait.isin(["bad", "severe_rank", "age_rank"])]
    rows = [
        ("main", "all sites"),
        ("within trusts", "within trusts"),
        ("without CHP", "without CHP"),
        ("stricter check of the values", "stricter data check"),
        ("2022_23", "2022 to 2023"),
        ("2023_24", "2023 to 2024"),
        ("2024_25", "2024 to 2025"),
        ("2025_26", "2025 to 2026"),
        ("age only", "age only"),
        ("severe backlog only", "backlog only"),
    ]
    fig = F.figure(80.0, 56.0)
    ax = F.axes_mm(fig, 30.0, 9.5, 48.0, 42.5)
    N.style_axis(ax)
    ax.axvline(0, **N.REFERENCE_LINE)
    forest(
        ax,
        [v for _, v in rows],
        [(t.set_index("design").reindex([k for k, _ in rows]), BLUE, "o", True)],
    )
    ax.set(
        xlim=(-0.4, 2.4), xticks=[0, 1, 2], xlabel="Connection used, change for ten ranks (points)"
    )
    title(ax, "Older sites in worse condition")
    N.save(fig, "int_grid")


def room():
    t = pd.read_csv(INT / "room.csv")
    fig = F.figure(86.0, 56.0)
    ax = F.axes_mm(fig, 13.0, 9.5, 71.0, 42.5)
    N.style_axis(ax)
    for q, (g, _, c, m) in enumerate(
        (
            ("old and in bad condition", "old and in bad condition", NIGHT, "o"),
            ("newer or in better condition", "newer or in better condition", GREY, "s"),
        )
    ):
        s = t[t.group.eq(g)].sort_values("more_peak")
        x = s.more_peak + (q - 0.5) * 1.2
        ax.plot(x, s.too_small, color=c, lw=LW)
        ax.vlines(x, s.lo, s.hi, color=c, lw=LW)
        mark(ax, x, s.too_small, (c, m, True), ms=3.8)
    ax.set(
        xlim=(-3, 53),
        xticks=[0, 10, 20, 30, 40, 50],
        ylim=(0, 56),
        yticks=[0, 10, 20, 30, 40, 50],
        xlabel="Increase in the highest demand of the year (%)",
        ylabel="Sites above 95% of their\ngrid connection (%)",
    )
    inside(
        ax,
        [dot(NIGHT, "old and in bad condition"), dot(GREY, "newer or in better condition", "s")],
        loc="upper left",
    )
    title(ax, "Room for new equipment")
    N.save(fig, "int_room")


GROUPS = [
    ("meter readings", "meter readings"),
    ("time, weekday and lead time", "time and weekday"),
    ("bank holidays", "bank holidays"),
    ("temperature", "temperature"),
    ("irradiance", "irradiance"),
    ("humidity", "humidity"),
    ("wind", "wind"),
    ("rain", "precipitation"),
]


def predictors():
    fig = F.figure(168.0, 52.0)
    for k, (where, text) in enumerate(
        (("all", "All hours"), ("cold", "Cold hours"), ("hot", "Hot hours"))
    ):
        ax = F.axes_mm(fig, 25.0 + 48.0 * k, 9.5, 45.0, 38.0)
        N.style_axis(ax)
        sets = []
        for m in ("regression", "lightgbm"):
            t = pd.read_csv(SHAP / f"predictors_{m}_rich.csv")
            t = (
                t[t.level.eq("group") & t["where"].eq(where)]
                .set_index("name")
                .reindex([g for g, _ in GROUPS])
                .rename(columns={"mean_abs": "value"})
            )
            _, c, _, mk, full = MODELS[m]
            sets.append((t, c, mk, full))
        forest(ax, [v for _, v in GROUPS] if not k else [""] * 8, sets, 0.34, 3.6)
        ax.set_xscale("log")
        ax.set(xlim=(0.02, 60), xticks=[0.1, 1, 10])
        ax.set_xticklabels(["0.1", "1", "10"])
        ax.minorticks_off()
        title(ax, text)
        if not k:
            inside(
                ax,
                [
                    dot(
                        MODELS[m][1],
                        MODELS[m][0],
                        MODELS[m][3],
                        MODELS[m][1] if MODELS[m][4] else "white",
                    )
                    for m in ("regression", "lightgbm")
                ],
                loc="lower right",
            )
    fig.text(
        95.5 / 168.0,
        1.4 / 52.0,
        "Mean absolute SHAP value (% of mean demand)",
        ha="center",
        va="bottom",
        fontsize=LABEL,
    )
    N.save(fig, "int_predictors")


def inputs():
    t = pd.read_csv(SHAP / "inputs.csv").query(
        "outcome == 'daily mean' and sites == 'without acute CHP' and statistic == 'mean'"
    )
    names = [
        ("temperature", "temperature"),
        ("irradiance", "irradiance"),
        ("humidity", "humidity"),
        ("wind", "wind"),
        ("rain", "precipitation"),
    ]
    have = [m for m in MODELS if m in set(t.model)]
    fig = F.figure(110.0, 46.0)
    for k, (d, text) in enumerate(
        (("coldest 5%", "Coldest 5% of days"), ("hottest 5%", "Hottest 5% of days"))
    ):
        ax = F.axes_mm(fig, 20.0 + 45.5 * k, 9.5, 42.5, 32.5)
        N.style_axis(ax)
        ax.axvline(0, **N.REFERENCE_LINE)
        sets = [
            (
                t[t.model.eq(m) & t.days.eq(d)].set_index("input").reindex([n for n, _ in names]),
                MODELS[m][1],
                MODELS[m][3],
                MODELS[m][4],
            )
            for m in have
        ]
        forest(ax, [v for _, v in names] if not k else [""] * 5, sets, 0.25, 3.6)
        ax.set(xlim=(-3, 9.5), xticks=[-2, 0, 2, 4, 6, 8])
        title(ax, text)
        if k:
            inside(
                ax,
                [
                    dot(
                        MODELS[m][1],
                        MODELS[m][0],
                        MODELS[m][3],
                        MODELS[m][1] if MODELS[m][4] else "white",
                    )
                    for m in have
                ],
                loc="lower right",
            )
    fig.text(
        64.0 / 110.0,
        1.4 / 46.0,
        "Mean SHAP value (% of mean demand)",
        ha="center",
        va="bottom",
        fontsize=LABEL,
    )
    N.save(fig, "int_inputs")


def temperature():
    fig = F.figure(56.0, 46.0)
    ax = F.axes_mm(fig, 13.0, 9.5, 41.0, 32.5)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    for m in ("regression", "lightgbm"):
        with np.load(KEEP / f"rows_{m}_rich.npz") as z:
            names, c, T, g = [str(v) for v in z["names"]], z["c"], z["temp"], z["group"]
        k = [i for i, n in enumerate(names) if n.startswith(("temp", "degrees"))]
        v, keep = c[:, k].sum(1), g != 1
        b = np.arange(-2, 29, 2)
        i = np.digitize(T, b) - 1
        x, lo, mid, hi = [], [], [], []
        for q in range(len(b) - 1):
            s = v[keep & (i == q)]
            if len(s) >= 60:
                x.append(b[q] + 1)
                a, h, e = np.percentile(s, [25, 50, 75])
                lo.append(a), mid.append(h), hi.append(e)
        colour = MODELS[m][1]
        ax.fill_between(x, lo, hi, color=colour, alpha=0.18, lw=0)
        ax.plot(x, mid, color=colour, lw=LW)
    ax.set(
        xlim=(-2, 28),
        xticks=[0, 10, 20],
        ylim=(-3, 9),
        yticks=[-2, 0, 2, 4, 6, 8],
        xlabel="Forecast temperature (°C)",
        ylabel="SHAP value of temperature\n(% of mean demand)",
    )
    title(ax, "Temperature forecast")
    N.save(fig, "int_temperature")


def sites():
    t = pd.read_csv(SHAP / "sites.csv").rename(columns={"mean_abs": "value"})
    fig = F.figure(168.0, 50.0)
    for k, (target, text, unit) in enumerate(
        (
            ("electricity per area", "Electricity per floor area", "%"),
            ("heating per area", "Heating per floor area", "%"),
            ("share of the grid connection used", "Grid connection used", "points"),
        )
    ):
        s = t[t.target.eq(target)].sort_values("value", ascending=False).head(7)
        ax = F.axes_mm(fig, 27.0 + 55.5 * k, 9.5, 26.0, 36.0)
        N.style_axis(ax)
        names = [
            v.replace("people aged 75 or over nearby", "people aged 75\nor over nearby")
            .replace("medical equipment cost", "medical\nequipment cost")
            .replace("population density", "population\ndensity")
            .replace("deprivation nearby", "deprivation\nnearby")
            .replace("electricity per area", "electricity\nper area")
            for v in s.property
        ]
        forest(ax, names, [(s, BLUE, "o", True)])
        ax.set(
            xlim=(0, (14, 18, 6)[k]),
            xticks=([0, 5, 10], [0, 5, 10, 15], [0, 2, 4, 6])[k],
            xlabel=f"Mean absolute SHAP ({unit})",
        )
        title(ax, text)
        ax.texts[-1].set_x(-0.95)
    N.save(fig, "int_sites")


def led():
    t = pd.read_csv(SHAP / "led.csv").rename(columns={"percent_per_ten_points": "value"})
    fig = F.figure(80.0, 34.0)
    ax = F.axes_mm(fig, 34.0, 9.5, 44.0, 20.5)
    N.style_axis(ax)
    ax.axvline(0, **N.REFERENCE_LINE)
    forest(
        ax,
        [
            "SHAP value, all sites",
            "after installation,\none year",
            "after installation,\nthree years",
        ],
        [(t, BLUE, "o", True)],
    )
    ax.set(
        xlim=(-1.2, 0.8),
        xticks=[-1, -0.5, 0, 0.5],
        xlabel="Electricity use (% for ten points more LED)",
    )
    title(ax, "LED lights")
    N.save(fig, "int_led")


if __name__ == "__main__":
    todo = sys.argv[1:] or [
        "steps",
        "equipment",
        "cooling",
        "grid",
        "room",
        "predictors",
        "inputs",
        "temperature",
        "sites",
        "led",
    ]
    assert HOT and COLD and TICK
    for name in todo:
        globals()[name]()
        print(name)
