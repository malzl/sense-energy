"""Candidate panels: python figures.py [skill maps residuals deprivation surroundings]

skill         what neighbours and what the own trust add to a prediction from the controls     2 x 81 mm
maps          kriged heating fuel per m2 in two years, trust effect separated                  2 x 54 mm + key
residuals     residual demand: correlation with distance; gain from other sites by delay        81 + 81 mm
deprivation   nine hypotheses: change per standard deviation of deprivation                     88 + 76 mm
surroundings  deprivation of the own area and of the surroundings by site type                  81 mm
"""

import sys

import numpy as np
import pandas as pd
from base import HOME, OUT, ROOT, YEARS

FIG = HOME.parent / "figure_agent/current"
sys.path[:0] = [str(FIG), str(ROOT / "results/papers/clinical_forecasting/focused/figure_code")]
import _nature as N  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

N.OUT = OUT / "figures"
MM, INK = 1 / 25.4, "#000000"
NAMES = {
    "elec": "electricity per m²",
    "heat": "heating fuel per m²",
    "heat_steady": "heating fuel per m²",
    "load": "peak as share of capacity",
    "over": "overheating reported",
    "failure": "electrical failure reported",
    "backlog": "maintenance backlog per m²",
}
YEAR = {"2024_25": ("2024 to 2025", "#FFFFFF"), "2025_26": ("2025 to 2026", INK)}
BLUE, LIGHT = N.ROLE["foundation"], "#7DB8DE"


def figure(w, h):
    return plt.figure(figsize=(w * MM, h * MM))


def axes(fig, left, bottom, width, height):
    w, h = fig.get_size_inches() / MM
    return fig.add_axes([left / w, bottom / h, width / w, height / h])


def title(fig, text, left=0.0):
    w, h = fig.get_size_inches() / MM
    fig.text(left / w, 1 - 0.8 / h, text, ha="left", va="top", fontsize=N.FONT["label"])


def key(fig, handles, labels, left, y, **kw):
    w, h = fig.get_size_inches() / MM
    fig.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(left / w, y / h),
        frameon=False,
        ncol=kw.pop("ncol", len(labels)),
        **kw,
    )


def forest(ax, rows, x="estimate", lo="lo95", hi="hi95", dodge=0.17):
    """rows: list of (position, label, [(face, row), ...])"""
    for pos, _, marks in rows:
        shift = np.linspace(-dodge, dodge, len(marks)) if len(marks) > 1 else [0]
        for (style, r), s in zip(marks, shift, strict=True):
            ax.plot(
                [r[lo], r[hi]],
                [pos + s] * 2,
                color=style.get("mec", INK),
                lw=0.9,
                solid_capstyle="butt",
                zorder=3,
            )
            ax.plot(r[x], pos + s, ls="none", zorder=4, **style)
    ax.set_yticks([p for p, _, _ in rows], [n for _, n, _ in rows])
    ax.set_ylim(max(p for p, _, _ in rows) + 0.6, min(p for p, _, _ in rows) - 0.6)
    ax.tick_params(axis="y", length=0)
    N.style_axis(ax)


def dot(face, marker="D", edge=INK):
    return dict(marker=marker, ms=3.4, mfc=face, mec=edge, mew=0.8)


def years_key(fig, left, y=0.8, extra=()):
    h = [Line2D([], [], ls="none", **dot(f)) for _, f in YEAR.values()] + [e[0] for e in extra]
    key(fig, h, [n for n, _ in YEAR.values()] + [e[1] for e in extra], left, y)


def skill():
    s = pd.read_csv(OUT / "kriging_skill.csv")
    order = [
        k for k in ("elec", "heat_steady", "heat", "load", "over", "failure") if k in set(s.outcome)
    ]
    order = [k for k in order if k != "heat" or "heat_steady" not in order]
    panels = (
        ("neighbours", "Neighbours of other trusts", "trusts", "space"),
        ("trust", "Other sites of the same trust", "sites", "trust"),
    )
    sub = s[
        [(d, m) in {(p[2], p[3]) for p in panels} for d, m in zip(s.design, s.model, strict=True)]
    ]
    lim = (min(-12, sub.square_lo95.min() - 1), sub.square_hi95.max() + 2)
    for name, head, design, model in panels:
        fig = figure(81, 52)
        ax = axes(fig, 33, 12.5, 46, 34)
        rows = []
        for k, o in enumerate(order):
            marks = []
            for y in YEARS:
                r = s[s.outcome.eq(o) & s.year.eq(y) & s.design.eq(design) & s.model.eq(model)]
                if len(r):
                    marks.append((dot(YEAR[y][1]), r.iloc[0]))
            rows.append((k, NAMES[o], marks))
        forest(ax, rows, "square_gain", "square_lo95", "square_hi95")
        N.reference(ax, x=0)
        ax.set(xlim=lim, xlabel="Error removed (% of squared error)")
        title(fig, head)
        years_key(fig, 33)
        N.save(
            fig,
            f"kriging_{name}",
            data=sub[sub.model.eq(model)][
                ["outcome", "year", "sites", "groups", "square_gain", "square_lo95", "square_hi95"]
            ],
        )


def maps():
    import geopandas as gp
    from gp import fit, surface
    from kriging_skill import data
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm

    g = gp.read_file(ROOT / "code/data/geo/countries_uk.geojson").to_crs(27700)
    name = next(c for c in g if g[c].astype(str).eq("England").any())
    england = g[g[name].eq("England")].geometry.make_valid().union_all()
    step = 5.0
    e, n = np.meshgrid(np.arange(80, 660, step), np.arange(5, 660, step))
    p = gp.GeoSeries(gp.points_from_xy(1000 * e.ravel(), 1000 * n.ravel()), crs=27700)
    inside = p.within(england.buffer(4000)).to_numpy()
    levels = [-30, -20, -10, -5, 5, 10, 20, 30]
    cmap = plt.get_cmap("PRGn_r")
    norm = BoundaryNorm(levels, cmap.N, extend="both")
    for year in YEARS:
        _, y, X, xy, trust = data("heat_steady", year)
        m = fit(y, X, xy, trust, start=dict(range=200.0))
        head = f"Heating fuel, {YEAR[year][0]}"
        z = np.full(e.size, np.nan)
        z[inside] = 100 * np.expm1(surface(m, np.c_[e.ravel(), n.ravel()][inside])[0])
        fig = figure(54, 66)
        ax = axes(fig, 0.5, 0.5, 53, 60.5)
        im = ax.imshow(
            z.reshape(e.shape),
            origin="lower",
            extent=(80 - step / 2, 660 - step / 2, 5 - step / 2, 660 - step / 2),
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
            zorder=1,
        )
        shape = gp.GeoSeries([england], crs=27700).scale(0.001, 0.001, origin=(0, 0))
        from matplotlib.patches import PathPatch
        from matplotlib.path import Path

        polys = getattr(shape.iloc[0], "geoms", [shape.iloc[0]])
        path = Path.make_compound_path(
            *[Path(np.asarray(q.exterior.coords)) for q in polys if q.area > 5]
        )
        im.set_clip_path(PathPatch(path, transform=ax.transData))
        shape.boundary.plot(ax=ax, color="#1A1A1A", linewidth=0.45, zorder=3)
        ax.set(xlim=(80, 660), ylim=(0, 660), aspect="equal")
        ax.axis("off")
        title(fig, head, 1.0)
        N.save(
            fig,
            f"map_heat_{year}",
            data=pd.DataFrame(
                dict(x_km=e.ravel()[inside], y_km=n.ravel()[inside], pct=z[inside])
            ).round(2),
        )
    fig = figure(108, 9)
    cb = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        cax=axes(fig, 14, 6.6, 80, 1.8),
        orientation="horizontal",
        ticks=levels,
        extendfrac=0.08,
    )
    cb.set_label(
        "Heating fuel per m², difference explained by place (%)",
        fontsize=N.FONT["label"],
        labelpad=1.5,
    )
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=N.FONT["tick"], length=1.5, width=0.5, pad=1)
    N.save(fig, "map_heat_key")


def residuals():
    c = pd.read_csv(OUT / "residual_correlation.csv")
    c = c[c.weather.eq("temperature") & c.lag_hours.eq(0) & c.pair.eq("other trust")]
    fig = figure(81, 52)
    ax = axes(fig, 13, 16, 65.5, 30.5)
    for scale, color, style in (("half-hour", LIGHT, "-"), ("day", BLUE, "-")):
        d = c[c.scale.eq(scale)].sort_values("km")
        ax.fill_between(d.km, d.lo95, d.hi95, color=color, alpha=N.BAND_ALPHA, lw=0)
        ax.plot(
            d.km,
            d.correlation,
            style,
            color=color,
            lw=N.LW["primary"],
            marker="D",
            ms=3,
            mec="#FFFFFF",
            mew=0.35,
        )
    N.reference(ax, y=0)
    N.style_axis(ax)
    ax.set(
        xlim=(0, 300),
        ylim=(-0.05, 0.2),
        yticks=[0, 0.05, 0.1, 0.15, 0.2],
        xlabel="Distance between two sites (km)",
        ylabel="Correlation",
    )
    title(fig, "Residual demand at sites of different trusts")
    key(
        fig,
        [Line2D([], [], color=k, lw=1.25) for k in (LIGHT, BLUE)],
        ["half-hours", "daily means"],
        13,
        0.8,
    )
    N.save(
        fig,
        "residual_distance",
        data=c[["scale", "km_from", "km_to", "km", "pairs", "correlation", "lo95", "hi95"]],
    )

    f = pd.read_csv(OUT / "residual_forecast.csv")
    f = f[f.weather.eq("temperature") & f.scale.eq("half-hour") & f.against.eq("own")]
    fig = figure(81, 52)
    ax = axes(fig, 13, 16, 65.5, 30.5)
    show = (
        ("own +past", "until the last own reading", "#8A8A8A", (0, (3, 1.5))),
        ("own +now", "at the same moment", BLUE, "-"),
    )
    for model, _, color, style in show:
        d = f[f.model.eq(model)].sort_values("delay_hours")
        ax.fill_between(d.delay_hours, d.lo95, d.hi95, color=color, alpha=N.BAND_ALPHA, lw=0)
        ax.plot(
            d.delay_hours,
            d.estimate,
            ls=style,
            color=color,
            lw=N.LW["primary"],
            marker="D",
            ms=3,
            mec="#FFFFFF",
            mew=0.35,
        )
    N.reference(ax, y=0)
    N.style_axis(ax)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 3, 6, 12, 24, 48, 168], ["0.5", "1", "3", "6", "12", "24", "48", "168"])
    ax.minorticks_off()
    ax.set(
        xlim=(0.42, 200),
        ylim=(-3, 7),
        xlabel="Time since the last own reading (hours)",
        ylabel="Error removed (%)",
    )
    title(fig, "Gain from the readings of all other sites")
    key(
        fig,
        [Line2D([], [], color=k, lw=1.25, ls=s) for _, _, k, s in show],
        [n for _, n, _, _ in show],
        13,
        0.8,
    )
    N.save(
        fig,
        "residual_gain",
        data=f[f.model.isin(["own +past", "own +now"])][
            ["delay_hours", "model", "estimate", "lo95", "hi95"]
        ],
    )


def deprivation():
    t = pd.read_csv(OUT / "deprivation_tests.csv")
    within = dict(marker="D", ms=3.4, mfc="#8A8A8A", mec="#8A8A8A", mew=0.8)
    for name, tests, label, wide, left, head in (
        (
            "percent",
            ("H1", "H2", "H6", "H4"),
            "Difference per standard deviation (%)",
            88,
            34,
            "Deprivation within 5 km: energy, capacity, backlog",
        ),
        (
            "odds",
            ("H3", "H5"),
            "Odds ratio per standard deviation",
            80,
            34,
            "Deprivation within 5 km: reported events",
        ),
    ):
        height = 14.0 + 7.6 * len(tests) + 7
        fig = figure(wide, height)
        ax = axes(fig, left, 12.5, wide - left - 3, height - 12.5 - 5.5)
        rows = []
        for k, h in enumerate(tests):
            d = t[t.test.eq(h)]
            pick = lambda y, v: d[d.year.eq(y) & d.version.eq(v)].iloc[0]  # noqa: E731, B023
            rows.append(
                (
                    k,
                    NAMES[d.outcome.iloc[0]],
                    [(dot(YEAR[y][1]), pick(y, "primary")) for y in YEARS]
                    + [(within, pick("2024_25", "within"))],
                )
            )
        forest(ax, rows, "effect", dodge=0.24)
        N.reference(ax, x=0 if name == "percent" else 1)
        if name == "odds":
            ax.set_xscale("log")
            ax.set_xticks([0.5, 0.7, 1, 1.4, 2], ["0.5", "0.7", "1", "1.4", "2"])
            ax.minorticks_off()
            ax.set_xlim(0.5, 2.1)
        ax.set_xlabel(label)
        title(fig, head)
        years_key(
            fig,
            8 if name == "percent" else 4,
            extra=[(Line2D([], [], ls="none", **within), "within a trust")],
        )
        N.save(
            fig,
            f"deprivation_{name}",
            data=t[t.test.isin(tests) & t.version.isin(["primary", "within"])],
        )


def surroundings():
    from base import PRIVATE
    from neighbourhood import AREAS

    d = pd.read_parquet(PRIVATE / "places_neighbourhood.parquet")
    d = d[d.type.ne("metered only")]
    d["group"] = d.type.map(
        {
            "acute": "acute",
            "community": "other inpatient",
            "mental health": "other inpatient",
            "non-inpatient": "other clinical",
        }
    )
    a = pd.read_parquet(AREAS)
    mean = np.average(a.imd, weights=a.population)
    at = dict(own="own area", **{f"{r}km": f"{r} km" for r in (2, 5, 10)})
    fig = figure(81, 56)
    ax = axes(fig, 13, 16, 65.5, 34.5)
    rows = []
    for q, g in enumerate(N.GROUP3_ORDER):
        s = d[d.group.eq(g)]
        code, u = pd.factorize(s.trust_code)
        W = np.r_[
            [np.ones(len(s))], np.random.default_rng(5).exponential(size=(1999, len(u)))[:, code]
        ]
        for k, v in enumerate(at):
            b = (W @ s[f"imd_{v}"].to_numpy()) / W.sum(1)
            lo, hi = np.percentile(b[1:], [2.5, 97.5])
            x = k + 0.22 * (q - 1)
            ax.plot([x, x], [lo, hi], color=N.GROUP3[g], lw=0.9, solid_capstyle="butt")
            ax.plot(
                x,
                b[0],
                ls="none",
                marker=N.GROUP3_MARKER[g],
                ms=4 * N.MARKER_SCALE[N.GROUP3_MARKER[g]],
                color=N.GROUP3[g],
                mec="#FFFFFF",
                mew=0.35,
            )
            rows.append(
                dict(group=g, place=at[v], sites=len(s), trusts=len(u), mean=b[0], lo95=lo, hi95=hi)
            )
    N.reference(ax, y=mean)
    N.style_axis(ax)
    ax.set_xticks(range(len(at)), at.values())
    ax.set(
        xlim=(-0.5, 3.5),
        ylim=(18, 30),
        yticks=range(18, 31, 2),
        xlabel="Area around the site",
        ylabel="Deprivation score",
    )
    title(fig, "Deprivation at hospitals and in their surroundings")
    h = [
        Line2D(
            [],
            [],
            ls="none",
            marker=N.GROUP3_MARKER[g],
            ms=4 * N.MARKER_SCALE[N.GROUP3_MARKER[g]],
            color=N.GROUP3[g],
            mec="#FFFFFF",
            mew=0.35,
        )
        for g in N.GROUP3_ORDER
    ]
    key(
        fig,
        [*h, Line2D([], [], **{k: v for k, v in N.REFERENCE_LINE.items() if k != "zorder"})],
        [*N.GROUP3_ORDER, "England"],
        1,
        0.8,
        columnspacing=0.9,
    )
    N.save(fig, "surroundings_deprivation", data=pd.DataFrame(rows).assign(england=mean).round(3))


if __name__ == "__main__":
    for k in sys.argv[1:] or ("skill", "maps", "residuals", "deprivation", "surroundings"):
        globals()[k]()
