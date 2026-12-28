"""Fig. 1d: which models, which information, and how forecasts are verified.

Three blocks, left to right; no titles (the caption names them).

Models (left): model families only, in the role colours of the draft (``_nature.ROLE``) as tinted
group rows with a colour stripe, as in the original panel d. Two headings separate estimation on
earlier hospital records from pretrained models that receive a site's meter history at issue.
Ridge regression belongs to the comparisons with information from other sites. Variants and
context lengths stay in the benchmark table.

Information (middle): one row per kind of information, drawn as a small mark of that data
(no table of inputs). Rows 1-4 are the main day-ahead comparison on matched targets (grey stripe
spanning them): meter history, bank holidays, typical seasonal temperature, daily temperature
forecast; the last two are alternatives (both with the calendar). Rows 5 and 6 are separate
comparisons with their own stripes: earlier visits (2024 LightGBM exercise, 31 sites in 15
trusts) and other sites (earlier readings and errors). Marks:
  1 the observed readings of the example in c (ten days);
  2 the seven test-period bank holidays on a line spanning the test period;
  3 a 31-day centred mean of 4 (illustrative of a smooth seasonal curve; the analysis used the
    same half-hour and calendar window in other years);
  4 the daily median across sites of the day-ahead ECMWF control forecast of daily mean 2-m
    temperature, test period 1 June 2025-8 May 2026 (``focused/figure_code/out/weather_year_data.csv``);
  5 daily footfall steps, 20 May-2 June 2024, median of 15 sites (activity_fortnight.csv);
  6 a schematic target site linked to neighbouring sites (no positions or values).

Verification (right): the forecast for Tuesday 7 October 10:30 from c as a distribution function
over all 103 levels, with the observation as a step; the shaded gap is what the continuous ranked
probability score integrates (squared). Below, on the same kWh axis, central 50 % and 80 %
intervals with the median (blue dashed) and the observation (black) for that half-hour (inside)
and for Monday 13 October 12:00 (outside, above): coverage and width.
"""

import numpy as np
import pandas as pd
from _layout import (
    CREDIT,
    DATA,
    FULL,
    LABEL,
    PROFILES,
    ROOT,
    SOURCE_BAR,
    F,
    N,
    axes_mm,
    bank_holidays,
    canvas,
    figure,
)
from matplotlib.patches import Rectangle

NAME = "fig1d_methods"
TEST = (
    "2025-06-01",
    "2026-05-08",
)  # test period, the span of the bank-holiday and temperature marks
HEIGHT = 46.0
MEDIAN_DASH = (0, (3.2, 1.6))  # as in c

# Models.
MODELS = [  # (heading or None, role, text)
    ("Estimated from hospital records", None, None),
    (None, "rule", "Reference forecasts"),
    (None, "statistical", "Seasonal ARIMA, LEAR"),
    (None, "statistical", "Kernel density, ridge regression"),
    (None, "trained", "LightGBM pooled across sites"),
    ("Pretrained on other data", None, None),
    (None, "foundation", "Chronos-2"),
    (None, "foundation", "Chronos-3 Base and Large"),
]
M_W = 49.0  # block width (mm)
M_PITCH = 3.9

# Information.
INFO_X, GLYPH_W, GLYPH_H = 57.5, 31.0, 3.4  # glyph column (mm)
LABEL_X = INFO_X + GLYPH_W + 2.0
INFO = ["Meter history", "Bank holidays", "Typical temperature", "Temperature forecast",
        "Earlier visits", "Other sites"]  # fmt: skip
GROUP_OF = [0, 0, 0, 0, 1, 2]
I_PITCH, I_GAP = 5.0, 1.8

# Verification.
V = dict(x=137.5, w=29.0)
CDF_Y, CDF_H = 20.5, 22.0
INT_Y, INT_H = 8.0, 7.4
CASES = [("2025-10-07 10:30", "Tue 10:30"), ("2025-10-13 12:00", "Mon 12:00")]
XLIM = (1.0, 4.4)


def models(ax, rows):
    y = HEIGHT - 2.4
    blocks = []
    for heading, role, text in MODELS:
        if heading:
            if blocks:
                y -= 1.2
            F.text(ax, 0, y, heading, size=LABEL, va="center")
        else:
            blocks.append((role, y))
            F.text(ax, 2.4, y, text, va="center")
            rows.append(dict(block="models", role=role, item=text))
        y -= M_PITCH
    # Tinted rows and a colour stripe per contiguous family.
    for role, yy in blocks:
        colour = N.ROLE[role]
        ax.add_patch(
            Rectangle(
                (0, yy - M_PITCH / 2), M_W, M_PITCH, fc=F.tint(colour, 0.12), ec="none", zorder=0
            )
        )
        ax.add_patch(Rectangle((0, yy - M_PITCH / 2), 1.0, M_PITCH, fc=colour, ec="none", zorder=1))


def info_rows():
    ys, y = [], HEIGHT - 4.0
    for k, g in enumerate(GROUP_OF):
        if k and g != GROUP_OF[k - 1]:
            y -= I_GAP
        ys.append(y)
        y -= I_PITCH
    return ys


def glyph(fig, y):
    ax = axes_mm(fig, INFO_X, y - GLYPH_H / 2, GLYPH_W, GLYPH_H)
    ax.axis("off")
    return ax


def information(fig, ax, rows):
    ys = info_rows()
    lw = N.LW["reference"]
    week = pd.read_csv(DATA / "example_week.csv")
    g = glyph(fig, ys[0])
    g.plot(np.arange(len(week)), week.observed_kwh, color=N.OBSERVED, lw=lw)
    g.set_xlim(0, len(week) - 1)
    g.set_ylim(0, week.observed_kwh.max())

    _, test = bank_holidays()
    year = pd.date_range(*TEST)
    g = glyph(fig, ys[1])
    g.plot([0, len(year)], [0.5, 0.5], color=SOURCE_BAR, lw=lw)
    for d in test:
        x = year.get_loc(d)
        g.plot([x, x], [0.05, 0.95], color=F.INK, lw=N.LW["secondary"], solid_capstyle="butt")
    g.set_xlim(0, len(year))
    g.set_ylim(0, 1)

    temps = pd.read_csv(
        ROOT / "results/papers/clinical_forecasting/focused/figure_code/out/weather_year_data.csv"
    )
    temps = temps.set_index(pd.to_datetime(temps.day)).median_c
    assert (temps.index.min(), temps.index.max()) == tuple(
        map(pd.Timestamp, TEST)
    ) and temps.notna().all()
    smooth = temps.rolling(31, center=True, min_periods=1).mean()
    lim = (temps.min() - 0.5, temps.max() + 0.5)
    for k, series, width in ((2, smooth, N.LW["secondary"]), (3, temps, lw)):
        g = glyph(fig, ys[k])
        g.plot(np.arange(len(series)), series.to_numpy(), color=F.INK, lw=width)
        g.set_xlim(0, len(series))
        g.set_ylim(*lim)

    visits = pd.read_csv(PROFILES / "activity_fortnight.csv")
    assert len(visits) == 14 and visits.sites.eq(15).all()
    g = glyph(fig, ys[4])
    v = visits.visits.to_numpy()
    g.plot(np.repeat(np.arange(15), 2)[1:-1], np.repeat(v, 2), color=N.VISITS, lw=N.LW["secondary"])
    g.set_xlim(0, 14)
    g.set_ylim(0, v.max() * 1.05)

    # Schematic: a target site (filled) and neighbouring sites (open), linked by past errors.
    g = glyph(fig, ys[5])
    g.set_xlim(0, GLYPH_W)
    g.set_ylim(0, GLYPH_H)
    target = (GLYPH_W / 2, GLYPH_H / 2)
    neighbours = [(3.0, 2.9), (9.0, 0.5), (21.0, 0.4), (25.5, 3.0), (29.5, 1.3)]
    widths = [0.9, 0.5, 1.1, 0.4, 0.7]
    for (x, yy), w in zip(neighbours, widths, strict=True):
        g.plot([target[0], x], [target[1], yy], color=N.SECONDARY, lw=w, zorder=1)
        g.plot(
            x,
            yy,
            marker="o",
            ms=2.6,
            mfc="white",
            mec=F.INK,
            mew=N.LW["reference"],
            ls="none",
            zorder=2,
        )
    g.plot(*target, marker="o", ms=3.0, color=F.INK, ls="none", zorder=3)

    # Labels and group stripes.
    for k, (name, yy) in enumerate(zip(INFO, ys, strict=True)):
        F.text(ax, LABEL_X, yy, name, va="center")
        rows.append(
            dict(
                block="information",
                role=["main comparison", "visits test", "other sites"][GROUP_OF[k]],
                item=name,
            )
        )
    for grp in range(3):
        members = [yy for yy, gg in zip(ys, GROUP_OF, strict=True) if gg == grp]
        top, bottom = max(members) + I_PITCH / 2 - 0.4, min(members) - I_PITCH / 2 + 0.4
        ax.add_patch(Rectangle((INFO_X - 2.6, bottom), 0.9, top - bottom, fc=SOURCE_BAR, ec="none"))


def verification(fig, rows):
    q = pd.read_csv(DATA / "verification_halfhour.csv")
    assert len(q) == 103 and q.start_local.eq(CASES[0][0]).all()
    week = pd.read_csv(DATA / "example_week.csv").set_index("start_local")
    blue = N.ROLE["foundation"]
    levels, values, obs = (
        q.level.to_numpy(),
        q.quantile_kwh.to_numpy(),
        float(q.observed_kwh.iloc[0]),
    )
    assert np.isclose(obs, week.loc[CASES[0][0], "observed_kwh"])

    cdf = axes_mm(fig, V["x"], CDF_Y, V["w"], CDF_H)
    N.style_axis(cdf)
    z = np.linspace(*XLIM, 800)
    F_z = np.interp(z, values, levels, left=0.0, right=1.0)
    step = (z >= obs).astype(float)
    cdf.fill_between(z, F_z, step, color=F.tint(blue, 0.3), lw=0, zorder=1)
    cdf.plot(z, F_z, color=blue, lw=N.LW["secondary"], zorder=2)
    cdf.plot(z, step, color=N.OBSERVED, lw=N.LW["secondary"], zorder=3)
    median = float(np.interp(0.5, levels, values))
    cdf.plot([median, median], [0, 0.5], color=blue, lw=N.LW["reference"], ls=MEDIAN_DASH, zorder=2)
    cdf.set_xlim(*XLIM)
    cdf.set_ylim(0, 1.04)
    cdf.set_yticks([0, 0.5, 1])
    cdf.set_yticklabels(["0", "0.5", "1"])
    cdf.set_ylabel("Probability", labelpad=2)
    cdf.set_xticks([1, 2, 3, 4])
    cdf.tick_params(axis="x", labelbottom=False)
    rows.append(dict(block="verification", role="distribution", item=CASES[0][1], value=obs))

    iv = axes_mm(fig, V["x"], INT_Y, V["w"], INT_H)
    N.style_axis(iv)
    for k, (stamp, label) in enumerate(CASES):
        r = week.loc[stamp]
        yy = len(CASES) - 1 - k
        for lo, hi in (("q10", "q90"), ("q25", "q75")):
            iv.add_patch(Rectangle((r[f"{lo}_kwh"], yy - 0.28), r[f"{hi}_kwh"] - r[f"{lo}_kwh"], 0.56,
                                   fc=blue, alpha=N.BAND_ALPHA, lw=0))  # fmt: skip
        iv.plot(
            [r.q50_kwh] * 2,
            [yy - 0.36, yy + 0.36],
            color=blue,
            lw=N.LW["secondary"],
            ls=MEDIAN_DASH,
        )
        iv.plot(
            [r.observed_kwh] * 2,
            [yy - 0.42, yy + 0.42],
            color=N.OBSERVED,
            lw=N.LW["primary"],
            solid_capstyle="butt",
        )
        rows.append(dict(block="verification", role="interval", item=label, value=r.observed_kwh,
                         q10=r.q10_kwh, q25=r.q25_kwh, q50=r.q50_kwh, q75=r.q75_kwh, q90=r.q90_kwh,
                         inside_80=int(r.inside_80)))  # fmt: skip
    assert week.loc[CASES[0][0], "inside_80"] == 1 and week.loc[CASES[1][0], "inside_80"] == 0
    iv.set_xlim(*XLIM)
    iv.set_ylim(-0.6, len(CASES) - 0.4)
    iv.set_yticks(range(len(CASES)))
    iv.set_yticklabels([label for _, label in CASES][::-1])
    iv.tick_params(axis="y", length=0)
    iv.spines["left"].set_visible(False)
    iv.set_xticks([1, 2, 3, 4])
    iv.set_xlabel("Grid demand (kWh)", labelpad=2)
    return q


def main():
    fig = figure(FULL, HEIGHT)
    ax = canvas(fig)
    rows = []
    models(ax, rows)
    information(fig, ax, rows)
    q = verification(fig, rows)
    data = pd.concat(
        [pd.DataFrame(rows), q.assign(block="verification", role="quantile function")],
        ignore_index=True,
    )
    N.save(fig, NAME, data=data.assign(attribution=CREDIT), credit=CREDIT)


if __name__ == "__main__":
    main()
