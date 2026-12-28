"""Figure 8, differences between places (user, 22 December 2026): demand, then forecasts.

a  study sites by latitude third with the mix of services (``fig_geography.where``)  81 x 60 mm
b  electricity per floor area in the national returns: London, north, rural           81 x 60 mm
c  daily curves by third (``fig_geography.curves``)                                   168 x 58 mm
d  demand by daily mean temperature, by third (was Fig. 5e)                           54 x 44 mm
e  northern minus southern third, mean weekday power at four stages                   54 x 44 mm
f  CRPS of Chronos-3 Large from meter history alone, by third and day                 54 x 44 mm

Input: ``profiles/geography`` (paper agent) and ``fig5_weather/data/{national_places,
national_spread,latitude_temperature,places_crps}.csv`` (hospital_weather_profiles/places.py).
"""

import fig_geography as G
from fig_geography import BANDS, LABEL, TABLES, F, Line2D, N, np, pd

DATA = F.DATA
SMALL = (54.0, 44.0)
PAIRS = (("London", "Rest of England"), ("North", "South"), ("Rural", "Urban"))
FILL = ("#4D4D4D", "#C9C9C9")


def national():
    s = pd.read_csv(DATA / "national_spread.csv").set_index("place")
    d = pd.read_csv(DATA / "national_places.csv").query("year == '2024_25'")
    fig = F.figure(81.0, 60.0)
    left = F.axes_mm(fig, 21.0, 14.0, 27.0, 41.0)
    right = F.axes_mm(fig, 52.5, 14.0, 27.0, 41.0)
    for ax in (left, right):
        N.style_axis(ax)
        ax.set_ylim(7.6, -0.6)
    ticks, names = [], []
    for i, pair in enumerate(PAIRS):
        for k, place in enumerate(pair):
            y, r = i * 3 + k, s.loc[place]
            left.hlines(y, r.q10, r.q90, color="#000000", lw=0.6, zorder=2)
            left.barh(y, r.q75 - r.q25, left=r.q25, height=0.62, color=FILL[k], lw=0, zorder=3)
            left.vlines(
                r.q50,
                y - 0.31,
                y + 0.31,
                color="#FFFFFF" if k == 0 else "#000000",
                lw=1.0,
                zorder=4,
            )
            ticks.append(y)
            names.append(place)
        for controls, dy, fc in (("none", -0.22, "#FFFFFF"), ("temperature", 0.22, "#000000")):
            r = d[d.comparison.eq(pair[0]) & d.controls.eq(controls)].iloc[0]
            y = i * 3 + 0.5 + dy * 1.6
            right.hlines(y, r.lo95, r.hi95, color="#000000", lw=F.LW, zorder=2)
            right.plot(r.pct, y, "o", ms=4.0, mfc=fc, mec="#000000", mew=N.OPEN_EDGE, zorder=3)
    left.set(xlim=(0, 260), xticks=[0, 100, 200], yticks=ticks)
    left.set_yticklabels(names)
    left.set_xlabel("Electricity use\n(kWh m$^{-2}$ per year)", labelpad=1.5, linespacing=1.0)
    right.axvline(0, **N.REFERENCE_LINE)
    right.set(xlim=(-25, 50), xticks=[-20, 0, 20, 40], yticks=[])
    right.set_xlabel("Difference (%)", labelpad=1.5)
    for ax in (left, right):
        ax.tick_params(axis="y", length=0)
    fig.legend(
        [Line2D([], [], ls="none", marker="o", ms=4.0, mfc=c, mec="#000000", mew=N.OPEN_EDGE) for c in ("#FFFFFF", "#000000")],
        ["no adjustment", "adjusted for building and temperature"], loc="lower right", bbox_to_anchor=(79.5 / 81, 0.0), ncol=2, frameon=False, borderpad=0,
        fontsize=F.TICK, handletextpad=0.2, columnspacing=1.4,
    )  # fmt: skip
    N.save(fig, "places_national", data=d[d.controls.isin(["none", "temperature"])])


def small(left=11.5):
    fig = F.figure(*SMALL)
    ax = F.axes_mm(fig, left, 9.0, SMALL[0] - left - 1.5, SMALL[1] - 9.0 - 2.0)
    N.style_axis(ax)
    return fig, ax


def temperature():
    d = pd.read_csv(DATA / "latitude_temperature.csv").query("version == 'observed'")
    fig, ax = small()
    for band, (colour, ls, _) in BANDS.items():
        g = d[d.band.eq(band)].sort_values("temperature")
        ax.fill_between(g.temperature, g.low, g.high, color=colour, alpha=0.18, lw=0, zorder=1)
        ax.plot(g.temperature, g["mean"], color=colour, ls=ls, lw=F.LW, zorder=3)
    ax.set(
        xlim=(-0.5, 24.5),
        xticks=[0, 10, 20],
        ylim=(75, 155),
        yticks=[80, 100, 120, 140],
        ylabel="Demand (% of weekday mean)",
    )
    ax.set_xlabel("Realised daily mean temperature (°C)", labelpad=1.5)
    N.save(fig, "places_temperature", data=d.round(3))


def power():
    d = (
        pd.read_csv(TABLES / "north_minus_south.csv")
        .query("metric == 'weekday_kw'")
        .set_index("stage")
    )
    stages = {
        "observed": "no adjustment",
        "common_weather": "same realised\nweather",
        "common_service": "same clinical\ngroups",
        "common_weather_service": "both\nadjustments",
    }
    fig, ax = small(18.5)
    ax.axvline(0, **N.REFERENCE_LINE)
    for i, k in enumerate(stages):
        ax.hlines(i, d.lo95[k], d.hi95[k], color="#000000", lw=F.LW, zorder=2)
        ax.plot(d.estimate[k], i, "o", ms=4.0, color="#000000", zorder=3)
    ax.set(ylim=(3.5, -0.5), yticks=range(4), xlim=(-110, 410), xticks=[0, 200, 400])
    ax.set_yticklabels(stages.values(), linespacing=1.15)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("North minus south (kW)", labelpad=1.5)
    N.save(fig, "places_power", data=d.loc[list(stages)].reset_index())


def crps():
    d = pd.read_csv(DATA / "places_crps.csv").query("version == 'observed' and day != 'week'")
    d = d[d.place.isin(BANDS)].astype({"day": int})
    fig, ax = small()
    for k, (band, (colour, ls, face)) in enumerate(BANDS.items()):
        g = d[d.place.eq(band)].sort_values("day")
        x = g.day + (k - 1) * 0.17
        ax.vlines(x, g.lo95, g.hi95, color=colour, lw=0.7, zorder=2)
        ax.plot(
            x,
            g["mean"],
            color=colour,
            ls=ls,
            lw=0.8,
            marker="o",
            ms=2.8,
            mfc=face,
            mec=colour,
            mew=0.6,
            zorder=3,
        )
    ax.set(
        xlim=(0.6, 7.4),
        xticks=range(1, 8),
        ylim=(0, 18),
        yticks=[0, 5, 10, 15],
        ylabel=f"CRPS ({F.MEAN_DEMAND})",
    )
    ax.set_xlabel("Day after issue", labelpad=1.5)
    N.save(fig, "places_crps", data=d)


def key():
    fig = F.figure(168.0, 4.0)
    G.band_key(fig, 0.5)
    N.save(fig, "places_key")


if __name__ == "__main__":
    N.OUT = G.HERE / "out"
    assert LABEL
    assert np.isfinite(pd.read_csv(DATA / "places_crps.csv")["mean"]).all()
    for draw in (G.where, national, G.curves, temperature, power, crps, key):
        draw()
