"""Weather maps: two extreme test days site by site, and the temperature ensemble on them.

Test-period data only, one day ahead. The two days:

* Tuesday 1 July 2025: the hottest weekday among the scored test dates and the widest spread of
  site temperatures (about 17 to 28 C).
* Wednesday 7 January 2026: the coldest scored test date after the holiday period (2 January
  was colder but falls in the holiday weeks).

weather_map_days: for each day, the issued daily mean temperature at each site (control forecast,
the input of the tree-based model), the error of the tree-based model with calendar and
temperature (reading minus median forecast, in % of the site's import that day; positive means the
forecast was too low) and that error against the temperature. Rank correlations across sites
and the hotter-half minus cooler-half gap get 95% intervals from 3,999 draws of trusts (the sites
of one trust share weather and management). The rise against usual days uses the usual level of
figures_weather_extremes.py (same weekday and half-hour 1 to 3 weeks either side, ERA5 5 to 18 C).

weather_map_ensemble: the ECMWF ensemble mean minus ERA5 at each site on the same two days
(mean of steps 24 to 48 h of the 00 UTC run on the day before), and over all 342 test dates the
share of ERA5 values inside the 80% range of the raw and the EMOS-calibrated ensemble, by the
forecast daily mean (test_cases.parquet of ensemble_calibration.py). 95% intervals: 3,999 draws
of 14-day date blocks. A reference check compares ERA5 with the nearest NOAA ISD station within
20 km on cold and hot days (2022 to August 2025, where the station archive ends).

Sites are drawn at 10-km grid points without labels. Writes figures/weather_map_days.pdf,
figures/weather_map_ensemble.pdf and weather_maps_values.tex.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import re  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import geopandas as gpd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402

from sense_energy.config import DATA_DIR  # noqa: E402

ATLAS = ROOT / "results/papers/hospital_forecasting/revision/estate_atlas_data.csv"
GEO = ROOT / "code/data/geo/sites_geo.parquet"
ROSTER = ROOT / "results/experiments/hospital_forecast/main/roster.csv"
CASES = ROOT / "results/experiments/weather_calibration/test_cases.parquet"
WIDTH, HEIGHT = 145.6, 53.0
HOT, COLD = pd.Timestamp("2025-07-01"), pd.Timestamp("2026-01-07")
DRAWS, SEED = 3999, 413
#: Forecast daily mean classes for the ensemble coverage (C); 5 and 18 C as on the deck.
CLASSES = (
    ("VeryCold", "2 °C\nor less", -np.inf, 2),
    ("Cold", "2 to\n5 °C", 2, 5),
    ("Usual", "5 to\n18 °C", 5, 18),
    ("Warm", "18 to\n20 °C", 18, 20),
    ("Hot", "20 °C\nor more", 20, np.inf),
)
MODELS = {"Tree": "lgb_q_calendar", "Wtree": "lgb_q_weather", "Large": "large"}
VALUES = {}

# Diverging scale: blue below zero, orange above, a light grey (not the map fill) at zero.
DIVERGING = LinearSegmentedColormap.from_list(
    "diverging", [style.BLUE, style.LIGHT_BLUE, "#CFCDC8", "#F2A27E", style.TEXT_ORANGE]
)
WARM_SCALE = LinearSegmentedColormap.from_list("warm", ["#F4B98A", style.ORANGE, "#7A2604"])
COLD_SCALE = LinearSegmentedColormap.from_list("cold", [style.OXFORD_BLUE, style.BLUE, "#C9D8F4"])


def value(name, text):
    assert name.isalpha(), name
    if re.fullmatch(r"-\d[\d.,]*", text):
        text = "$-$" + text[1:]
    VALUES["Gx" + name] = text


def signed(x, digits=2):
    text = f"{round(x, digits) + 0.0:+.{digits}f}"
    return text.replace("-", "$-$")


# ------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------


def load_readings():
    """One row for each scored reading of the main test panel (figures_weather_extremes)."""
    import figures_weather_extremes as wx

    _, _, _, c = wx.readings()
    frame = pd.DataFrame(c)
    frame["site"] = pd.read_csv(ROSTER).site.to_numpy()[frame.j]
    return frame


def site_days(r):
    """Temperature, rise against usual days and forecast errors for each site and day."""
    r = r.assign(day=pd.to_datetime(r.day))
    known = np.isfinite(r.ref)
    r = r.assign(
        gap=np.where(known, r.y - r.ref, 0.0),
        usual=np.where(known, r.ref, 0.0),
        **{f"e_{k}": r.y - r[f"{m}_med1"] for k, m in MODELS.items()},
    )
    g = r.groupby(["day", "site"], as_index=False).agg(
        temp=("temp1", "mean"),
        y=("y", "sum"),
        gap=("gap", "sum"),
        usual=("usual", "sum"),
        **{f"e_{k}": (f"e_{k}", "sum") for k in MODELS},
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        g["rise"] = 100 * g.gap / g.usual.where(g.usual > 0)
    for k in MODELS:
        g[f"e_{k}"] = 100 * g[f"e_{k}"] / g.y
    roster = pd.read_csv(ROSTER)[["site", "organisation_name"]]
    return g.merge(roster, on="site").rename(columns={"organisation_name": "trust"})


def positions():
    """Site positions rounded to 10-km grid points: no site can be read off the map."""
    geo = pd.read_parquet(GEO).set_index("site_code")[["eastings", "northings"]]
    return (geo / 10_000).round() * 10_000


def ensemble_days():
    """Ensemble mean, spread, ERA5 and coverage for each site and target day, one day ahead."""
    tc = pd.read_parquet(CASES)
    tc["miss"] = tc.raw_mean - tc.y
    g = tc.groupby(["target_day", "site"], as_index=False).agg(
        forecast=("raw_mean", "mean"),
        era5=("y", "mean"),
        miss=("miss", "mean"),
        spread=("raw_sd", "mean"),
        cover_raw=("cover_raw", "sum"),
        cover_emos=("cover_emos", "sum"),
        times=("y", "size"),
    )
    g["target_day"] = pd.to_datetime(g.target_day).dt.tz_localize(None)
    return g


# ------------------------------------------------------------------------------------------
# Statistics
# ------------------------------------------------------------------------------------------


def trust_draws(trusts, rng):
    """Row indices of DRAWS resamples of whole trusts."""
    codes, groups = np.unique(trusts, return_inverse=True)
    members = [np.flatnonzero(groups == k) for k in range(len(codes))]
    picks = rng.integers(0, len(codes), size=(DRAWS, len(codes)))
    return [np.concatenate([members[k] for k in row]) for row in picks]


def cross_site(d, column, draws):
    """Rank correlation of temperature and a site value, and the hotter-half minus cooler-half
    gap of medians, with 95% intervals over resampled trusts."""

    def stats(t, v):
        hot = t >= np.median(t)
        return spearmanr(t, v).statistic, np.median(v[hot]) - np.median(v[~hot])

    t, v = d.temp.to_numpy(), d[column].to_numpy()
    est = stats(t, v)
    boots = np.array([stats(t[i], v[i]) for i in draws])
    lo, hi = np.nanquantile(boots, [0.025, 0.975], axis=0)
    hot = t >= np.median(t)
    return {
        "rho": (est[0], lo[0], hi[0]),
        "gap": (est[1], lo[1], hi[1]),
        "hot_half": np.median(v[hot]),
        "cool_half": np.median(v[~hot]),
        "median": np.median(v),
    }


def day_summary(g, day, rng):
    d = g[g.day.eq(day)].dropna(subset=["rise"]).reset_index(drop=True)
    draws = trust_draws(d.trust.to_numpy(), rng)
    out = {
        "sites": len(d),
        "trusts": d.trust.nunique(),
        "tmin": d.temp.min(),
        "tmax": d.temp.max(),
        "tmean": d.temp.mean(),
    }
    for column in ("rise", *(f"e_{k}" for k in MODELS)):
        out[column] = cross_site(d, column, draws)
    return d, out


def other_hot_days(g, rng):
    """The same rank correlations on the other test dates with a mean forecast of 20 C or more."""
    mean = g.groupby("day").temp.mean()
    rows = []
    for day in mean[(mean >= 20) & (mean.index != HOT)].index:
        d = g[g.day.eq(day)].dropna(subset=["rise"]).reset_index(drop=True)
        draws = trust_draws(d.trust.to_numpy(), rng)
        rows.append({k: cross_site(d, f"e_{k}", draws)["rho"] for k in MODELS} | {"day": day})
    return rows, mean


def coverage_by_class(e):
    """Share of ERA5 values inside the 80% range by forecast class; 14-day date blocks."""
    start = e.target_day.min()
    block = ((e.target_day - start).dt.days // 14).to_numpy()
    nb = block.max() + 1
    weights = np.random.default_rng(SEED).multinomial(nb, np.full(nb, 1 / nb), size=DRAWS)
    out = {}
    for key, _, lo, hi in CLASSES:
        sel = (e.forecast > lo) & (e.forecast <= hi)
        cell = {}
        for kind in ("raw", "emos"):
            num = np.bincount(block[sel], e[f"cover_{kind}"][sel], minlength=nb)
            den = np.bincount(block[sel], e.times[sel], minlength=nb)
            with np.errstate(invalid="ignore", divide="ignore"):
                boots = 100 * (weights @ num) / (weights @ den)
            cell[kind] = (100 * num.sum() / den.sum(), boots)
        out[key] = {
            "site_days": int(sel.sum()),
            "dates": int(e.target_day[sel].nunique()),
            **cell,
        }
    return out


def interval(boots):
    return np.nanquantile(boots, [0.025, 0.975])


def era5_check():
    """ERA5 daily mean minus the nearest NOAA ISD station within 20 km, by ERA5 class."""
    pairs = pd.read_parquet(DATA_DIR / "interim/isd_site_stations.parquet")
    pairs = pairs[pairs["rank"].eq(pairs["rank"].min()) & (pairs.distance_km <= 20)]
    station = (
        ds.dataset(DATA_DIR / "interim/isd_hourly.parquet")
        .to_table(
            columns=["station_id", "datetime", "t_c"],
            filter=ds.field("station_id").isin(list(pairs.station_id.unique())),
        )
        .to_pandas()
    )
    when = pd.to_datetime(station.datetime)
    when = when.dt.tz_convert("UTC") if when.dt.tz is not None else when.dt.tz_localize("UTC")
    station["date"] = when.dt.tz_localize(None).dt.normalize()
    daily = station.groupby(["station_id", "date"]).t_c.agg(["mean", "size"]).reset_index()
    daily = daily[daily["size"] >= 20]
    era = pd.read_parquet(
        DATA_DIR / "interim/weather_daily.parquet", columns=["date", "site_code", "t_mean"]
    )
    era["date"] = pd.to_datetime(era.date)
    both = era.merge(pairs[["site_code", "station_id"]], on="site_code").merge(
        daily, on=["station_id", "date"]
    )
    both = both[both.date >= "2022-01-01"]
    both["gap"] = both.t_mean - both["mean"]
    return {
        "cold": both.loc[both.t_mean <= 2, "gap"].mean(),
        "hot": both.loc[both.t_mean >= 20, "gap"].mean(),
        "cold_days": both.loc[both.t_mean <= 2, "date"].nunique(),
        "hot_days": both.loc[both.t_mean >= 20, "date"].nunique(),
        "stations": both.station_id.nunique(),
        "last": both.date.max(),
    }


# ------------------------------------------------------------------------------------------
# Drawing
# ------------------------------------------------------------------------------------------


def england(ax, shapes):
    outline, regions = shapes
    outline.plot(ax=ax, color=style.SHELL, edgecolor="#9C9C97", linewidth=0.4)
    regions.boundary.plot(ax=ax, color="#B5B5AC", linewidth=0.32)
    ax.set(xlim=(100_000, 665_000), ylim=(0, 672_000))
    ax.set_axis_off()


def dots(ax, frame, column, cmap, norm, where):
    """Sites as dots at their 10-km grid point; the largest values on top."""
    f = frame.join(where, on="site").dropna(subset=["eastings", column])
    f = f.iloc[np.argsort(np.abs(norm(f[column].to_numpy()) - 0.5))]
    ax.scatter(
        f.eastings,
        f.northings,
        c=f[column],
        cmap=cmap,
        norm=norm,
        s=7.5,
        edgecolors="white",
        linewidths=0.25,
        zorder=3,
    )


def colourbar(fig, rect, cmap, norm, ticks, unit, extend="neither"):
    """A thin horizontal colour bar with its unit at the right end."""
    cax = fig.add_axes(rect)
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cax,
        orientation="horizontal",
        extend=extend,
        extendfrac=0.08,
    )
    bar.set_ticks(ticks, labels=[f"{t:g}".replace("-", "\u2212") for t in ticks])
    bar.outline.set_linewidth(0.3)
    cax.tick_params(length=1.5, width=0.3, pad=1, labelsize=5.6)
    x, y, w, h = rect
    fig.text(x + w + 0.012, y + h / 2, unit, fontsize=5.6, va="center", color=style.CHARCOAL)
    return cax


def sub(fig, x, y, text, **kw):
    kw.setdefault("color", style.CHARCOAL)
    kw.setdefault("fontsize", 5.8)
    fig.text(x, y, text, va="top", **kw)


def map_axes(fig, x, y, width):
    """Axes of the map's own shape (the extent is 565 by 672 km)."""
    height = width * WIDTH / HEIGHT * 672 / 565
    return fig.add_axes([x, y, width, height])


def draw_days(frames, summaries, shapes, where):
    style.setup()
    fig = plt.figure(figsize=(WIDTH * style.MM, HEIGHT * style.MM))
    error = Normalize(-20, 20)
    halves = (
        (0.0, HOT, "Tuesday 1 July 2025", WARM_SCALE, Normalize(17, 28), [18, 22, 26]),
        (0.505, COLD, "Wednesday 7 January 2026", COLD_SCALE, Normalize(1, 5.5), [1, 3, 5]),
    )
    for x0, day, title, scale, norm, ticks in halves:
        d, s = frames[day], summaries[day]
        fig.text(x0 + 0.004, 0.975, title, va="top", weight="bold")
        sub(fig, x0 + 0.004, 0.875, "Forecast temperature")
        sub(fig, x0 + 0.162, 0.875, "Error, tree-based model")
        sub(fig, x0 + 0.335, 0.875, "Error and temperature")
        geo = map_axes(fig, x0 + 0.0, 0.25, 0.155)
        england(geo, shapes)
        dots(geo, d, "temp", scale, norm, where)
        colourbar(fig, [x0 + 0.027, 0.115, 0.095, 0.03], scale, norm, ticks, "°C")
        err = map_axes(fig, x0 + 0.158, 0.25, 0.155)
        england(err, shapes)
        dots(err, d, "e_Wtree", DIVERGING, error, where)
        colourbar(
            fig, [x0 + 0.185, 0.115, 0.095, 0.03], DIVERGING, error, [-20, 0, 20], "%", "both"
        )

        # Error against temperature, one dot for each site; values off the scale as arrows.
        ax = fig.add_axes([x0 + 0.368, 0.30, 0.108, 0.51])
        ax.axhline(0, color=style.ASH, lw=0.5)
        low, high = -30, 40
        v = d.e_Wtree.to_numpy()
        for mask, marker, at in (
            ((v >= low) & (v <= high), "o", v),
            (v > high, "^", np.full(v.size, high)),
            (v < low, "v", np.full(v.size, low)),
        ):
            ax.scatter(
                d.temp[mask],
                at[mask],
                s=4.5,
                marker=marker,
                color=style.BLUE,
                edgecolors="white",
                linewidths=0.2,
                zorder=3,
                clip_on=False,
            )
        ax.set_ylim(low, high)
        ax.set_xticks(ticks)
        ax.set_yticks([-20, 0, 20, 40], ["\u221220", "0", "20", "40"])
        ax.set_xlabel("Forecast (°C)", labelpad=1.2, fontsize=5.8)
        ax.set_ylabel("Error (%)", labelpad=1.0, fontsize=5.8)
        ax.tick_params(labelsize=5.6, length=1.5, pad=1)
        ax.grid(axis="y")
        est, lo, hi = s["e_Wtree"]["rho"]
        sub(
            fig,
            x0 + 0.422,
            0.115,
            f"Rank correlation {est:.2f}\n({lo:.2f} to {hi:.2f})".replace("-", "\u2212"),
            linespacing=1.25,
            ha="center",
            multialignment="center",
            fontsize=5.6,
        )
    fig.savefig(
        HERE / "figures/weather_map_days.pdf",
        metadata={"Title": "Weather maps: hot and cold test day", "CreationDate": None},
    )
    plt.close(fig)


def draw_ensemble(ens, cover, shapes, where):
    style.setup()
    fig = plt.figure(figsize=(WIDTH * style.MM, HEIGHT * style.MM))
    miss = Normalize(-2, 2)
    fig.text(0.004, 0.975, "Ensemble mean minus ERA5", va="top", weight="bold")
    for k, (day, label) in enumerate(((HOT, "1 July 2025"), (COLD, "7 January 2026"))):
        e = ens[ens.target_day.eq(day)]
        x0 = 0.004 + 0.205 * k
        sub(fig, x0, 0.875, label, weight="bold")
        sub(
            fig,
            x0,
            0.81,
            f"Mean {e.miss.mean():+.1f} °C, spread {e.spread.mean():.1f} °C".replace("-", "−"),
        )
        geo = map_axes(fig, x0 - 0.004, 0.24, 0.163)
        england(geo, shapes)
        dots(geo, e, "miss", DIVERGING, miss, where)
    colourbar(fig, [0.09, 0.115, 0.2, 0.03], DIVERGING, miss, [-2, -1, 0, 1, 2], "°C", "both")
    sub(fig, 0.004, 0.155, "Too cold", color=style.BLUE)
    sub(fig, 0.33, 0.155, "Too warm", color=style.TEXT_ORANGE)

    fig.text(0.475, 0.975, "ERA5 inside the 80% range, all test dates", va="top", weight="bold")
    ax = fig.add_axes([0.53, 0.33, 0.45, 0.52])
    ax.axhline(80, color=style.ASH, lw=0.6, ls=(0, (3, 2)))
    series = (("raw", style.MID_GREY, "o", -0.13), ("emos", style.BLUE, "D", 0.13))
    for i, (key, _, _, _) in enumerate(CLASSES):
        for kind, colour, marker, dx in series:
            est, boots = cover[key][kind]
            lo, hi = interval(boots)
            ax.plot([i + dx, i + dx], [lo, hi], color=colour, lw=0.9)
            ax.plot(i + dx, est, marker=marker, ms=3.0, color=colour, lw=0)
    ax.set_xticks(range(len(CLASSES)), [label for _, label, _, _ in CLASSES], fontsize=5.6)
    ax.set_xlim(-0.5, len(CLASSES) - 0.5)
    ax.set_ylim(30, 90)
    ax.set_yticks([40, 60, 80])
    ax.set_ylabel("Share (%)", labelpad=1.5)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlabel("Forecast daily mean temperature", labelpad=2)
    ax.grid(axis="y")
    fig.legend(
        [
            Line2D([], [], color=style.MID_GREY, marker="o", ms=3.0, lw=0.9),
            Line2D([], [], color=style.BLUE, marker="D", ms=3.0, lw=0.9),
            Line2D([], [], color=style.ASH, lw=0.6, ls=(0, (3, 2))),
        ],
        ["Raw ensemble", "Calibrated (EMOS)", "Target 80%"],
        loc="lower center",
        bbox_to_anchor=(0.755, -0.01),
        ncol=3,
        fontsize=5.8,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.2,
    )
    fig.savefig(
        HERE / "figures/weather_map_ensemble.pdf",
        metadata={"Title": "Weather maps: the temperature ensemble", "CreationDate": None},
    )
    plt.close(fig)


# ------------------------------------------------------------------------------------------
# Slide values
# ------------------------------------------------------------------------------------------


def values(summaries, others, means, ens, cover, check):
    for day, tag in ((HOT, "Hot"), (COLD, "Cold")):
        s = summaries[day]
        value(f"{tag}Sites", f"{s['sites']}")
        value(f"{tag}Trusts", f"{s['trusts']}")
        value(f"{tag}Min", f"{s['tmin']:.0f}")
        value(f"{tag}Max", f"{s['tmax']:.0f}")
        value(f"{tag}Rise", f"{s['rise']['median']:.1f}")
        value(f"{tag}RiseHotHalf", f"{s['rise']['hot_half']:.1f}")
        value(f"{tag}RiseCoolHalf", f"{s['rise']['cool_half']:.1f}")
        for name in ("rise", *(f"e_{k}" for k in MODELS)):
            short = "Rise" if name == "rise" else name[2:]
            est, lo, hi = s[name]["rho"]
            value(f"{tag}Rho{short}", signed(est))
            value(f"{tag}Rho{short}Lo", signed(lo))
            value(f"{tag}Rho{short}Hi", signed(hi))
            if name != "rise":
                value(f"{tag}Err{short}", f"{s[name]['median']:.1f}")
                value(f"{tag}Err{short}HotHalf", f"{s[name]['hot_half']:.1f}")
                value(f"{tag}Err{short}CoolHalf", f"{s[name]['cool_half']:.1f}")
            est, lo, hi = s[name]["gap"]
            value(f"{tag}Gap{short}", signed(est, 1))
            value(f"{tag}Gap{short}Lo", signed(lo, 1))
            value(f"{tag}Gap{short}Hi", signed(hi, 1))
        e = ens[ens.target_day.eq(day)]
        value(f"{tag}EnsSites", f"{len(e)}")
        value(f"{tag}EnsMiss", signed(e.miss.mean(), 1))
        value(f"{tag}EnsSpread", f"{e.spread.mean():.1f}")
        value(f"{tag}EnsCoverRaw", f"{100 * e.cover_raw.sum() / e.times.sum():.0f}")
        value(f"{tag}EnsCoverCal", f"{100 * e.cover_emos.sum() / e.times.sum():.0f}")
        value(f"{tag}EnsMissAbs", f"{abs(e.miss.mean()):.1f}")
        value(f"{tag}EnsTooCold", f"{int((e.miss < 0).sum())}")
        value(f"{tag}EnsTooWarm", f"{int((e.miss > 0).sum())}")
    value("HotDayMean", f"{means[HOT]:.1f}")
    value("ColdDayMean", f"{means[COLD]:.1f}")
    value("OtherHotDates", f"{len(others)}")
    rhos = np.array([[o[k] for k in MODELS] for o in others])  # date x model x (est, lo, hi)
    value("OtherHotRhoMin", signed(rhos[:, :, 0].min()))
    value("OtherHotRhoMax", signed(rhos[:, :, 0].max()))
    value("OtherHotClear", f"{int(((rhos[:, :, 1] > 0) | (rhos[:, :, 2] < 0)).sum())}")
    value("OtherHotTests", f"{rhos.shape[0] * rhos.shape[1]}")
    # Ensemble: the 7 January miss against the other test dates.
    daily = ens.groupby("target_day").miss.mean()
    value("EnsDates", f"{daily.size}")
    value("ColdEnsMissRank", f"{int((daily.abs() >= abs(daily[COLD])).sum())}")
    for key, _, _, _ in CLASSES:
        c = cover[key]
        value(f"Cov{key}SiteDays", f"{c['site_days']:,}")
        value(f"Cov{key}Dates", f"{c['dates']}")
        for kind, label in (("raw", "Raw"), ("emos", "Cal")):
            est, boots = c[kind]
            lo, hi = interval(boots)
            value(f"Cov{key}{label}", f"{est:.0f}")
            value(f"Cov{key}{label}Lo", f"{lo:.0f}")
            value(f"Cov{key}{label}Hi", f"{hi:.0f}")
            if key != "Usual":
                gap = boots - cover["Usual"][kind][1]
                glo, ghi = interval(gap)
                value(f"Cov{key}{label}Gap", signed(est - cover["Usual"][kind][0], 0))
                value(f"Cov{key}{label}GapLo", signed(glo, 0))
                value(f"Cov{key}{label}GapHi", signed(ghi, 0))
    value("EraStationCold", signed(check["cold"], 1))
    value("EraStationHot", signed(check["hot"], 1))
    value("EraStationColdDays", f"{check['cold_days']}")
    value("EraStationHotDays", f"{check['hot_days']}")
    value("EraStations", f"{check['stations']}")
    text = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(VALUES.items()))
    (HERE / "weather_maps_values.tex").write_text(
        "% Written by figures_weather_maps.py from the test period, one day ahead.\n" + text
    )


def main(readings=None):
    rng = np.random.default_rng(SEED)
    g = site_days(load_readings() if readings is None else readings)
    frames, summaries = {}, {}
    for day in (HOT, COLD):
        frames[day], summaries[day] = day_summary(g, day, rng)
    others, means = other_hot_days(g, rng)
    ens = ensemble_days()
    cover = coverage_by_class(ens)
    check = era5_check()
    atlas = pd.read_csv(ATLAS)
    shapes = tuple(
        gpd.GeoSeries.from_wkt(atlas.loc[atlas.series.eq(name), "wkt_bng"], crs=27700).simplify(800)
        for name in ("Country outline", "NHS England region")
    )
    where = positions()
    (HERE / "figures").mkdir(exist_ok=True)
    draw_days(frames, summaries, shapes, where)
    draw_ensemble(ens, cover, shapes, where)
    values(summaries, others, means, ens, cover, check)
    for day, s in summaries.items():
        print(day.date(), {k: v for k, v in s.items() if not isinstance(v, dict)})
        for k, v in s.items():
            if isinstance(v, dict):
                print("  ", k, {a: np.round(b, 2) for a, b in v.items()})
    for o in others:
        print("other hot day", o["day"].date(), {k: np.round(o[k], 2) for k in MODELS})
    print(check)


if __name__ == "__main__":
    main()
