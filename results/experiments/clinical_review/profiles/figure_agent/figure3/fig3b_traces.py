"""Fig. 3b: the 30 June 2025 00 UTC ensemble forecast at one weather grid point, four variables.

Data: ECMWF IFS ensemble open data (51 members: control 0 and perturbed 1-50; 0.25-degree grid),
site extract ``code/data/external/weather/ifs_ens/sites/20250630T00z.parquet`` (steps 0-48 h every
6 h; the local extract ends at +48 h). Location: the grid point serving most study sites
(``_fig3.study_point``: 13 sites in three trusts; their traces are identical, asserted), one copy
per member and step.

Per member first, summaries last:
- 2 m air temperature: K - 273.15 (degrees C), at valid times;
- 10 m wind speed: |(u10, v10)| (m s-1), at valid times;
- downward short-wave radiation ``ssrd`` (J m-2, accumulated from issue): differences over
  consecutive 6-h steps / 21,600 s = mean irradiance (W m-2) over each interval;
- precipitation ``tp`` (m, accumulated): differences x 1,000 = mm per 6 h over each interval.
Increments are derived over the whole run before the window is applied. Negative increments are
inspected and written to ``out/fig3b_traces_negative_increments.csv``; only values above -0.01 mm
(or -0.5 W m-2) are treated as packing artefacts and set to zero; anything larger stops the script.
In this run five precipitation increments were negative, each exactly one or two quanta of the
GRIB packing (2^-18 m = 0.0038 mm): -0.0038 mm (three ending at +24 h, one at +30 h) and -0.0076 mm
(ending at +48 h). Then the pointwise median and the 10th-90th and 25th-75th
percentiles across the 51 members (numpy linear interpolation).

Check (brief): at +36 h the temperature median is 28.94 C and the 10th-90th percentiles
27.37-31.29 C. The dashed line marks 12:00 UTC on 1 July, the time of the map in a.
"""

import numpy as np
import pandas as pd
from _fig3 import (
    BAND_INNER,
    BAND_OUTER,
    CREDIT_WEATHER,
    IFS_RUN,
    LABEL,
    MAP_STEP,
    MEDIAN,
    WINDOW,
    N,
    axes_mm,
    figure,
    study_point,
)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

NAME = "fig3b_traces"
WIDTH, HEIGHT = 78.0, 90.0
LEFT, RIGHT = 9.0, 4.0  # mm
TRACK_H, TRACK_GAP = 13.2, 5.6  # mm (the gap holds the facet name)
BOTTOM = 16.5  # mm: time labels, date row and the key
VARIABLES = [  # key, facet name, kind (valid time or interval), y limits, ticks
    ("t", "Air temperature at 2 m (°C)", "valid", (16, 34), [20, 25, 30]),
    ("ssrd", r"Downward solar irradiance (W m$^{-2}$)", "interval", (0, 700), [0, 300, 600]),
    ("tp", "Precipitation (mm per 6 h)", "interval", (0, 0.6), [0, 0.3, 0.6]),
    ("wind", r"Wind speed at 10 m (m s$^{-1}$)", "valid", (0, 6), [0, 3, 6]),
]
PCT = (10, 25, 50, 75, 90)
TINY = {"tp": -0.01, "ssrd": -0.5}  # largest negative increment accepted as a packing artefact


def members():
    """(member x step) arrays per variable at the chosen grid point, plus the correction log."""
    codes, trusts, points, _, _ = study_point()
    assert (len(codes), trusts, points) == (13, 3, 35), (len(codes), trusts, points)
    d = pd.read_parquet(IFS_RUN)
    d = d[d.site_code.isin(codes)].sort_values(["site_code", "member", "step_hours"])
    fields = ["t2m", "u10", "v10", "tp", "ssrd"]
    first = d[d.site_code == sorted(codes)[0]]
    for code in codes:  # the 13 sites share one grid point: identical values
        other = d[d.site_code == code]
        assert np.array_equal(other[fields].to_numpy(), first[fields].to_numpy()), "traces differ"
    steps = np.sort(first.step_hours.unique()).astype(int)
    assert list(steps) == list(range(0, 49, 6)) and first.member.nunique() == 51
    cube = {f: first.pivot(index="member", columns="step_hours", values=f).to_numpy(float) for f in fields}
    out = {
        "t": cube["t2m"] - 273.15,
        "wind": np.hypot(cube["u10"], cube["v10"]),
        "ssrd": np.diff(cube["ssrd"], axis=1) / 21_600.0,
        "tp": np.diff(cube["tp"], axis=1) * 1_000.0,
    }
    log = []
    for key in ("tp", "ssrd"):
        neg = out[key] < 0
        for m, s in zip(*np.nonzero(neg), strict=True):
            log.append(dict(variable=key, member=int(m), interval_end_h=int(steps[s + 1]), value=float(out[key][m, s])))
        if neg.any():
            assert out[key][neg].min() > TINY[key], f"{key}: negative increment beyond rounding"
            out[key] = np.where(neg, 0.0, out[key])
    return steps, out, pd.DataFrame(log, columns=["variable", "member", "interval_end_h", "value"])


def summarise(steps, out):
    rows = []
    for key, _, kind, _, _ in VARIABLES:
        a = out[key]
        q = np.percentile(a, PCT, axis=0)  # members are rows
        ends = steps if kind == "valid" else steps[1:]
        for k, end in enumerate(ends):
            row = dict(variable=key, kind=kind, step_end_h=int(end), step_start_h=int(end if kind == "valid" else end - 6))
            row.update({f"p{p}": float(q[i, k]) for i, p in enumerate(PCT)})
            rows.append(row)
    s = pd.DataFrame(rows)
    t36 = s[(s.variable == "t") & (s.step_end_h == MAP_STEP)].iloc[0]
    assert (round(t36.p50, 2), round(t36.p10, 2), round(t36.p90, 2)) == (28.94, 27.37, 31.29), t36
    return s


def draw_track(ax, s, kind):
    s = s.sort_values("step_end_h")
    if kind == "valid":
        x = s.step_end_h.to_numpy(float)
        ax.fill_between(x, s.p10, s.p90, color=BAND_OUTER, lw=0, zorder=1)
        ax.fill_between(x, s.p25, s.p75, color=BAND_INNER, lw=0, zorder=2)
        ax.plot(x, s.p50, color=MEDIAN, lw=N.LW["secondary"], zorder=3)
    else:  # one value per 6-h interval, drawn across the interval
        x = np.repeat(np.r_[s.step_start_h.iloc[0], s.step_end_h.to_numpy()], 2)[1:-1].astype(float)

        def rep(col):
            return np.repeat(s[col].to_numpy(), 2)

        ax.fill_between(x, rep("p10"), rep("p90"), color=BAND_OUTER, lw=0, zorder=1)
        ax.fill_between(x, rep("p25"), rep("p75"), color=BAND_INNER, lw=0, zorder=2)
        ax.plot(x, rep("p50"), color=MEDIAN, lw=N.LW["secondary"], zorder=3)


def main():
    steps, out, corrections = members()
    s = summarise(steps, out)
    s = s[(s.step_start_h >= WINDOW[0]) & (s.step_end_h <= WINDOW[1])]

    fig = figure(WIDTH, HEIGHT)
    axes = []
    for i, (key, facet, kind, ylim, ticks) in enumerate(VARIABLES):
        bottom = BOTTOM + (len(VARIABLES) - 1 - i) * (TRACK_H + TRACK_GAP)
        ax = axes_mm(fig, LEFT, bottom, WIDTH - LEFT - RIGHT, TRACK_H)
        N.style_axis(ax)
        draw_track(ax, s[s.variable == key], kind)
        ax.axvline(MAP_STEP, **N.REFERENCE_LINE)
        ax.set_xlim(*WINDOW)
        ax.set_ylim(*ylim)
        ax.set_yticks(ticks)
        ax.set_xticks(np.arange(WINDOW[0], WINDOW[1] + 1, 6), minor=True)
        ax.set_xticks(np.arange(WINDOW[0], WINDOW[1] + 1, 12))
        ax.tick_params(axis="x", labelbottom=False)
        y = 1 + 0.9 / TRACK_H
        ax.text(0, y, facet, transform=ax.transAxes, ha="left", va="bottom", fontsize=LABEL, color="#000000")
        axes.append(ax)
    ax = axes[-1]
    ax.tick_params(axis="x", labelbottom=True)
    ax.set_xticklabels(["00:00", "12:00", "00:00", "12:00", "00:00"])
    ax.xaxis.remove_overlapping_locs = False
    days = pd.date_range("2025-06-30", periods=2)
    ax.set_xticks([12, 36], minor=True)
    ax.set_xticklabels([f"{d.day} {d:%B} 2025" for d in days], minor=True)
    ax.tick_params(axis="x", which="minor", length=0, pad=10.5)

    handles = [
        Line2D([], [], color=MEDIAN, lw=N.LW["secondary"]),
        Patch(facecolor=BAND_INNER, lw=0),
        Patch(facecolor=BAND_OUTER, lw=0),
    ]
    labels = ["median", "25th–75th percentile", "10th–90th percentile"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.2 / HEIGHT), ncol=3, frameon=False,
               bbox_transform=fig.transFigure, columnspacing=1.0, handlelength=1.6)

    data = s.assign(time_utc=pd.Timestamp("2025-06-30", tz="UTC") + pd.to_timedelta(s.step_end_h, unit="h"),
                    source="ECMWF IFS ensemble open data, 00 UTC 30 June 2025, 51 members", credit=CREDIT_WEATHER)
    N.save(fig, NAME, data=data, credit=CREDIT_WEATHER)
    corrections.to_csv(N.OUT / f"{NAME}_negative_increments.csv", index=False)
    print(corrections.groupby("variable").value.agg(["size", "min", "max"]) if len(corrections) else "no negative increments")
    print(s[(s.variable == "t") & (s.step_end_h == MAP_STEP)][["p10", "p50", "p90"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
