"""Fig. 5c: CRPS by target weekday in three service groups, bank holidays apart.

Source ``data/<cadence>/fig5c_calendar.csv``: for each service group and target day, the mean CRPS
of the history-only Chronos-3 Large forecast over the first 24 elapsed hours (% of each site's
mean grid demand during estimation; site means weighted equally; ``crps_pct``) and the
interquartile range across sites (``site_q25``-``site_q75``, vertical bars). Monday-Sunday exclude
bank holidays; the detached point pools the shared weekday bank holidays of the test (11 for the
daily issue). Dashed reference: the 77-site day-1 mean of Fig. 4a. The ``all`` rows are checks;
their ``lo95``/``hi95`` (uncertainty of the mean) stay in the data file, apart from the site spread.
"""

from _fig5 import (
    FULL,
    GROUP,
    GROUP_NAME,
    MEAN_DEMAND,
    F,
    N,
    axes_mm,
    cadence,
    close,
    data_dir,
    figure,
    first_day_mean,
    read,
)

NAME = "fig5c_weekday"
HEIGHT = 47.0
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
HOLIDAY_X = 7.9
LEFT, RIGHT, GAP, BOTTOM, TOP = 13.0, 2.5, 3.5, 8.0, 5.0
WIDTH = (FULL - LEFT - RIGHT - 2 * GAP) / 3
YLIM = (0.0, 18.0)
CHECK_24H = {"Tue": 9.06, "Sun": 5.28, "Bank holiday": 11.88}


def main():
    cad = cadence()
    c = read(data_dir(cad) / "fig5c_calendar.csv", cad)
    assert set(c.target_day) == set(DAYS + ["Bank holiday"]) and set(c.service) == set(GROUP) | {
        "all"
    }
    sites = c.groupby("service").sites.first()
    assert sites.to_dict() == {"all": 77, "acute": 11, "other_inpatient": 26, "other_clinical": 40}
    ref = first_day_mean(cad)
    a = c[c.service == "all"].set_index("target_day")
    if cad == "24h":
        for day, value in CHECK_24H.items():
            assert close(a.crps_pct[day], value), day
        assert a.distinct_dates["Bank holiday"] == 11
    assert YLIM[0] <= c.site_q25.min() and c.site_q75.max() < YLIM[1]

    fig = figure(FULL, HEIGHT)
    for k, (key, group) in enumerate(GROUP.items()):
        x0 = LEFT + k * (WIDTH + GAP)
        ax = axes_mm(fig, x0, BOTTOM, WIDTH, HEIGHT - BOTTOM - TOP)
        N.style_axis(ax)
        colour, marker = N.GROUP3[group], N.GROUP3_MARKER[group]
        d = c[c.service == key].set_index("target_day")
        xs = list(range(7)) + [HOLIDAY_X]
        order = DAYS + ["Bank holiday"]
        ax.axhline(ref, **N.REFERENCE_LINE)
        ax.vlines(xs, d.site_q25[order], d.site_q75[order], color=F.tint(colour, 0.45) if group != "other clinical" else "#A6A6A6",
                  lw=1.6, zorder=2)  # fmt: skip
        ax.plot(range(7), d.crps_pct[DAYS], color=colour, lw=N.LW["reference"], zorder=3)
        ax.plot(xs, d.crps_pct[order], ls="none", marker=marker, ms=N.MARKER * N.MARKER_SCALE[marker],
                mfc=colour, mec="white", mew=N.LINE_MARKER_EDGE, zorder=4)  # fmt: skip
        ax.set_xlim(-0.6, HOLIDAY_X + 0.7)
        ax.set_xticks(xs)
        ax.set_xticklabels(DAYS + ["Bank\nholidays"], linespacing=0.95)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(*YLIM)
        ax.set_yticks([0, 5, 10, 15])
        if k:
            ax.tick_params(axis="y", labelleft=False)
        else:
            ax.set_ylabel(f"CRPS ({MEAN_DEMAND})")
        F.text(
            ax,
            -0.6,
            YLIM[1] + 0.6,
            GROUP_NAME[group],
            size=N.FONT["tick"],
            va="bottom",
            clip_on=False,
        )
    keep = [
        "service",
        "target_day",
        "sites",
        "distinct_dates",
        "forecasts",
        "crps_pct",
        "site_q25",
        "site_q75",
        "lo95",
        "hi95",
    ]
    N.save(fig, NAME, data=c[keep].assign(reference_day1_crps_pct=ref).round(4))


if __name__ == "__main__":
    main()
