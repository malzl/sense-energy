"""Shared layout of the descriptive figures: Fig. 1 (sites), Fig. 2 (seasons) and the
supplementary record-coverage figure. Style, colours and wording come from ``_nature``.

Row heights are fixed here so that the two panels of a row share height, axes margins and
legend line. The frozen data are read from the folders of the old panels (never written).

Per-site values. The frozen tables of Fig. 2d (day profiles) and Fig. 3a (months) hold group
aggregates only. ``site_day_profiles`` and ``site_month_ratios`` recompute the per-site values
with the code path that wrote them (``analysis/fig1d.py`` via the v2 helpers ``_fig1``, and
``analysis/season.py``), assert that they reproduce every frozen aggregate and return the sites
under their anonymous index only (1..77 by pre-test mean import).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _nature as N  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

FROZEN = N.DRAFT / "figures"  # frozen data of the draft's Fig. 1 and Fig. 2a,b panels
VISITS = N.DRAFT / "visits"  # frozen data of the visit panels (Fig. 2c,d)
GEO = N.ROOT / "code/data/geo"  # boundaries read by the old map script (read only)

# Panel heights (mm) by row; both halves of a row use the same value and one legend row.
ROW = {"fig1_top": 66.0, "fig1_bottom": 58.0, "fig2": 58.0}
LEFT_CATEGORIES = 23.0  # left margin of Fig. 1b (two-line categorical labels)

# Display names (lower case except where a name starts a tick label).
MONTH_LETTERS = list("JFMAMJJASOND")
STRIP_GAP = 2.5  # vertical space (mm) between the stacked strips of Fig. 2d and Fig. 3a,b


def log_axis(axis, lo_decade: int, hi_decade: int) -> None:
    """Major ticks at decades with thousands separators; unlabelled minor ticks at 2-9."""
    axis.set_major_locator(LogLocator(base=10, numticks=20))
    axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=20))
    axis.set_minor_formatter(NullFormatter())
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    axis.set_ticks([10.0**k for k in range(lo_decade, hi_decade + 1)])


def thousands(axis) -> None:
    """Integer tick labels with thousands separators."""
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))


def strips(fig, frame, n: int = 3, gap_mm: float = STRIP_GAP) -> list:
    """Replace the axes ``frame`` of ``N.panel`` by ``n`` stacked strips of equal height (top to
    bottom), separated by ``gap_mm``, as in Fig. 3b. Returns the strips, top first."""
    x0, y0, w, h = frame.get_position().bounds
    frame.remove()
    gap = gap_mm / fig._nature_size[1]
    strip = (h - (n - 1) * gap) / n
    return [fig.add_axes([x0, y0 + (n - 1 - k) * (strip + gap), w, strip]) for k in range(n)]


def site_group(acute, inpatient) -> np.ndarray:
    """The three site groups of ``N.GROUP3_ORDER`` from the roster flags."""
    return np.select(
        [np.asarray(acute, bool), np.asarray(inpatient, bool)],
        ["acute", "other inpatient"],
        "other clinical",
    )


def _analysis():
    """The draft's analysis helpers (``analysis/common_paper``), imported on first use. Their
    import reconfigures matplotlib, so the print-size settings of ``_nature`` are restored."""
    path = str(N.DRAFT / "analysis")
    if path not in sys.path:
        sys.path.append(path)
    import common_paper

    N.configure()
    return common_paper


def site_month_ratios():
    """Fig. 3a per site: mean daily import on ordinary weekdays of each calendar month, % of the
    site's mean over all such weekdays from June 2023 to May 2025 (``analysis/season.py``).

    Returns ``(ratios, sites)``: ratios long (site, group, month, pct); sites one row per site
    with group and ``winter_excess_pct`` = 100 x (December-February mean / June-August mean - 1),
    the quantity behind "70 sites imported more electricity in winter than in summer"."""
    cp = _analysis()
    y, d, s = cp.load_sites()
    weekday = d.pretest & d.kind.eq("weekday") & ~d.clock_change
    date = pd.DatetimeIndex(d.date[weekday])
    daily = pd.DataFrame(y[weekday.to_numpy()].sum(1), index=date)  # a missing slot voids the day
    assert (len(date), int(daily.notna().sum().sum())) == (506, 37097)
    ratios = (100 * daily / daily.mean()).groupby(date.month).mean()  # month x roster column
    winter = daily.loc[np.isin(date.month, [12, 1, 2])].mean()
    summer = daily.loc[np.isin(date.month, [6, 7, 8])].mean()
    group = site_group(s.acute, s.inpatient)
    assert (group == s.type.to_numpy()).all()
    sites = pd.DataFrame(
        {
            "site": s.site.to_numpy(),
            "group": group,
            "winter_excess_pct": (100 * (winter / summer - 1)).to_numpy(),
        }
    )
    long = (
        ratios.set_axis(s.site.to_numpy(), axis=1)
        .rename_axis(index="month", columns="site")
        .stack()
        .rename("pct")
        .reset_index()
    )
    long["group"] = long.site.map(sites.set_index("site").group)
    assert long.pct.notna().all() and len(long) == 12 * 77
    # The frozen aggregates of the draft (figures/fig2a_month_data.csv) and the text's numbers.
    frozen = pd.read_csv(FROZEN / "fig2a_month_data.csv").set_index(["group", "month"])
    mine = long.groupby(["group", "month"]).pct.agg(
        sites="size",
        median_pct="median",
        p25=lambda v: v.quantile(0.25),
        p75=lambda v: v.quantile(0.75),
    )
    np.testing.assert_allclose(
        mine.loc[frozen.index].to_numpy(),
        frozen[["sites", "median_pct", "p25", "p75"]].to_numpy(),
        atol=1e-3,
    )
    higher = sites[sites.winter_excess_pct > 0].group.value_counts()
    assert higher.to_dict() == {"other clinical": 38, "other inpatient": 24, "acute": 8}
    excess = sites.groupby("group").winter_excess_pct.median().round(0)
    assert excess.to_dict() == {"acute": 9, "other clinical": 26, "other inpatient": 19}
    return long.sort_values(["site", "month"]).reset_index(drop=True), sites


def site_day_profiles():
    """Fig. 2d per site: mean import in each local half-hour of ordinary weekdays, Saturdays,
    Sundays and weekday bank holidays (pre-test years, clock changes left out), % of the site's
    weekday mean (``analysis/fig1d.py``: ``_fig1.relative_profiles``).

    Returns ``(profiles, sites, days)``: profiles dict day kind -> array (48, 77), columns in the
    order of ``sites`` (anonymous index, with group); days the number of days of each kind."""
    cp = _analysis()
    kwh, days, sites = cp.F.load()
    rel = cp.F.relative_profiles(kwh, days)
    counts, _ = cp.F.day_counts(kwh, days)
    assert counts == {"weekday": 506, "Saturday": 105, "Sunday": 100, "bank holiday": 16}
    sites = sites.assign(group=site_group(sites.acute, sites.inpatient))[["group"]]
    assert sites.group.value_counts().to_dict() == {
        "other clinical": 40,
        "other inpatient": 26,
        "acute": 11,
    }
    # The frozen two-group aggregates of the draft (inpatient = acute + other inpatient).
    frozen = pd.read_csv(FROZEN / "fig1c_day_profiles_data.csv")
    two = np.where(sites.group.eq("other clinical"), "non-inpatient", "inpatient")
    for (group, kind), part in frozen.groupby(["group", "day_kind"]):
        q = np.percentile(rel[kind][:, two == group], [25, 50, 75], axis=1)
        part = part.sort_values("slot")
        np.testing.assert_allclose(
            q, part[["p25_pct", "median_pct", "p75_pct"]].to_numpy().T, atol=1e-3
        )
    return {k: rel[k] for k in cp.P.DAY_KINDS}, sites, counts
