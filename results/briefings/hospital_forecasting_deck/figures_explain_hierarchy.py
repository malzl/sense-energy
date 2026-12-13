"""Explain the forecast hierarchy, forecast reconciliation and the pairing of scenarios.

Four method slides that come before the hierarchy results:

* ``levels``: meters, sites, trusts and the national total (the sum of all trusts with complete
  readings on that day), on a map, as a tree and as one day of readings;
* ``reconcile_point``: one real half-hour where the direct forecasts of the levels do not add
  up, and the bottom-up, top-down and MinT reconciliations of it;
* ``reconcile_prob``: why quantiles do not add, with real forecasts for one half-hour;
* ``pairing``: three ways to pair the same site forecasts into scenarios, with real past days.

All values come from the day-ahead Chronos-3 Large hierarchy benchmark and the frozen donor
days of the trust-peak study. Writes ``figures/<name>.pdf`` and ``hierarchy_explain_values.tex``.
Site locations are rounded to 10 km, as on the data slide.
"""

import sys
import zlib
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast"))
import _deck as style  # noqa: E402
import probabilistic_hierarchy as ph  # noqa: E402
from chronos3_hierarchy import CONTEXT, inputs, node_grids  # noqa: E402
from copula import Copulas, error_ranks, grids  # noqa: E402

ATLAS = ROOT / "results/papers/hospital_forecasting/revision/estate_atlas_data.csv"
GEO = ROOT / "code/data/geo/sites_geo.parquet"
PROBABILISTIC = ph.DEST
W, H = 145.6, 52.6
MEMBERS = 512
NOON = 24  # the half-hour from 12:00 to 12:30 local time
VALUES = {}


# --------------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------------


def canvas():
    style.setup()
    return plt.figure(figsize=(W * style.MM, H * style.MM))


def heading(fig, x, text, y=0.975):
    fig.text(x, y, text, fontsize=6.7, weight="bold", va="top", color=style.CHARCOAL)


def note(fig, x, text, y=0.015, **kw):
    fig.text(x, y, text, fontsize=5.9, color=style.ASH, va="bottom", **kw)


def save(fig, name, title):
    fig.savefig(HERE / f"figures/{name}.pdf", metadata={"Title": title, "CreationDate": None})
    plt.close(fig)
    print(f"wrote figures/{name}.pdf")


def value(name, number, digits=1):
    if isinstance(number, str):
        VALUES[name] = number
    elif isinstance(number, float):
        VALUES[name] = f"{number:,.{digits}f}"
    else:
        VALUES[name] = f"{number:,}"


def load():
    joint, sites, meters, raw, _, arrays = inputs(1)
    grid = node_grids(1, joint, sites, meters, CONTEXT, native=True)
    with np.load(ph.LARGE.parent / "native/d01/large_c32768.npz") as archive:
        levels = np.asarray(archive["levels"], dtype=float)
    return dict(
        joint=joint,
        sites=sites.reset_index(names="pos"),
        meters=meters.reset_index(names="pos"),
        raw=raw,
        arrays=arrays,
        grid=grid,
        levels=levels,
    )


def trust_day(d, group, day):
    """Rosters, readings and native quantiles of one trust-day (meters in roster order)."""
    sites, meters = d["sites"], d["meters"]
    tm = meters.loc[meters.group.eq(group)]
    roster = tm.loc[tm.day.eq(tm.day.min())].sort_values(["site_row", "j"])
    meter_ids, meter_sites = roster.j.to_numpy(), roster.site.to_numpy()
    site_order = list(pd.unique(meter_sites))
    mday = meters.loc[meters.group.eq(group) & meters.day.eq(day)].set_index("j").loc[meter_ids]
    sday = sites.loc[sites.group.eq(group) & sites.day.eq(day)].set_index("site").loc[site_order]
    case = d["joint"].index[d["joint"].group.eq(group) & d["joint"].day.eq(day)][0]
    steps = int(sday["first"].iloc[0]) + np.arange(48)
    return dict(
        group=group,
        day=day,
        meter_ids=meter_ids,
        meter_sites=meter_sites,
        site_order=site_order,
        site_cols=sday.j.to_numpy(),
        mq=d["grid"]["meter"][mday.pos.to_numpy()],  # meters x 48 x K
        sq=d["grid"]["site"][sday.pos.to_numpy()],  # sites x 48 x K
        tq=np.asarray(d["grid"]["trust"][case]),  # 48 x K
        m_actual=d["raw"][steps[:, None], meter_ids[None, :]].astype(float),
        s_actual=d["arrays"]["y"][steps[:, None], sday.j.to_numpy()[None, :]].astype(float),
    )


def donor_template(d, group, nodes):
    """Donor-day readings and 13-level forecasts of the given nodes of one trust."""
    donors, windows = ph.donor_windows()
    with np.load(ph.DONOR / "historical_large.npz") as archive:
        np.testing.assert_array_equal(archive["row"], donors.row)
        site_grid = archive["forecast"]
    keys = pd.read_parquet(PROBABILISTIC / "donor_keys.parquet")
    with np.load(PROBABILISTIC / "donor_forecasts.npz") as archive:
        np.testing.assert_array_equal(archive["row"], keys.row)
        donor_grid = archive["forecast"]
    trust_id = ph.trust_ids()[group]
    w = windows.loc[windows.trust_id.eq(trust_id)].sort_values("day")
    y, q, complete = ph.templates(
        group,
        nodes,
        w,
        donors.loc[donors.trust_id.eq(trust_id)],
        site_grid,
        keys,
        donor_grid,
        d["raw"],
        d["arrays"],
    )
    return y, q, complete, w.day.to_numpy()


# --------------------------------------------------------------------------------------------
# 1. The four levels
# --------------------------------------------------------------------------------------------


def day_readings(d, day):
    """Readings (48 x nodes) at each level for all complete trusts of one test day."""
    out = {"meter": [], "site": [], "trust": []}
    for group in sorted(d["joint"].loc[d["joint"].day.eq(day), "group"]):
        sites = d["sites"].loc[d["sites"].group.eq(group) & d["sites"].day.eq(day)]
        meters = d["meters"].loc[d["meters"].group.eq(group) & d["meters"].day.eq(day)]
        steps = int(sites["first"].iloc[0]) + np.arange(48)
        s = d["arrays"]["y"][steps[:, None], sites.j.to_numpy()[None, :]].astype(float)
        m = d["raw"][steps[:, None], meters.j.to_numpy()[None, :]].astype(float)
        np.testing.assert_allclose(m.sum(axis=1), s.sum(axis=1), rtol=1e-5)
        out["meter"].append(m)
        out["site"].append(s)
        out["trust"].append(s.sum(axis=1, keepdims=True))
    out = {k: np.hstack(v) for k, v in out.items()}
    out["national"] = out["trust"].sum(axis=1, keepdims=True)
    return out


def roster(d):
    meters = d["meters"].drop_duplicates("j")[["group", "site", "j", "meters_per_site"]]
    assert len(meters) == 79 and meters.site.nunique() == 71 and meters.group.nunique() == 12
    return meters


def rounded_cells(sites):
    """Site positions rounded to 10 km on the British National Grid, as on the data slide."""
    geo = pd.read_parquet(GEO).set_index("site_code").loc[sites.site.unique()]
    assert geo[["eastings", "northings"]].notna().all().all()
    cells = (
        sites.drop_duplicates("site")
        .set_index("site")[["group"]]
        .join((geo[["eastings", "northings"]] / 10_000).round() * 10_000)
    )
    return cells


def draw_tree(ax, meters):
    """Levels as rows: national, trusts, sites, meters. Meters are the leaves."""
    order = meters.groupby("group").size().sort_values(ascending=False, kind="stable").index
    x, xs, xt, gap = 0.0, {}, {}, 1.4
    leaves = {}
    for group in order:
        part = meters.loc[meters.group.eq(group)]
        for site in pd.unique(part.site):
            js = part.loc[part.site.eq(site), "j"].to_numpy()
            for j in js:
                leaves[j] = x
                x += 1
            xs[site] = np.mean([leaves[j] for j in js])
        xt[group] = np.mean([xs[s] for s in pd.unique(part.site)])
        x += gap
    xn = np.mean(list(xt.values()))
    y = {"national": 3.0, "trust": 2.0, "site": 1.0, "meter": 0.0}
    line = dict(color=style.MID_GREY, lw=0.32, zorder=1)
    for group, gx in xt.items():
        ax.plot([xn, gx], [y["national"], y["trust"]], **line)
        part = meters.loc[meters.group.eq(group)]
        for site in pd.unique(part.site):
            ax.plot([gx, xs[site]], [y["trust"], y["site"]], **line)
            js = part.loc[part.site.eq(site), "j"].to_numpy()
            multi = len(js) > 1
            for j in js:
                ax.plot(
                    [xs[site], leaves[j]],
                    [y["site"], y["meter"]],
                    color=style.ORANGE if multi else style.MID_GREY,
                    lw=0.55 if multi else 0.32,
                    zorder=2 if multi else 1,
                )
    multi_leaf = meters.meters_per_site.gt(1).to_numpy()
    leaf_x = np.array([leaves[j] for j in meters.j])
    ax.scatter(leaf_x[~multi_leaf], np.zeros((~multi_leaf).sum()), s=1.6, color=style.BLUE, lw=0)
    ax.scatter(leaf_x[multi_leaf], np.zeros(multi_leaf.sum()), s=2.2, color=style.ORANGE, lw=0)
    ax.scatter(list(xs.values()), np.ones(len(xs)), s=1.6, color=style.BLUE, lw=0, zorder=3)
    ax.scatter(list(xt.values()), np.full(len(xt), 2.0), s=7, color=style.BLUE, lw=0, zorder=3)
    ax.scatter([xn], [3.0], s=16, color=style.OXFORD_BLUE, lw=0, zorder=3)
    ax.set(xlim=(-1.5, x - gap + 0.5), ylim=(-0.35, 3.35))
    ax.set_axis_off()


def levels(d):
    joint, meters = d["joint"], roster(d)
    per_day = joint.groupby("day").group.nunique()
    sites_per_day = d["sites"].groupby("day").site.nunique()
    # Example day: the most complete trusts, then the most complete sites.
    rank = pd.DataFrame({"trusts": per_day, "sites": sites_per_day})
    example = rank.sort_values(["trusts", "sites"], ascending=False).index[0]
    value("HxNationalDays", len(per_day))
    value("HxTrustsMin", int(per_day.min()))
    value("HxTrustsMax", int(per_day.max()))
    value("HxTrustsMedian", int(per_day.median()))
    value("HxExampleTrusts", int(per_day[example]))
    value("HxExampleSites", int(sites_per_day[example]))
    value("HxExampleDay", pd.Timestamp(example).strftime("%-d %B %Y").replace(" ", "~", 1))
    value("HxMeters", len(meters))
    value("HxSites", meters.site.nunique())
    value("HxTrusts", meters.group.nunique())
    value("HxMultiSites", int(meters.loc[meters.meters_per_site.gt(1)].site.nunique()))
    value("HxMultiMeters", int(meters.meters_per_site.gt(1).sum()))

    # Mean change between successive half-hours, % of the day's mean, for each node-day.
    jumps = {k: [] for k in ("meter", "site", "trust", "national")}
    for day in per_day.index:
        readings = day_readings(d, day)
        for level, values in readings.items():
            jumps[level].extend(
                100 * np.abs(np.diff(values, axis=0)).mean(axis=0) / values.mean(axis=0)
            )
    jump = {k: float(np.mean(v)) for k, v in jumps.items()}
    for k, name in [
        ("meter", "Meter"),
        ("site", "Site"),
        ("trust", "Trust"),
        ("national", "National"),
    ]:
        value(f"HxJump{name}", jump[k])
    readings = day_readings(d, example)

    fig = canvas()
    heading(fig, 0.004, "Sites and their trusts")
    heading(fig, 0.262, "Four levels")
    heading(fig, 0.600, f"Readings on {pd.Timestamp(example):%-d %B %Y}")

    # Map: rounded site cells, lines to each trust's centre.
    atlas = pd.read_csv(ATLAS)
    geo = fig.add_axes([0.0, 0.13, 0.215, 0.77])
    gpd.GeoSeries.from_wkt(
        atlas.loc[atlas.series.eq("Country outline"), "wkt_bng"], crs=27700
    ).plot(ax=geo, color=style.SHELL, edgecolor="#9C9C97", linewidth=0.4)
    cells = rounded_cells(d["sites"])
    centres = cells.groupby("group")[["eastings", "northings"]].mean()
    for group, part in cells.groupby("group"):
        cx, cy = centres.loc[group]
        for ex, ny in part[["eastings", "northings"]].drop_duplicates().to_numpy():
            geo.plot([ex, cx], [ny, cy], color=style.ASH, lw=0.35, zorder=2)
    counts = cells.groupby(["eastings", "northings"]).size().rename("n").reset_index()
    geo.scatter(
        counts.eastings,
        counts.northings,
        s=5.0 * counts.n,
        color=style.BLUE,
        edgecolors="white",
        linewidths=0.2,
        zorder=3,
    )
    geo.scatter(
        centres.eastings,
        centres.northings,
        s=9,
        marker="s",
        color=style.OXFORD_BLUE,
        edgecolors="white",
        linewidths=0.3,
        zorder=4,
    )
    geo.set(xlim=(100_000, 665_000), ylim=(0, 672_000))
    geo.set_axis_off()
    key = fig.add_axes([0.004, 0.02, 0.25, 0.09])
    key.set(xlim=(0, 1), ylim=(0, 1))
    key.set_axis_off()
    key.scatter(0.03, 0.5, s=10, color=style.BLUE, edgecolors="white", linewidths=0.2)
    key.text(0.07, 0.5, "Sites", va="center", fontsize=5.9)
    key.scatter(0.33, 0.5, s=9, marker="s", color=style.OXFORD_BLUE)
    key.text(0.37, 0.5, "Trust centre", va="center", fontsize=5.9)

    # Tree with row labels.
    tree = fig.add_axes([0.335, 0.235, 0.235, 0.67])
    draw_tree(tree, meters)
    rows = [
        (3.0, "National", f"Sum of {int(per_day.min())} to {int(per_day.max())}\ncomplete trusts"),
        (2.0, "Trusts", f"{meters.group.nunique()}"),
        (1.0, "Sites", f"{meters.site.nunique()}"),
        (0.0, "Meters", f"{len(meters)}"),
    ]
    label = fig.add_axes([0.262, 0.235, 0.07, 0.67], sharey=tree)
    label.set_axis_off()
    label.set(xlim=(0, 1))
    for yy, name, count in rows:
        label.text(0.0, yy + 0.09, name, fontsize=6.3, va="bottom", color=style.CHARCOAL)
        label.text(0.0, yy - 0.02, count, fontsize=5.7, va="top", color=style.ASH, linespacing=1.0)
    note(
        fig,
        0.262,
        f"Orange: {meters.loc[meters.meters_per_site.gt(1)].site.nunique()} sites with "
        "more than one meter.",
        y=0.03,
    )

    # Readings at each level on the example day, one small panel for each row.
    order = [("national", 3.0), ("trust", 2.0), ("site", 1.0), ("meter", 0.0)]
    top, bottom = 0.905, 0.235
    hours = np.arange(48) / 2 + 0.25
    for level, yy in order:
        centre = bottom + (yy + 0.35) * (top - bottom) / 3.7
        ax = fig.add_axes([0.62, centre - 0.065, 0.25, 0.13])
        values = readings[level]
        share = 100 * values / values.mean(axis=0)
        lw, alpha = {"meter": (0.35, 0.32), "site": (0.35, 0.32), "trust": (0.55, 0.6)}.get(
            level, (1.0, 1.0)
        )
        color = style.OXFORD_BLUE if level == "national" else style.BLUE
        ax.plot(hours, share, color=color, lw=lw, alpha=alpha)
        ax.set(xlim=(0, 24), ylim=(0, 260))
        ax.set_yticks([0, 100, 200], ["0", "100%", "200%"])
        ax.axhline(100, color=style.ASH, lw=0.35, ls=(0, (2, 2)), zorder=0)
        ax.tick_params(labelsize=5.4, length=1.6, pad=1.2)
        ax.set_xticks([0, 6, 12, 18, 24])
        if level != "meter":
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Local time (hour)", fontsize=5.8, labelpad=0.5)
        ax.text(
            1.035,
            0.5,
            f"{jump[level]:.1f}%",
            transform=ax.transAxes,
            fontsize=6.6,
            va="center",
            color=style.CHARCOAL,
        )
        ax.text(
            0.012,
            0.96,
            f"{values.shape[1]} {level}s" if values.shape[1] > 1 else "National total",
            transform=ax.transAxes,
            fontsize=5.4,
            va="top",
            color=style.ASH,
        )
    note(
        fig,
        0.60,
        "Lines: % of the daily mean of each meter, site or trust.\n"
        "Right: mean change between half-hours (all test days).",
        y=0.0,
    )
    save(fig, "levels", "Meters, sites, trusts and the national total")
    return example, jump


# --------------------------------------------------------------------------------------------
# 2. Point reconciliation: one real half-hour
# --------------------------------------------------------------------------------------------


def example_group(d):
    """The trust with a multi-meter site and the most complete trust-days."""
    meters = roster(d)
    candidates = meters.loc[meters.meters_per_site.gt(1), "group"].unique()
    days = d["joint"].groupby("group").size().loc[candidates]
    return days.sort_values(ascending=False, kind="stable").index[0]


def typical_day(d, group, p50):
    """The trust-day with the median daily gap between the direct trust median and the sum
    of the direct site medians (a typical amount of disagreement)."""
    gaps = []
    for day in d["joint"].loc[d["joint"].group.eq(group), "day"].sort_values():
        t = trust_day(d, group, day)
        gap = np.abs(t["tq"][:, p50] - t["sq"][:, :, p50].sum(axis=0)).mean()
        gaps.append((gap / t["s_actual"].sum(axis=1).mean(), day))
    gaps.sort()
    return gaps[len(gaps) // 2][1]


def coherent_integers(x, S):
    """Whole numbers for a coherent vector that still add up: the meters are rounded to the
    rounded total by largest remainder, and each sum is taken from the rounded meters."""
    m = S.shape[1]
    leaves = np.floor(x[:m])
    extra = int(round(x[:m].sum())) - int(leaves.sum())
    leaves[np.argsort(leaves - x[:m], kind="stable")[:extra]] += 1
    out = S @ leaves
    assert np.abs(out - x).max() < 1.5
    return out


def box(ax, x, y, text, label, edge=style.ASH, w=0.16, h=0.19):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.0,rounding_size=0.025",
            facecolor="white",
            edgecolor=edge,
            linewidth=0.6 if edge != style.ASH else 0.45,
            zorder=3,
        )
    )
    ax.text(x, y + 0.045, label, ha="center", va="center", fontsize=5.4, color=style.ASH, zorder=4)
    ax.text(x, y - 0.035, text, ha="center", va="center", fontsize=7.0, zorder=4)


def reconcile_point(d):
    levels_ = list(d["levels"])
    p50 = levels_.index(0.5)
    group = example_group(d)
    day = typical_day(d, group, p50)
    t = trust_day(d, group, day)
    meter_ids, meter_sites, site_order = t["meter_ids"], t["meter_sites"], t["site_order"]
    S, multi = ph.summing_matrix(meter_sites)
    assert len(multi) == 1 and len(site_order) == 3 and len(meter_ids) == 4
    m = len(meter_ids)
    sites = d["sites"]
    site_col = sites[["site", "j"]].drop_duplicates().set_index("site").j
    groups_sorted = sorted(sites.group.unique())
    nodes = [
        ("meter", j) if s in multi else ("site", site_col[s])
        for j, s in zip(meter_ids, meter_sites, strict=True)
    ]
    nodes += [("site", site_col[s]) for s in multi] + [("trust", groups_sorted.index(group))]
    y_d, q_d, complete, _ = donor_template(d, group, nodes)
    y_d[:, :, -1] = y_d[:, :, :m].sum(axis=2)
    keep = complete & np.isfinite(y_d).all(axis=(1, 2))
    residuals = (y_d[keep] - q_d[keep][..., 6]).reshape(-1, len(nodes))
    G, lam = ph.mint_projection(S, residuals)
    meter_scale, _ = ph.training_scales(d["raw"], d["arrays"])

    multi_col = site_order.index(multi[0])
    direct = np.concatenate(
        [t["mq"][:, NOON, p50], [t["sq"][multi_col, NOON, p50]], [t["tq"][NOON, p50]]]
    )
    bottom_up = S @ direct[:m]
    shares = meter_scale[meter_ids] / meter_scale[meter_ids].sum()
    top_down = S @ (direct[-1] * shares)
    mint = S @ (G @ direct)
    for name, x in [("bottom-up", bottom_up), ("top-down", top_down), ("MinT", mint)]:
        np.testing.assert_allclose(x[m:], S[m:] @ x[:m], rtol=1e-9, err_msg=name)
    site_direct = t["sq"][:, NOON, p50]
    sites_sum = site_direct.sum()
    meters_sum = direct[[i for i, s in enumerate(meter_sites) if s == multi[0]]].sum()
    trust_gap = direct[-1] - sites_sum
    value("HxPointDay", pd.Timestamp(day).strftime("%-d %B %Y").replace(" ", "~", 1))
    value("HxPointTrust", float(direct[-1]), 0)
    value("HxPointSitesSum", float(sites_sum), 0)
    value("HxPointGap", abs(int(round(direct[-1]) - round(sites_sum))))
    value("HxPointGapPct", float(100 * abs(trust_gap) / direct[-1]), 1)
    value("HxPointDonorDays", int(keep.sum()))
    value("HxPointShrinkage", float(lam), 2)

    # Tree positions: trust, three sites, four meters (the order of the roster).
    site_x = {s: x for s, x in zip(site_order, (0.16, 0.5, 0.84), strict=True)}
    meter_x, offsets = [], {}
    for s in meter_sites:
        k = offsets.get(s, 0)
        offsets[s] = k + 1
        n = int((meter_sites == s).sum())
        meter_x.append(site_x[s] + (k - (n - 1) / 2) * 0.19)
    site_names = {s: f"Site {i + 1}" for i, s in enumerate(site_order)}
    meter_names = []
    for s in meter_sites:
        n = int((meter_sites == s).sum())
        if n == 1:
            meter_names.append(f"Meter of {site_names[s].lower()}")
        else:
            meter_names.append(
                f"Meter {site_names[s][-1]}{'ab'[sum(1 for x in meter_names if x.startswith('Meter ' + site_names[s][-1]))]}"
            )

    fig = canvas()
    heading(fig, 0.004, "Direct forecast of each level at 12:00, kWh")
    heading(fig, 0.555, "Three ways to make the levels add up, kWh")
    ax = fig.add_axes([0.0, 0.10, 0.52, 0.78])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    y_t, y_s, y_m = 0.84, 0.50, 0.14
    for s in site_order:
        ax.plot([0.5, site_x[s]], [y_t - 0.095, y_s + 0.095], color=style.MID_GREY, lw=0.6)
    for s, x in zip(meter_sites, meter_x, strict=True):
        ax.plot([site_x[s], x], [y_s - 0.095, y_m + 0.095], color=style.MID_GREY, lw=0.6)
    box(ax, 0.5, y_t, f"{direct[-1]:,.0f}", "Trust", edge=style.TEXT_ORANGE)
    for s in site_order:
        is_multi = s in multi
        box(
            ax,
            site_x[s],
            y_s,
            f"{site_direct[site_order.index(s)]:,.0f}",
            site_names[s],
            edge=style.TEXT_ORANGE if is_multi else style.ASH,
        )
    for k, (x, name) in enumerate(zip(meter_x, meter_names, strict=True)):
        box(ax, x, y_m, f"{direct[k]:,.0f}", name.replace("Meter of site ", "Meter "))
    shown_gap = round(direct[-1]) - round(sites_sum)
    ax.text(
        0.6,
        y_t,
        f"The sites add to {sites_sum:,.0f}.\nDifference: {shown_gap:+,d}",
        fontsize=6.2,
        color=style.TEXT_ORANGE,
        va="center",
    )
    ax.text(
        site_x[multi[0]] + 0.1,
        y_s - 0.15,
        f"Its meters\nadd to {meters_sum:,.0f}.",
        fontsize=6.2,
        color=style.TEXT_ORANGE,
        va="center",
    )

    table = fig.add_axes([0.555, 0.44, 0.44, 0.46])
    table.set(xlim=(0, 1), ylim=(0, 1))
    table.set_axis_off()
    columns = [
        (name, coherent_integers(x, S))
        for name, x in [("Bottom-up", bottom_up), ("Top-down", top_down), ("MinT", mint)]
    ]
    # Bottom-up keeps the meter forecasts: the table must show the numbers of the tree.
    np.testing.assert_array_equal(columns[0][1][:m], np.round(direct[:m]))
    rows = [("Trust", len(direct) - 1)]
    for s in site_order:
        if s in multi:
            rows.append((site_names[s], m))
            rows += [("   " + meter_names[i], i) for i, ms in enumerate(meter_sites) if ms == s]
        else:
            rows.append((site_names[s], list(meter_sites).index(s)))
    xs = [0.58, 0.79, 0.995]
    for x, (name, _) in zip(xs, columns, strict=True):
        table.text(
            x, 0.98, name, ha="right", va="top", fontsize=6.5, color=style.BLUE, weight="bold"
        )
    table.plot([0, 1], [0.83, 0.83], color=style.ASH, lw=0.5)
    step = 0.74 / (len(rows) - 1)
    for r, (name, index) in enumerate(rows):
        yy = 0.72 - r * step * 0.92
        table.text(0.0, yy, name, va="center", fontsize=6.5)
        for x, (_, values) in zip(xs, columns, strict=True):
            table.text(x, yy, f"{values[index]:,.0f}", ha="right", va="center", fontsize=6.6)
    definitions = [
        ("Bottom-up", "keeps the meter forecasts and adds them."),
        ("Top-down", "divides the trust forecast by past shares."),
        ("MinT", "weights all levels by their past errors:"),
    ]
    for k, (name, text) in enumerate(definitions):
        fig.text(0.555, 0.375 - k * 0.07, name, fontsize=6.1, weight="bold", va="center")
        fig.text(0.645, 0.375 - k * 0.07, text, fontsize=6.1, va="center")
    fig.text(
        0.645,
        0.14,
        r"$\tilde{y} = S\,(S^{\top}W^{-1}S)^{-1}\,S^{\top}W^{-1}\,\hat{y}$",
        fontsize=6.8,
        va="center",
    )
    fig.text(
        0.555,
        0.035,
        "S adds meters into sites and the trust. W: covariance of past errors.",
        fontsize=5.6,
        color=style.ASH,
        va="center",
    )
    save(fig, "reconcile_point", "Point forecast reconciliation for one half-hour")
    return group, day


# --------------------------------------------------------------------------------------------
# 3. Probabilistic reconciliation and 4. pairing: one trust with six single-meter sites
# --------------------------------------------------------------------------------------------


def first_trust_day(d, sites_wanted=6):
    """The first complete trust-day of the trust used on the trust-path slide (six sites)."""
    joint = d["joint"].sort_values(["day", "group"])
    case = joint.loc[joint.sites.eq(sites_wanted)].iloc[0]
    return case.group, case.day


def site_scenarios(d, group, day):
    """Marginal values and the real pairings of the coherent study for one trust-day.

    All sites of the trust have one meter, so the meter pairings of the study apply to the
    sites unchanged; the saved shared-day trust paths check this."""
    t = trust_day(d, group, day)
    assert len(t["meter_ids"]) == len(t["site_order"])
    sites = d["sites"]
    site_col = sites[["site", "j"]].drop_duplicates().set_index("site").j
    nodes = [("site", site_col[s]) for s in t["site_order"]]
    y_d, q_d, complete, donor_days = donor_template(d, group, nodes)
    keep = complete & np.isfinite(y_d).all(axis=(1, 2))
    _, site_scale = ph.training_scales(d["raw"], d["arrays"])
    scale = site_scale[[site_col[s] for s in t["site_order"]]]
    z = error_ranks(y_d[keep], q_d[keep], scale)
    margin = grids(np.moveaxis(t["sq"], 0, 1), MEMBERS, d["levels"])  # members x 48 x sites
    stamp = [zlib.crc32(group.encode()), pd.Timestamp(day).toordinal()]
    ranks = {
        family: rank
        for family, rank in Copulas(z).ranks(np.random.default_rng([ph.SEED, *stamp]), MEMBERS)
        if family in ("iid", "empirical_time", "empirical")
    }
    paths = {k: np.take_along_axis(margin, r, axis=0) for k, r in ranks.items()}
    joint = d["joint"].reset_index(drop=True)
    case = joint.index[joint.group.eq(group) & joint.day.eq(day)][0]
    with np.load(PROBABILISTIC / "trust_paths.npz") as archive:
        saved = archive["bu_shared_day"][case]
    np.testing.assert_allclose(paths["empirical"].sum(axis=2), saved, rtol=1e-5, atol=1e-3)
    return dict(
        t=t,
        z=z,
        donor_days=donor_days[keep],
        scale=scale,
        margin=margin,
        paths=paths,
        y_d=y_d[keep],
        q_d=q_d[keep],
    )


def noon_gap(d, group, day):
    """Sum of the site 90th percentiles minus the 90th percentile of independent sums."""
    rng = np.random.default_rng(
        [ph.SEED, zlib.crc32(group.encode()), pd.Timestamp(day).toordinal()]
    )
    t = trust_day(d, group, day)
    m = grids(np.moveaxis(t["sq"], 0, 1), MEMBERS, d["levels"])[:, NOON]
    iid = np.stack([rng.permutation(m[:, k]) for k in range(m.shape[1])], axis=1).sum(axis=1)
    q90 = np.quantile(m, 0.9, axis=0, method="inverted_cdf").sum()
    return (q90 - np.quantile(iid, 0.9, method="inverted_cdf")) / np.median(m, axis=0).sum()


def prob_example(d):
    """A trust whose sites fit in one table (three to eight sites, one meter each), where the
    effect of the pairing is largest on a typical day, and that typical day (median gap)."""
    meters = roster(d)
    shape = meters.groupby("group").agg(sites=("site", "nunique"), meters=("j", "size"))
    eligible = shape.loc[shape.sites.between(3, 8) & shape.sites.eq(shape.meters)].index
    gaps = {
        group: sorted(
            (noon_gap(d, group, day), day)
            for day in d["joint"].loc[d["joint"].group.eq(group), "day"]
        )
        for group in sorted(eligible)
    }
    group = max(gaps, key=lambda g: gaps[g][len(gaps[g]) // 2][0])
    return group, gaps[group][len(gaps[group]) // 2][1]


def coherence_summary():
    """Study-wide effect of adding quantiles instead of scenarios (equal trust weights)."""
    c = pd.read_csv(PROBABILISTIC / "coherence.csv")
    out = {}
    for method in ("bu_independent", "bu_shared_day"):
        gap = 100 * (c[f"{method}_q90_kwh"] - c.summed_meter_q90_kwh) / c.trust_mean_kwh
        width = c[f"{method}_q90_kwh"] - c[f"{method}_q10_kwh"]
        summed = c.summed_meter_q90_kwh - c.summed_meter_q10_kwh
        out[method] = (
            float(gap.abs().groupby(c.group).mean().mean()),
            float(100 * (1 - (width / summed).groupby(c.group).mean().mean())),
        )
    median_gap = float(
        (100 * c.direct_median_gap_kwh / c.trust_mean_kwh).groupby(c.group).mean().mean()
    )
    return out, median_gap, len(c)


def rug(ax, values, y, color, label_x=None):
    values = np.sort(values)
    lo, hi = np.quantile(values, [0.1, 0.9], method="inverted_cdf")
    ax.plot(values, np.full_like(values, y + 0.17), "|", ms=4.2, mew=0.4, color=color, alpha=0.45)
    ax.plot([lo, hi], [y, y], "-", lw=2.2, color=color, solid_capstyle="butt")
    ax.plot([hi], [y], marker="o", ms=3.0, color=color)
    return lo, hi


def reconcile_prob(d, example):
    day = example["t"]["day"]
    margin, paths = example["margin"], example["paths"]
    n_sites = margin.shape[2]
    total = {
        "iid": paths["iid"][:, NOON].sum(axis=1),
        "empirical": paths["empirical"][:, NOON].sum(axis=1),
        "together": np.sort(margin[:, NOON], axis=0).sum(axis=1),
    }
    q90_parts = np.quantile(margin[:, NOON], 0.9, axis=0, method="inverted_cdf").sum()
    summary, median_gap, trust_days = coherence_summary()
    value("HxProbSites", n_sites)
    value("HxProbDay", pd.Timestamp(day).strftime("%-d %B %Y").replace(" ", "~", 1))
    value("HxProbSumQninety", float(q90_parts), 0)
    for key, name in [("iid", "Indep"), ("empirical", "Shared"), ("together", "Together")]:
        value(f"HxProbQninety{name}", float(np.quantile(total[key], 0.9, method="inverted_cdf")), 0)
        lo, hi = np.quantile(total[key], [0.1, 0.9], method="inverted_cdf")
        value(f"HxProbWidth{name}", float(hi - lo), 0)
    value("HxQninetyIndep", summary["bu_independent"][0])
    value("HxQninetyShared", summary["bu_shared_day"][0])
    value("HxNarrowIndep", summary["bu_independent"][1], 0)
    value("HxNarrowShared", summary["bu_shared_day"][1], 0)
    value("HxMedianGap", median_gap)
    value("HxTrustDays", trust_days)

    fig = canvas()
    heading(fig, 0.004, "Five of 512 scenarios at 12:00, kWh")
    heading(fig, 0.385, "Trust total at 12:00 from three pairings")
    heading(fig, 0.785, f"All {trust_days} trust-days")

    # A: scenarios as rows, sites as columns, the trust total as the sum.
    table = fig.add_axes([0.004, 0.14, 0.35, 0.74])
    table.set(xlim=(0, 1), ylim=(0, 1))
    table.set_axis_off()
    cols = np.linspace(0.07, 0.74, n_sites)
    table.text(
        (cols[0] + cols[-1]) / 2 - 0.03,
        0.99,
        "Sites",
        ha="center",
        va="center",
        fontsize=6.0,
        color=style.ASH,
    )
    for k, x in enumerate(cols):
        table.text(x, 0.9, f"{k + 1}", ha="right", va="center", fontsize=6.0, color=style.ASH)
    table.text(
        0.995, 0.9, "Trust", ha="right", va="center", fontsize=6.3, weight="bold", color=style.BLUE
    )
    table.plot([0, 1], [0.84, 0.84], color=style.ASH, lw=0.5)
    shown = paths["empirical"][:5, NOON]
    for r, row in enumerate(shown):
        yy = 0.74 - r * 0.125
        for x, v in zip(cols, row, strict=True):
            table.text(x, yy, f"{v:,.0f}", ha="right", va="center", fontsize=6.4)
        table.text(
            0.995,
            yy,
            f"{row.sum():,.0f}",
            ha="right",
            va="center",
            fontsize=6.6,
            weight="bold",
            color=style.BLUE,
        )
    table.text(
        0.5,
        0.1,
        "...  512 scenarios in all",
        ha="center",
        va="center",
        fontsize=6.0,
        color=style.ASH,
    )
    note(
        fig,
        0.004,
        "Each row is one possible day for all sites, at 12:00.\nWe add each row, then take quantiles of the sums.",
        y=0.0,
    )

    # B: three pairings of the same site forecasts.
    ax = fig.add_axes([0.468, 0.27, 0.29, 0.6])
    rows = [
        ("together", "All move\ntogether", style.TEXT_TEAL, 2),
        ("empirical", "Shared\npast day", style.BLUE, 1),
        ("iid", "Independent\ndraws", style.ASH, 0),
    ]
    low, high = np.quantile(total["together"], [0.005, 0.995], method="inverted_cdf")
    for key, _, color, y in rows:
        inside = total[key][(total[key] >= low) & (total[key] <= high)]
        rug(ax, inside, y, color)
        q90 = np.quantile(total[key], 0.9, method="inverted_cdf")
        ax.text(
            q90 - 0.012 * (high - low),
            y - 0.12,
            f"{q90:,.0f}",
            fontsize=5.8,
            color=color,
            ha="right",
            va="top",
        )
    ax.set_xlim(low, high)
    ax.axvline(q90_parts, color=style.TEXT_ORANGE, lw=0.8, ls=(0, (3, 1.5)))
    ax.text(
        q90_parts - 0.012 * (high - low),
        2.62,
        f"Sum of the {n_sites} sites'\n90th percentiles: {q90_parts:,.0f}",
        color=style.TEXT_ORANGE,
        fontsize=5.7,
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"),
        zorder=5,
    )
    ax.set_yticks([y for *_, y in rows], [label for _, label, _, _ in rows])
    ax.tick_params(axis="y", length=0, labelsize=6.0)
    ax.set(ylim=(-0.45, 3.25), xlabel="Trust import at 12:00 (kWh)")
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    note(
        fig,
        0.385,
        "Ticks: 512 sums (outer 1% not shown). Bars: middle 80%.\nDots: 90th percentile.",
        y=0.0,
    )

    # C: the study-wide effect.
    right = fig.add_axes([0.785, 0.14, 0.215, 0.74])
    right.set(xlim=(0, 1), ylim=(0, 1))
    right.set_axis_off()
    right.text(
        0.0,
        0.97,
        "Summed scenarios compared\nwith summed meter quantiles",
        fontsize=5.9,
        color=style.ASH,
        va="top",
    )
    entries = [
        ("Independent draws", summary["bu_independent"], style.ASH),
        ("Shared past day", summary["bu_shared_day"], style.BLUE),
    ]
    for k, (name, (gap, narrow), color) in enumerate(entries):
        yy = 0.66 - k * 0.36
        right.text(0.0, yy, name, fontsize=6.2, weight="bold", color=color, va="center")
        right.text(
            0.0, yy - 0.11, f"90th percentile differs by {gap:.1f}%", fontsize=6.1, va="center"
        )
        right.text(
            0.0, yy - 0.2, f"80% interval is {narrow:.0f}% narrower", fontsize=6.1, va="center"
        )
    note(fig, 0.785, "Differences: % of the trust mean.\nEqual weight for each trust.", y=0.0)
    save(fig, "reconcile_prob", "Quantiles of a sum from scenarios")


def shared_day_ids(z, group, day):
    """The past day of each shared-day scenario of the study, replaying the random draws of
    `copula.Copulas.ranks` (same seed and order of draws)."""
    rng = np.random.default_rng(
        [ph.SEED, zlib.crc32(group.encode()), pd.Timestamp(day).toordinal()]
    )
    rng.standard_normal((MEMBERS, z.shape[1], z.shape[2]))
    rng.chisquare(4, size=(MEMBERS, 1, 1))
    count = len(z)
    return np.concatenate([rng.permutation(count) for _ in range((MEMBERS + count - 1) // count)])[
        :MEMBERS
    ]


def pairing(d):
    from scipy.special import ndtri
    from scipy.stats import norm

    group, day = first_trust_day(d)
    ex = site_scenarios(d, group, day)
    z, t = ex["z"], ex["t"]
    past = int(shared_day_ids(z, group, day)[0])
    n_sites, n_days = z.shape[2], z.shape[0]
    rng = np.random.default_rng([ph.SEED + 7, zlib.crc32(group.encode())])
    others = np.delete(np.arange(n_days), past)
    own_days = rng.choice(others, size=n_sites, replace=False)
    patterns = {
        "iid": ndtri((np.argsort(rng.random((n_days, 48, n_sites)), axis=0)[0] + 0.5) / n_days),
        "empirical_time": np.stack([z[own_days[k], :, k] for k in range(n_sites)], axis=1),
        "empirical": z[past],
    }
    value("HxPairSites", n_sites)
    value("HxPairDay", pd.Timestamp(day).strftime("%-d %B %Y").replace(" ", "~", 1))
    value("HxPairPastDays", n_days)
    value("HxPairCopies", MEMBERS // n_days)
    value(
        "HxPairPastDay",
        pd.Timestamp(ex["donor_days"][past]).strftime("%-d %B %Y").replace(" ", "~", 1),
    )
    _, windows = ph.donor_windows()
    per_trust = windows.groupby("trust_id").size()
    value("HxPastDaysMin", int(per_trust.min()))
    value("HxPastDaysMax", int(per_trust.max()))

    fig = canvas()
    heading(fig, 0.004, "1. Errors on one past day")
    heading(fig, 0.355, "2. Its rank picks a value")
    heading(fig, 0.60, "3. Scenario 1 from three pairings")

    # A: standardised errors of the past day, sites x half-hours.
    cmap = LinearSegmentedColormap.from_list("error", [style.BLUE, "white", style.ORANGE])
    heat = fig.add_axes([0.055, 0.36, 0.265, 0.5])
    heat.imshow(
        z[past].T,
        aspect="auto",
        cmap=cmap,
        vmin=-2.2,
        vmax=2.2,
        extent=(0, 24, n_sites + 0.5, 0.5),
        interpolation="nearest",
    )
    heat.set_yticks(np.arange(1, n_sites + 1), [f"Site {k}" for k in range(1, n_sites + 1)])
    heat.set_xticks([0, 6, 12, 18, 24])
    heat.set_xlabel("Local time (hour)", fontsize=5.8, labelpad=1.0)
    heat.tick_params(labelsize=5.6, length=1.6, pad=1.2)
    for side in heat.spines.values():
        side.set_visible(False)
    bar = fig.add_axes([0.055, 0.115, 0.265, 0.035])
    bar.imshow(
        np.linspace(-2.2, 2.2, 200)[None, :], aspect="auto", cmap=cmap, extent=(-2.2, 2.2, 0, 1)
    )
    bar.set_yticks([])
    bar.set_xticks([-2, 0, 2], ["Below the\nmedian", "At the\nmedian", "Above the\nmedian"])
    bar.tick_params(labelsize=5.3, length=0, pad=1.5)
    for side in bar.spines.values():
        side.set_visible(False)

    # B: the rank of the past day's error picks today's value for one site and half-hour.
    site = int(np.argmax(np.median(t["sq"][:, NOON, :], axis=1)))
    probability = (np.arange(MEMBERS) + 0.5) / MEMBERS
    values = np.sort(grids(t["sq"][site, NOON][None, :], MEMBERS, d["levels"])[:, 0])
    p = float(norm.cdf(z[past, NOON, site]))
    pick = float(np.interp(p, probability, values))
    curve = fig.add_axes([0.405, 0.30, 0.17, 0.56])
    curve.plot(100 * probability, values, color=style.BLUE, lw=1.1)
    dash = dict(color=style.TEXT_ORANGE, lw=0.8, ls=(0, (2, 1.4)))
    low, high = np.quantile(values, [0.01, 0.99])
    bottom = low - 0.08 * (high - low)
    curve.plot([100 * p, 100 * p], [bottom, pick], **dash)
    curve.plot([0, 100 * p], [pick, pick], **dash)
    curve.scatter([100 * p], [pick], s=9, color=style.TEXT_ORANGE, zorder=3)
    curve.set(xlim=(0, 100), xticks=[0, 50, 100], ylim=(bottom, high + 0.08 * (high - low)))
    curve.set_xlabel("Percentile of today's forecast", fontsize=5.8, labelpad=1.0)
    curve.set_ylabel(f"Site {site + 1} at 12:00 (kWh)", fontsize=5.8, labelpad=1.0)
    curve.tick_params(labelsize=5.6, length=1.6, pad=1.2)
    curve.grid(axis="y")
    curve.text(
        100 * p - 3,
        bottom + 0.04 * (high - low),
        f"{100 * p:.0f}th percentile\nof past errors",
        fontsize=5.5,
        color=style.TEXT_ORANGE,
        va="bottom",
        ha="right",
    )
    value("HxPairPercentile", int(round(100 * p)))
    note(
        fig,
        0.355,
        f"At 12:00 this day's error ranks at\nthe {100 * p:.0f}th percentile of {n_days} past days.\n"
        f"Scenario 1 takes today's {100 * p:.0f}th.",
        y=0.0,
    )

    # C: which percentile scenario 1 takes at each site and half-hour, for each pairing.
    panels = [
        ("iid", "Independent\ndraws"),
        ("empirical_time", "Own past day\nfor each site"),
        ("empirical", "One shared\npast day"),
    ]
    for k, (key, label) in enumerate(panels):
        ax = fig.add_axes([0.715, 0.675 - k * 0.235, 0.27, 0.19])
        ax.imshow(
            patterns[key].T,
            aspect="auto",
            cmap=cmap,
            vmin=-2.2,
            vmax=2.2,
            extent=(0, 24, n_sites + 0.5, 0.5),
            interpolation="nearest",
        )
        ax.set_yticks([])
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.tick_params(labelsize=5.6, length=1.6, pad=1.2, labelbottom=k == 2)
        for side in ax.spines.values():
            side.set_visible(False)
        fig.text(0.705, 0.675 - k * 0.235 + 0.095, label, ha="right", va="center", fontsize=6.0)
    fig.text(0.85, 0.125, "Local time (hour)", ha="center", va="center", fontsize=5.8)
    note(
        fig,
        0.62,
        "Rows: the six sites. Colour: the percentile\nof today's forecast that scenario 1 takes.",
        y=0.0,
    )
    save(fig, "pairing", "Three ways to pair site forecasts into scenarios")


def main():
    d = load()
    levels(d)
    reconcile_point(d)
    reconcile_prob(d, site_scenarios(d, *prob_example(d)))
    pairing(d)
    text = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in VALUES.items())
    (HERE / "hierarchy_explain_values.tex").write_text(
        "% Written by figures_explain_hierarchy.py.\n" + text
    )
    print(text)


if __name__ == "__main__":
    main()
