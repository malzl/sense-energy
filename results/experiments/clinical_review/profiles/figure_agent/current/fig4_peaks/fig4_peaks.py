"""Candidate panels for Figure 4: upper-quantile score by site, lead and daily peak.

Quantile-weighted CRPS with weight alpha^2 (Gneiting & Ranjan 2011), Chronos-3 Large, meter history
alone, % of each site's mean demand during estimation. Site-level scores come from
``private/large.npz`` and ``private/peak_large.npz`` (``code/scripts/hospital_peaks/weighted.py``).
Site-level values stay in ``private/``; only group summaries are exported.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent / "fig5"),
    str(HERE.parent),
    str(HERE.parents[6] / "code/scripts/hospital_rolling"),
]

import matplotlib as mpl  # noqa: E402
from _current_fig45 import F, N, axes_mm, figure, np, pd, use_out  # noqa: E402
from _fig5 import CHP_STATES, F2, GROUP, private_dir, read  # noqa: E402
from grid import load  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402

use_out(HERE)
PRIVATE = HERE / "private"
GROUPS = [
    ("acute", "Acute"),
    ("other inpatient", "Other inpatient"),
    ("other clinical", "Other clinical"),
]
START = 15  # half-hours from the 16:30 issue to the next midnight
DATES = 6  # complete dates inside the 336 leads
BLUES = mpl.colors.LinearSegmentedColormap.from_list(
    "upper", ["#F3F8FC", "#BBD9EC", "#5FA8D3", "#0072B2", "#003F66", "#001D31"]
)


def mean(t):
    return 100 * t[..., 2] / t[..., 0]


def scores():
    a = load("main")
    with np.load(PRIVATE / "large.npz") as f:
        half = f["total"]
        assert list(f["names"][:3]) == ["n", "crps", "upper"]
    with np.load(PRIVATE / "peak_large.npz") as f:
        peak = f["total"][:, :, :DATES]
    assert (np.unique(-a["anchors"] % 48) == START).all()
    same = np.stack(
        [half[:, :, START + 48 * k : START + 48 * (k + 1)].sum(2) for k in range(DATES)], 2
    )
    return np.asarray(a["service"]), np.asarray(a["chp"]).astype(int), half, same, peak


def site_map(service, half):
    s = mean(half.sum(0).reshape(77, 56, 6, 8).sum(2))  # three-hour steps of lead
    week = mean(half.sum((0, 2)))
    w, h, left, bottom, top, gap = 111.0, 62.0, 21.0, 10.0, 2.0, 1.2
    fig = figure(w, h)
    norm = mpl.colors.LogNorm(0.5, 16)
    assert np.isfinite(s).all()
    print("map range", s.min(), s.max(), "share outside", ((s < 0.5) | (s > 16)).mean())
    row = (h - bottom - top - 2 * gap) / 77
    y = h - top
    for k, (_, name) in enumerate(GROUPS):
        i = np.where(service == k)[0]
        i = i[np.argsort(-week[i])]
        y -= row * len(i)
        ax = axes_mm(fig, left, y, w - left - 16.5, row * len(i))
        im = ax.pcolormesh(
            np.arange(57) / 8, np.arange(len(i) + 1), s[i], cmap=BLUES, norm=norm, rasterized=True
        )
        ax.set_ylim(len(i), 0)
        ax.set_yticks([])
        for e in ax.spines.values():
            e.set_visible(False)
        F.text(
            ax,
            -0.25,
            len(i) / 2,
            f"{name}\n({len(i)} sites)",
            ha="right",
            va="center",
            linespacing=1.05,
        )
        ax.set_xticks(range(8))
        ax.tick_params(axis="x", bottom=k == 2, labelbottom=k == 2)
        if k == 2:
            ax.set_xlabel("Lead (days)")
        y -= gap
    cb = fig.colorbar(
        im,
        cax=axes_mm(fig, w - 14.0, bottom, 2.2, h - bottom - top),
        extend="both",
        extendfrac=0.03,
    )
    cb.set_ticks([0.5, 1, 2, 4, 8, 16], labels=["0.5", "1", "2", "4", "8", "16"])
    cb.ax.minorticks_off()
    cb.outline.set_visible(False)
    cb.set_label(
        "Upper-weighted CRPS\n(% of mean demand)", fontsize=N.FONT["label"], linespacing=1.05
    )
    N.save(fig, "fig4_peaks_map")
    np.savez(PRIVATE / "fig4_peaks_map.npz", score=s)


def generation(service, half):
    """Reported generation status of each site, matched on its first-day CRPS."""
    b = read(private_dir("24h") / "fig5ab_buildings.csv", "24h")
    t = half[:, :, :48].sum((0, 2))
    crps = 100 * t[:, 1] / t[:, 0]
    at = np.abs(crps[:, None] - b.crps_pct.to_numpy()).argmin(1)
    assert len(set(at)) == 77 and np.allclose(crps, b.crps_pct.to_numpy()[at], atol=2e-3)
    assert (b.group.map(GROUP).to_numpy()[at] == np.array([GROUPS[k][0] for k in service])).all()
    return b.chp.to_numpy()[at]


def growth(service, chp, same, peak):
    x, y = (mean(t.sum(0))[:, -1] / mean(t.sum(0))[:, 0] for t in (peak, same))
    fig = figure(54.0, 62.0)
    ax = axes_mm(fig, 11.0, 16.0, 41.0, 41.0)
    N.style_axis(ax)
    lim = (0.9, 3.0)
    print("range", x.min(), x.max(), y.min(), y.max())
    ax.plot(lim, lim, **N.REFERENCE_LINE)
    for k in (2, 1, 0):
        for state in CHP_STATES:
            i = (service == k) & (chp == state)
            if i.any():
                F2.mark(ax, x[i], y[i], GROUPS[k][0], state, zorder=5 - k)
    assert ((y / x > 1.2) == ((y / x > 1.2) & (service == 0) & (chp == "Reported units"))).all()
    print("sites with a ratio above 1.2:", int((y / x > 1.2).sum()))
    for axis, f in ((ax.xaxis, ax.set_xscale), (ax.yaxis, ax.set_yscale)):
        f("log")
        axis.set_major_locator(mpl.ticker.FixedLocator([1, 1.5, 2, 3]))
        axis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
        axis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set(
        xlim=lim,
        ylim=lim,
        xlabel="Daily peak, date 6 / date 1",
        ylabel="Half-hours, date 6 / date 1",
    )
    kw = dict(frameon=False, handletextpad=0.4, columnspacing=0.8, loc="upper center", ncol=3)
    kw |= dict(bbox_transform=fig.transFigure, fontsize=N.FONT["tick"], borderpad=0)
    marks = [(F2.handle(g, "Reported zero")[-1],) for g, _ in GROUPS]
    fig.legend(marks, [g for g, _ in GROUPS], bbox_to_anchor=(0.5, 5.2 / 62), handlelength=0.8,
               handler_map={tuple: HandlerTuple(ndivide=None)}, **kw)  # fmt: skip
    rng = np.random.default_rng(20261221).exponential(size=(3999, same.shape[0]))
    rows = []
    for k, (_, name) in enumerate([*GROUPS, ("all", "All")]):
        i = service == k if k < 3 else service >= 0
        r = {"group": name, "sites": int(i.sum())}
        boot = {}
        for what, t in (("half_hours", same), ("daily_peak", peak)):
            v = mean(t[:, i].sum(0)).mean(0)
            b = mean(np.einsum("bg,gsdk->bsdk", rng, t[:, i])).mean(1)
            boot[what] = b[:, -1] / b[:, 0]
            r |= {f"{what}_date1": v[0], f"{what}_date6": v[-1], f"{what}_growth": v[-1] / v[0]}
            r[f"{what}_lo95"], r[f"{what}_hi95"] = np.quantile(boot[what], [0.025, 0.975])
        q = boot["half_hours"] / boot["daily_peak"]
        r["ratio"] = r["half_hours_growth"] / r["daily_peak_growth"]
        r["ratio_lo95"], r["ratio_hi95"] = np.quantile(q, [0.025, 0.975])
        rows.append(r)
    d = pd.DataFrame(rows)
    N.save(fig, "fig4_peaks_growth", data=d.round(4))
    pd.DataFrame({"service": service, "chp": chp, "peak": x, "half_hours": y}).to_csv(
        PRIVATE / "fig4_peaks_growth_sites.csv", index=False
    )
    print(json.dumps(d.round(2).to_dict("records"), indent=0))


if __name__ == "__main__":
    service, chp, half, same, peak = scores()
    site_map(service, half)
    growth(service, generation(service, half), same, peak)
