"""Panels on clusters of NHS sites: evidence, sites without beds, building age, trusts. Style of the live article.

    python figures.py [evidence] [beds] [age] [trust]
Reads the aggregate tables in clusters/; site values stay in private/. Writes clusters/figures/*.pdf, .png, _data.csv.
"""

import sys

import numpy as np
import pandas as pd
from hypotheses import controls, fit, without_beds
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matrix import OUT, PRIV, ROOT, YEARS, build

sys.path.insert(0, str(ROOT / "results/experiments/clinical_review/profiles/figure_agent/current"))
from _current_fig45 import N, axes_mm, figure  # noqa: E402

FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
N.OUT = FIG
LW, TICK, LABEL = N.LW["secondary"], N.FONT["tick"], N.FONT["label"]
GROUPS = N.GROUP3_ORDER
COLOUR, MARKER = N.GROUP3, N.GROUP3_MARKER
ALL = "#7A7A7A"
NAME = {"acute": "Acute", "other inpatient": "Other inpatient", "other clinical": "Other clinical"}


def title(ax, text):
    ax.text(0.0, 1.03, text, transform=ax.transAxes, va="bottom", ha="left", fontsize=LABEL)


def legend(fig, handles, labels, y=0.3, x=0.5, ncol=None):
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(x, y / fig._nature_size[1]), ncol=ncol or len(labels), frameon=False, borderpad=0, fontsize=TICK, handlelength=2.0, handletextpad=0.5, columnspacing=1.6)  # fmt: skip


def size(marker):
    return 3.8 * N.MARKER_SCALE.get(marker, 1.0)


def evidence():
    """Prediction strength against the number of clusters, observed and without clusters."""
    t = pd.read_csv(OUT / "existence.csv")
    t = t[t.measure.str.fullmatch(r"strength \d")].copy()
    t["k"] = t.measure.str[-1].astype(int)
    height, left, gap, bottom, top = 50.0, 11.5, 4.5, 13.0, 5.0
    w = (168 - left - 1.5 - 3 * gap) / 4
    fig = figure(168.0, height)
    for i, p in enumerate(["all clinical sites", *GROUPS]):
        ax = axes_mm(fig, left + i * (w + gap), bottom, w, height - bottom - top)
        N.style_axis(ax)
        c, m = COLOUR.get(p, ALL), MARKER.get(p, "D")
        for year, face, ls in ((YEARS[1], "#FFFFFF", (0, (3, 1.4))), (YEARS[0], c, "-")):
            v = t[t.population.eq(p) & t.year.eq(year)].sort_values("k")
            if year == YEARS[0]:
                ax.fill_between(
                    v.k, v.null_lo, v.null_hi, color="#B8B8B8", alpha=0.45, lw=0, zorder=1
                )
            ax.plot(
                v.k,
                v.observed,
                color=c,
                ls=ls,
                lw=LW,
                marker=m,
                ms=size(m),
                mfc=face,
                mec=c,
                mew=0.7,
                zorder=3,
            )
        ax.axhline(0.8, **N.REFERENCE_LINE)
        ax.set(
            xlim=(1.6, 8.4), xticks=range(2, 9), ylim=(0, 1.03), yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0]
        )
        if i:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Prediction strength", labelpad=2)
        title(ax, "All clinical sites" if i == 0 else NAME[p])
    fig.text(
        (left + (168 - left - 1.5) / 2) / 168,
        6.3 / height,
        "Number of clusters",
        ha="center",
        va="center",
        fontsize=LABEL,
    )
    k = "#3A3A3A"
    legend(
        fig,
        [Line2D([], [], color=k, lw=LW, marker="D", ms=3.4, mfc=k, mec=k), Line2D([], [], color=k, lw=LW, ls=(0, (3, 1.4)), marker="D", ms=3.4, mfc="#FFFFFF", mec=k, mew=0.7), Patch(fc="#B8B8B8", alpha=0.45), Line2D([], [], **{k: v for k, v in N.REFERENCE_LINE.items() if k != "zorder"})],
        ["returns 2025 to 2026", "returns 2024 to 2025", "data without clusters, 95% range", "usual threshold"],
    )  # fmt: skip
    N.save(
        fig,
        "cluster_evidence",
        data=t[["year", "population", "sites", "k", "observed", "null_lo", "null_hi", "p"]],
    )


def beds():
    """Weekend load of metered sites, electricity and heat per m2 in the returns, by rooms and meals."""
    s = pd.read_parquet(PRIV / "clusters_metered.parquet")
    s = s[s.beds.notna()]
    d, _ = build(YEARS[0])
    d["no"] = without_beds(d)
    kinds = [
        (
            "Other\ninpatient,\nwith beds",
            COLOUR["other inpatient"],
            s.group.eq(1) & s.beds.eq("yes"),
            d.group.eq(1) & ~d.no,
        ),
        (
            "Other\ninpatient,\nno beds",
            COLOUR["other inpatient"],
            s.group.eq(1) & s.beds.eq("no"),
            d.group.eq(1) & d.no,
        ),
        ("Other\nclinical", COLOUR["other clinical"], s.group.eq(2), d.group.eq(2)),
    ]
    panels = [
        (
            "Metered sites, weekend",
            "Weekend demand (% of weekdays)",
            s.weekend,
            s.trust_j,
            (30, 105),
            [40, 60, 80, 100],
            False,
        ),
        (
            "All sites in England, electricity",
            "Electricity (kWh per m²)",
            d.o_elec,
            d.trust,
            (0, 250),
            [0, 50, 100, 150, 200, 250],
            True,
        ),
        (
            "All sites in England, heat",
            "Heat (kWh per m²)",
            d.o_heat,
            d.trust,
            (0, 500),
            [0, 100, 200, 300, 400, 500],
            True,
        ),
    ]
    height, left, gap, bottom, top = 60.0, 11.5, 13.0, 12.0, 5.5
    w = (168 - left - 1.5 - 2 * gap) / 3
    fig = figure(168.0, height)
    rng, rows = np.random.default_rng(0), []
    for i, (head, label, v, trust, lim, ticks, national) in enumerate(panels):
        ax = axes_mm(fig, left + i * (w + gap), bottom, w, height - bottom - top)
        N.style_axis(ax)
        for j, (name, colour, m1, m2) in enumerate(kinds):
            m = (m2 if national else m1) & v.notna()
            x, t = v[m].to_numpy(), pd.factorize(trust[m])[0]
            f = np.log(x) if national else x
            q = pd.DataFrame(dict(f=f, n=1.0)).groupby(t).sum().to_numpy()
            b = rng.exponential(size=(1999, len(q))) @ q
            mean, ci = f.mean(), np.quantile(b[:, 0] / b[:, 1], (0.025, 0.975))
            if national:
                mean, ci = np.exp(mean), np.exp(ci)
            N.distribution(
                ax,
                j,
                x[(x >= lim[0]) & (x <= lim[1])],
                colour,
                mean=mean,
                ci=tuple(ci),
                points=False,
                median=False,
                clip=lim if national else None,
            )
            if not national:  # site types keep their shape; open squares are the sites without beds
                kind = GROUPS[1 if j < 2 else 2]
                ax.scatter(
                    j + rng.uniform(-0.2, 0.2, len(x)),
                    x,
                    marker=MARKER[kind],
                    s=(size(MARKER[kind]) - 0.6) ** 2,
                    facecolor="#FFFFFF" if j == 1 else colour,
                    edgecolor=colour,
                    linewidth=0.7,
                    alpha=0.8,
                    zorder=3,
                )
            rows.append(
                dict(
                    panel=head,
                    sites_kind=name.replace("\n", " "),
                    sites=len(x),
                    trusts=len(q),
                    mean=mean,
                    lo95=ci[0],
                    hi95=ci[1],
                )
            )
        ax.set(xlim=(-0.6, 2.6), xticks=range(3), ylim=lim, yticks=ticks)
        ax.set_xticklabels([k[0] for k in kinds])
        ax.set_ylabel(label, labelpad=2)
        title(ax, head)
    t = pd.DataFrame(rows)
    print(t.round(1).to_string(index=False))
    N.save(fig, "sites_without_beds", data=t.round(2))


BINS = [(1900, 1960), (1960, 1980), (1980, 1995), (1995, 2005), (2005, 2035)]


def age():
    """Electricity and heat per m2 by mean building year, against the mean of the group, controls held fixed."""
    rows = []
    for year in YEARS:
        d, _ = build(year)
        for out in ("elec", "heat"):
            for g, name in enumerate(GROUPS):
                k = d[
                    d.group.eq(g) & d["o_" + out].notna() & d["e_mean building year"].notna()
                ].reset_index(drop=True)
                yr = k["e_mean building year"].to_numpy()
                B = np.stack([((yr >= a) & (yr < b)).astype(float) for a, b in BINS], 1)
                C = np.c_[controls(k, region=True)[:, 1:], k["e_inpatient meals"], k["n_CHP"]]
                C = C - C.mean(0)
                y = np.log(k["o_" + out]).to_numpy()
                b, _, e = fit(np.c_[B, C], y, k.trust.to_numpy())
                # Contrast with the mean over sites; its variance from the scores of the trusts.
                X = np.c_[B, C]
                inv = np.linalg.pinv(X.T @ X)
                u = np.stack([X[q].T @ e[q] for q in (k.trust == t for t in k.trust.unique())])
                V = inv @ u.T @ u @ inv * len(u) / (len(u) - 1)
                L = np.eye(len(BINS), X.shape[1])
                L[:, : len(BINS)] -= B.mean(0)
                v, se = L @ b, np.sqrt(np.diag(L @ V @ L.T))
                for j in range(len(BINS)):
                    rows.append(
                        dict(
                            year=year,
                            outcome=out,
                            group=name,
                            bin=j,
                            sites=int(B[:, j].sum()),
                            pct=100 * np.expm1(v[j]),
                            lo95=100 * np.expm1(v[j] - 1.96 * se[j]),
                            hi95=100 * np.expm1(v[j] + 1.96 * se[j]),
                        )
                    )
    t = pd.DataFrame(rows)
    height, left, gap, bottom, top = 58.0, 12.5, 14.0, 13.5, 5.5
    w = (168 - left - 1.5 - gap) / 2
    fig = figure(168.0, height)
    for i, (out, head) in enumerate((("elec", "Electricity"), ("heat", "Heat"))):
        ax = axes_mm(fig, left + i * (w + gap), bottom, w, height - bottom - top)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for j, g in enumerate(GROUPS):
            v = t[t.year.eq(YEARS[0]) & t.outcome.eq(out) & t.group.eq(g) & t.sites.ge(10)]
            x = v.bin + (j - 1) * 0.2
            ax.errorbar(
                x,
                v.pct,
                yerr=[v.pct - v.lo95, v.hi95 - v.pct],
                color=COLOUR[g],
                marker=MARKER[g],
                ms=size(MARKER[g]),
                lw=0,
                elinewidth=LW,
                mew=0,
                zorder=3,
            )
        ax.set(
            xlim=(-0.5, 4.5), xticks=range(5), ylim=(-48, 82), yticks=[-40, -20, 0, 20, 40, 60, 80]
        )
        ax.set_yticklabels(["−40", "−20", "0", "20", "40", "60", "80"])
        ax.set_xticklabels(["before 1960", "1960–79", "1980–94", "1995–2004", "since 2005"])
        ax.set_ylabel(f"{head} per m² (% from group mean)", labelpad=2)
        ax.set_xlabel("Mean building year of the site", labelpad=2)
        title(ax, head)
    legend(
        fig,
        [
            Line2D([], [], color=COLOUR[g], marker=MARKER[g], ms=size(MARKER[g]), lw=0)
            for g in GROUPS
        ],
        GROUPS,
    )
    print(t.round(1).to_string(index=False))
    N.save(fig, "building_age", data=t.round(2))


def trust():
    """Correlation of a site with the other sites of its trust and with its nearest sites from other trusts."""
    t = pd.read_csv(OUT / "hypotheses.csv")
    t = t[t.test.eq("signature") & t.measure.str.startswith("correlation with")]
    names = [("overheating", "Reported overheating"), ("electrical failure", "Reported electrical failure"), ("heat", "Heat per m²"), ("electricity", "Electricity per m²"), ("building year", "Mean building year")]  # fmt: skip
    height, left, gap, bottom, top = 46.0, 36.0, 6.0, 13.0, 5.0
    w = (168 - left - 1.5 - gap) / 2
    fig = figure(168.0, height)
    ink = N.PAIR_INK
    for i, year in enumerate(YEARS):
        ax = axes_mm(fig, left + i * (w + gap), bottom, w, height - bottom - top)
        N.style_axis(ax)
        ax.axvline(0, **N.REFERENCE_LINE)
        for j, (key, _) in enumerate(names):
            for label, face, dy in (
                ("other sites of the trust", ink, -N.DODGE),
                ("nearest sites of other trusts", "#FFFFFF", N.DODGE),
            ):
                v = t[t.year.eq(year) & t["sample"].eq(key) & t.measure.str.endswith(label)].iloc[0]
                ax.plot([v.lo95, v.hi95], [j + dy] * 2, **N.INTERVAL)
                ax.plot(
                    v.value,
                    j + dy,
                    marker="D",
                    ms=3.4,
                    mfc=face,
                    mec=ink,
                    mew=0.7,
                    ls="none",
                    zorder=7,
                )
        ax.set(
            xlim=(-0.12, 0.62),
            xticks=[0, 0.2, 0.4, 0.6],
            ylim=(len(names) - 0.5, -0.5),
            yticks=range(len(names)),
        )
        ax.set_yticklabels([n for _, n in names] if i == 0 else [])
        ax.set_xlabel("Correlation", labelpad=2)
        title(ax, "Returns " + year.replace("_", " to 20"))
    legend(fig, [Line2D([], [], marker="D", ms=3.4, mfc=f, mec=ink, mew=0.7, ls="none") for f in (ink, "#FFFFFF")], ["other sites of the same trust", "nearest sites of other trusts"])  # fmt: skip
    N.save(
        fig,
        "trust_reports",
        data=t[["year", "sample", "measure", "value", "lo95", "hi95", "sites", "trusts"]],
    )


if __name__ == "__main__":
    for name in sys.argv[1:] or ["evidence", "beds", "age", "trust"]:
        globals()[name]()
