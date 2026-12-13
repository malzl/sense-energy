"""Fig. 1e (float fig_framework): how forecasts are scored, and the three targets.

Top: the continuous ranked probability score integrates the squared difference between the
forecast distribution function F and the step at the observation y (schematic curve; Methods,
"Assessment of forecast accuracy"). Each site's mean CRPS is divided by its mean half-hourly
import from 1 June 2023 to 30 March 2025 and multiplied by 100; the percentages are averaged over
sites; 95% intervals come from paired resampling of 14-day blocks (Methods, "Statistical
analysis").

Bottom (schematic profiles, not data): the daily peak at a site is the maximum of its 48
half-hours; the coincident peak of a trust is the maximum of the site profiles summed at each
half-hour. Possible daily profiles come from the ranks of forecast errors on the 28 most recent
complete earlier dates (Methods, "Forecasts of daily peaks and simultaneous imports").
"""

import _framework as F
import numpy as np
import pandas as pd
from _framework import N

NAME = "meta_framework_e"
H = (np.arange(48) + 0.5) / 2  # hour of day at the middle of each half-hour


def bump(centre, width):
    return np.exp(-(((H - centre) / width) ** 2))


# Three schematic site profiles with peaks at different times of day (arbitrary units).
SITES = [
    0.9 + 2.0 * bump(9.5, 2.0) + 0.7 * bump(14.0, 2.2),
    0.8 + 1.5 * bump(12.0, 2.6),
    0.5 + 1.3 * bump(15.5, 2.0) + 0.4 * bump(9.0, 1.5),
]
GLYPH = dict(x=10.0, y=40.5, w=27.0, h=14.5)  # CRPS glyph axes (mm)
SITE_BOX = dict(x=3.0, w=27.0, h=6.0, y=(23.0, 15.0, 7.0))  # site profiles (mm)
TRUST_BOX = dict(x=45.0, w=33.0, y=7.0, h=22.0)  # trust total (mm)


def main():
    fig, ax = F.canvas("half", F.ROW["bottom"])
    blue = N.ROLE["foundation"]

    # CRPS glyph (schematic distribution function and observation).
    g = F.axes_mm(fig, **GLYPH)
    N.style_axis(g)
    z = np.linspace(0, 1, 400)
    cdf = 1 / (1 + np.exp(-(z - 0.45) / 0.07))
    y_obs = 0.68
    step = (z >= y_obs).astype(float)
    g.fill_between(z, cdf, step, color=F.tint(blue, 0.3), lw=0, zorder=1)
    g.plot(z, cdf, color=blue, lw=N.LW["secondary"], zorder=2)
    g.plot(z, step, color=N.OBSERVED, lw=N.LW["secondary"], zorder=3)
    g.set_xlim(0, 1)
    g.set_ylim(0, 1.05)
    g.set_xticks([])
    g.set_yticks([0, 1])
    g.set_xlabel("Import (kWh)", labelpad=2)
    g.set_ylabel("Probability", labelpad=1)
    F.text(g, 0.30, 0.80, "$F$", ha="right", va="center", color=blue)
    F.text(g, y_obs + 0.03, 0.12, "$y$", ha="left", va="center")
    F.text(
        ax,
        GLYPH["x"] + GLYPH["w"] / 2,
        57.6,
        r"$\mathrm{CRPS}=\int[F(z)-1\{y\leq z\}]^2\,\mathrm{d}z$",
        ha="center",
        va="center",
    )
    lines = [
        "Mean CRPS of each site",
        "÷ its mean import in estimation",
        "× 100, then mean over sites",
        "95% intervals: paired resampling",
        "of 14-day blocks",
    ]
    for k, s in enumerate(lines):
        F.text(ax, 43.0, 54.0 - k * 3.0, s, va="center")

    # Peaks: three site profiles and their sum (schematic).
    F.text(
        ax,
        0,
        33.2,
        "Possible daily profiles from the ranks of errors on 28 earlier dates",
        va="center",
    )
    scale = SITE_BOX["h"] / max(s.max() for s in SITES)
    x_site = SITE_BOX["x"] + H / 24 * SITE_BOX["w"]
    for s, y0 in zip(SITES, SITE_BOX["y"], strict=True):
        ax.plot(x_site, y0 + s * scale, color=F.INK, lw=N.LW["secondary"])
        ax.plot(
            [SITE_BOX["x"], SITE_BOX["x"] + SITE_BOX["w"]],
            [y0, y0],
            color=F.LIGHT_RULE,
            lw=N.LW["reference"],
            zorder=0,
        )
        k = int(np.argmax(s))
        ax.plot(
            x_site[k],
            y0 + s[k] * scale + 1.0,
            marker="v",
            ms=F.marker_size("v") * 0.8,
            color=F.INK,
            mec="none",
            ls="none",
        )
    total = np.sum(SITES, axis=0)
    t_scale = TRUST_BOX["h"] * 0.85 / total.max()
    x_trust = TRUST_BOX["x"] + H / 24 * TRUST_BOX["w"]
    ax.plot(x_trust, TRUST_BOX["y"] + total * t_scale, color=F.INK, lw=N.LW["primary"])
    ax.plot(
        [TRUST_BOX["x"], TRUST_BOX["x"] + TRUST_BOX["w"]],
        [TRUST_BOX["y"]] * 2,
        color=F.LIGHT_RULE,
        lw=N.LW["reference"],
        zorder=0,
    )
    k = int(np.argmax(total))
    ax.plot(
        x_trust[k],
        TRUST_BOX["y"] + total[k] * t_scale + 1.2,
        marker="v",
        ms=F.marker_size("v") * 0.8,
        color=F.INK,
        mec="none",
        ls="none",
    )
    ax.annotate(
        "",
        xy=(TRUST_BOX["x"] - 2.0, 18.0),
        xytext=(SITE_BOX["x"] + SITE_BOX["w"] + 2.0, 18.0),
        arrowprops=dict(
            arrowstyle="-|>",
            lw=N.LW["reference"],
            color=F.INK,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=6,
        ),
    )
    F.text(
        ax,
        (SITE_BOX["x"] + SITE_BOX["w"] + TRUST_BOX["x"]) / 2,
        19.6,
        "sum at each\nhalf-hour",
        ha="center",
        va="bottom",
        linespacing=1.1,
    )
    F.text(
        ax, SITE_BOX["x"] + SITE_BOX["w"] / 2, 4.6, "Daily peak at a site", ha="center", va="center"
    )
    F.text(
        ax,
        SITE_BOX["x"] + SITE_BOX["w"] / 2,
        1.8,
        "maximum of 48 half-hours",
        ha="center",
        va="center",
    )
    F.text(
        ax,
        TRUST_BOX["x"] + TRUST_BOX["w"] / 2,
        4.6,
        "Coincident peak of a trust",
        ha="center",
        va="center",
    )
    F.text(
        ax,
        TRUST_BOX["x"] + TRUST_BOX["w"] / 2,
        1.8,
        "maximum of the summed profile",
        ha="center",
        va="center",
    )

    data = pd.DataFrame(
        {
            "hour": H,
            **{f"site{k + 1}_schematic": s for k, s in enumerate(SITES)},
            "sum_schematic": total,
        }
    )
    N.save(fig, NAME, data=data.round(4))


if __name__ == "__main__":
    main()
