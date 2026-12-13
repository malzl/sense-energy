"""Held-out trusts, by history available to the forecast.

Local history is limited to 2, 6 or 12 weeks. Whiskers are marginal 95% intervals
from resampling whole trusts. The top panels show site nMAE and the share of
achievable daily peak reduction with a physical battery at each site. The
bottom panels show magnitude and timing errors of the coincident trust peak.
The full-profile forecasts are summed half-hour by half-hour in those panels.
The direct comparator predicts the trust peak magnitude and timing only.

The four panels align the same forecast methods and history budgets. The
plotted values and their intervals come from the aggregate study summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from sense_energy.config import REPORTS_DIR
from sense_energy.visualization import style

WEEKS = [2, 6, 12]


def read_results(path: Path) -> pd.DataFrame:
    if path.suffix == ".json":
        table = pd.DataFrame(json.loads(path.read_text())["heldout_results"])
    else:
        table = pd.read_csv(path)
    selected = table.loc[table.scope.eq("all") & table.metric.isin(style.TRANSFER_METRICS)].copy()
    selected[["family", "weeks"]] = selected.method.str.extract(r"^(.*)_(\d+)w$")
    selected["weeks"] = selected.weeks.astype(int)
    return selected


def plot(summary: Path, output_dir: Path) -> dict[str, Path]:
    data = read_results(summary)
    style.configure_matplotlib()
    fig, axes = plt.subplots(
        2, 2, sharex=True, figsize=(style.DOUBLE_COLUMN[0], 2 * style.SINGLE_COLUMN[1])
    )
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.17, top=0.985, wspace=0.34, hspace=0.18)
    plotted = []
    for ax, (metric, ylabel) in zip(axes.flat, style.TRANSFER_METRICS.items(), strict=True):
        is_site = metric in ("site_nmae_pct", "battery_captured_pct")
        methods = [m for m in style.TRANSFER_METHODS if not is_site or m != "direct_peak"]
        # A small horizontal dodge keeps overlapping intervals visible. The
        # x tick at the centre of each group is its actual history duration.
        offsets = np.linspace(-0.32, 0.32, len(methods))
        for offset, method in zip(offsets, methods, strict=True):
            route = "site" if is_site else ("direct" if method == "direct_peak" else "bottom_up")
            g = data.loc[
                (data.metric == metric) & (data.family == method) & (data.route == route)
            ].sort_values("weeks")
            if (
                g.weeks.tolist() != WEEKS
                or not np.isfinite(g[["estimate", "lo", "hi"]]).all().all()
            ):
                raise ValueError(
                    f"Expected three finite interval estimates for {metric}/{method}/{route}"
                )
            _, color, marker, line = style.TRANSFER_METHODS[method]
            # Draw the interval separately so asymmetric bootstrap percentiles
            # are preserved even if the estimate sits outside their central range.
            x = g.weeks.to_numpy() + offset
            ax.vlines(x, g.lo, g.hi, color=color, linewidth=style.LINEWIDTH["reference"])
            ax.plot(
                x,
                g.estimate,
                marker=marker,
                linestyle=line,
                color=color,
                linewidth=style.LINEWIDTH["secondary"],
                markersize=style.MARKER_SIZE,
                markeredgewidth=style.MARKER_EDGE,
            )
            plotted.append(g)
        ax.set_ylabel(ylabel)
        ax.set_xticks(WEEKS)
        ax.set_xlim(1, 13)
        ax.margins(y=0.12)
        style.style_axis(ax, grid="y")
    for ax in axes[1]:
        ax.set_xlabel("Available site history (weeks)")
    legend = [
        Line2D(
            [],
            [],
            label=label,
            color=c,
            marker=m,
            linestyle=line,
            linewidth=style.LINEWIDTH["secondary"],
            markersize=style.MARKER_SIZE,
        )
        for label, c, m, line in style.TRANSFER_METHODS.values()
    ]
    fig.legend(
        handles=legend, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.035), frameon=False
    )
    return style.save_figure(
        fig, output_dir / "heldout_trust_history", data=pd.concat(plotted, ignore_index=True)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", type=Path, default=REPORTS_DIR / "trust_transfer" / "summary.json"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=REPORTS_DIR / "figures" / "trust_transfer"
    )
    args = parser.parse_args()
    plot(args.summary, args.output_dir)
