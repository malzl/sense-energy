"""Shared pieces of the figure scripts: the project style helper and the fixed names, colours and line styles."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code/src"))
from sense_energy.visualization import style  # noqa: E402

FIG = ROOT / "results/papers/icml_query_reconciliation/figures"
EXP = ROOT / "results/experiments/icml_scout"

# one colour and one line style per source of a forecast, in a fixed order
SOURCES = {
    "aggregate forecast": dict(color=style.ROLE_COLORS["foundation_model"], linestyle="-", label="direct aggregate forecast"),
    "per-step forecasts, equal ranks": dict(color=style.ROLE_COLORS["simple_baseline"], linestyle="--", label="per-step forecasts, equal ranks"),
    "per-step forecasts, independent": dict(color=style.ROLE_COLORS["reference"], linestyle=":", label="per-step forecasts, independent"),
}


def coverage_plot(aggregate, name):
    import pandas as pd

    style.configure_matplotlib()
    d = pd.read_csv(EXP / "tomography/audit_coverage.csv")
    d = d[d["aggregate"] == aggregate]
    start = d[d.source == "per-step forecast"].iloc[0]
    fig, ax = style.figure(style.SINGLE_COLUMN)
    for src, kw in SOURCES.items():
        g = d[d.source == src].sort_values("window_steps")
        x = [1, *g.window_steps]
        ax.plot(x, [start.coverage, *g.coverage], color=kw["color"], linestyle=kw["linestyle"], label=kw["label"],
                linewidth=style.LINEWIDTH["primary"])
        ax.fill_between(x, [start.lo, *g.lo], [start.hi, *g.hi], color=kw["color"], alpha=style.BAND_ALPHA, linewidth=0)
    style.reference_line(ax, 80)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 24, 48])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "24", "48"])
    ax.set_xlabel("Window length (half-hours)")
    ax.set_ylabel(f"Coverage of the 80% interval\nfor the window {aggregate} (%)")
    ax.set_ylim(25, 100)
    style.add_bottom_legend(ax, ncol=1, anchor_y=-0.24, bottom=0.42)
    style.save_figure(fig, FIG / name, data=d)
