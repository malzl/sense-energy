"""Verify point forecasts on the common hospital test targets and draw the error slide."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "results/experiments/hospital_forecast/main"
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast"))
import _deck as style  # noqa: E402
from chronos3_verification import LARGE, large_grid, large_scores  # noqa: E402
from engineered_scores import SitePanel  # noqa: E402
from horizon_design import path_for  # noqa: E402

MODELS = {LARGE: "Chronos-3 Large", "weekly_persistence": "Weekly persistence"}
# Middle bins have equal width; both outer bins include all the remaining tail.
EDGES = np.r_[-np.inf, np.arange(-55, 56, 10), np.inf]


def collect():
    test = (
        pd.read_parquet(SOURCE / "issues.parquet").query("split == 'test'").reset_index(drop=True)
    )
    with np.load(SOURCE / "panel.npz") as archive:
        panel = SitePanel(test, {key: archive[key] for key in ["utc", "y"]})
    counts = panel.n.sum(axis=0)
    site_mean = panel.total.sum(axis=0) / counts
    assert (site_mean > 0).all() and (len(panel.y), panel.ns, panel.dates) == (239703, 77, 69)
    weights = 1 / (panel.ns * counts[panel.site])
    weekly = pd.read_csv(SOURCE / "classic_benchmark/scores.csv").query(
        "model == 'weekly_persistence'"
    )
    long = large_scores(SOURCE, [1, 14]).query("arm == 'large_c32768'").assign(model=LARGE)
    canonical = pd.concat([long, weekly], ignore_index=True).set_index(["model", "lead"])
    scores, hist = [], []
    for model in MODELS:
        for lead in (1, 14):
            grid = (
                large_grid(SOURCE, lead, panel.mask)
                if model == LARGE
                else np.load(path_for(SOURCE, model, lead), mmap_mode="r")
            )
            median = grid[:, :, 6][panel.mask]
            assert np.isfinite(median).all()
            error = 100 * (panel.y - median) / site_mean[panel.site]
            bias = np.average(error, weights=weights)
            mae = np.average(np.abs(error), weights=weights)
            mse = np.bincount(panel.site, weights=error**2) / counts
            ref = canonical.loc[(model, lead)]
            np.testing.assert_allclose([bias, mae], [-ref.site_bias, ref.site_nmae], atol=1e-8)
            scores.append(
                dict(
                    model=model,
                    lead=lead,
                    readings=len(error),
                    dates=panel.dates,
                    sites=panel.ns,
                    site_mean_signed_error_pct=bias,
                    site_mae_pct=mae,
                    site_rmse_pct=np.sqrt(mse).mean(),
                    above_forecast_by_over_25pct=100 * weights[error > 25].sum(),
                    below_forecast_by_over_25pct=100 * weights[error < -25].sum(),
                )
            )
            mass, _ = np.histogram(error, bins=EDGES, weights=100 * weights)
            np.testing.assert_allclose(mass.sum(), 100)
            for lo, hi, pct in zip(EDGES[:-1], EDGES[1:], mass, strict=True):
                hist.append(dict(model=model, lead=lead, left=lo, right=hi, site_weighted_pct=pct))
    out = SOURCE / "chronos3/large"
    scores, hist = pd.DataFrame(scores), pd.DataFrame(hist)
    for name, data in [("point_error_scores", scores), ("point_error_histogram", hist)]:
        temp = out / f"{name}.tmp"
        data.to_csv(temp, index=False)
        temp.replace(out / f"{name}.csv")
    return scores, hist


def draw(scores, hist):
    style.setup()
    fig = plt.figure(figsize=(145.6 * style.MM, 53 * style.MM))
    fig.text(0.009, 0.965, "Chronos-3 Large signed errors", va="top", weight="bold")
    ax = fig.add_axes([0.081, 0.244, 0.405, 0.544])
    centres = np.arange(-60, 61, 10)
    for lead, offset, colour in [(1, -2.05, style.BLUE), (14, 2.05, style.TEXT_TEAL)]:
        rows = hist[(hist.model == LARGE) & (hist.lead == lead)]
        ax.bar(
            centres + offset,
            rows.site_weighted_pct,
            width=4.1,
            color=colour,
            label=f"{lead}-day lead",
        )
    plotted = hist[hist.model.eq(LARGE) & hist.lead.isin([1, 14])]
    upper = max(50, 10 * np.ceil(plotted.site_weighted_pct.max() / 10))
    ax.set(
        xlim=(-66, 66),
        ylim=(0, upper + 1),
        yticks=np.arange(0, upper + 1, 10),
        xticks=[-60, -40, -20, 0, 20, 40, 60],
        xticklabels=["<−55", "−40", "−20", "0", "20", "40", "≥55"],
        ylabel="Readings (%)",
        xlabel="Observed minus forecast (% of site mean)",
    )
    ax.grid(axis="y")
    ax.spines["left"].set_visible(False)
    ax.tick_params(pad=2)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.24), ncol=2, fontsize=6.2)

    fig.text(0.545, 0.965, "Point errors (% of site mean)", va="top", weight="bold")
    tab = fig.add_axes([0.545, 0.206, 0.45, 0.629])
    tab.set(xlim=(0, 1), ylim=(0, 1))
    tab.axis("off")
    columns = [
        ("site_mean_signed_error_pct", "Bias", 0.55),
        ("site_mae_pct", "MAE", 0.755),
        ("site_rmse_pct", "RMSE", 0.965),
    ]
    for _, title, x in columns:
        tab.text(x, 0.955, title, ha="right", va="top", color=style.ASH)
    for j, (model, label) in enumerate(MODELS.items()):
        y = 0.78 - j * 0.435
        tab.plot([0, 0.98], [y + 0.064] * 2, color=style.STONE, lw=0.5)
        tab.text(0, y, label, va="top", color=style.OXFORD_BLUE)
        for idx, lead in enumerate([1, 14]):
            yy = y - 0.138 * (idx + 1)
            row = scores.loc[(scores.model == model) & (scores.lead == lead)].iloc[0]
            tab.text(0.025, yy, f"{lead} day" + ("s" if lead > 1 else ""), va="top")
            for key, _, x in columns:
                val = row[key]
                text = f"{val:+.1f}" if key == columns[0][0] and abs(val) >= 0.05 else f"{val:.1f}"
                tab.text(x, yy, text.replace("-", "−"), ha="right", va="top")
    fig.text(
        0.01,
        0.025,
        "Each site has equal weight. The outer bars include all remaining errors.",
        color=style.ASH,
        va="bottom",
        fontsize=6.1,
    )
    fig.savefig(
        HERE / "figures/point_errors.pdf",
        metadata={"Title": "Distribution and size of point forecast errors", "CreationDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    draw(*collect())
