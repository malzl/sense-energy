"""Reproduce the earliest complete trust-day in the five-lead benchmark, at one day ahead."""

import sys
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast"))
import _deck as style  # noqa: E402
from copula import MEMBERS, Copulas, error_ranks, grids, pack  # noqa: E402
from copula_dates import historical_issues  # noqa: E402
from copula_scores import score_day  # noqa: E402
from design import DATES, OUT  # noqa: E402
from horizon_design import LEADS, TZ, at_lead, path_for  # noqa: E402
from horizon_joint import eligibility  # noqa: E402


def example():
    out = OUT / "main"
    archive = pd.read_csv(out / "horizons/trust_days.csv", parse_dates=["day"])
    days = archive.query("pool == 'trust' and lead == 1 and model == 'chronos2_load'")
    # Choose the first available date, breaking ties by trust name, before examining errors.
    case = days.sort_values(["day", "group"]).iloc[0]
    verified = days[days.day.eq(case.day) & days.group.eq(case.group)].set_index("method")
    roster = pd.read_csv(out / "roster.csv")
    js = np.flatnonzero(roster.organisation_name.eq(case.group))
    with np.load(out / "panel.npz") as bundle:
        arrays = {key: bundle[key] for key in ["utc", "y"]}
    subset = {"y": arrays["y"][:, js]}
    civil = pd.to_datetime(arrays["utc"], unit="ns", utc=True).tz_convert(TZ)
    date = civil.tz_localize(None).normalize()
    start, end = DATES["main"][:2]
    scale = np.nanmean(subset["y"][(date >= start) & (date <= end)], axis=0, dtype=np.float64)
    issues = pd.read_parquet(out / "issues.parquet")
    hist = historical_issues(issues)
    test = issues[issues.split.eq("test")]
    deadline = at_lead(test, arrays, max(LEADS)).issue.min()
    closed = (hist.day + pd.Timedelta(days=1)).dt.tz_localize(TZ) <= deadline

    def aligned(keys, keep, history):
        chosen = keys.loc[keep].copy()
        chosen["j"] = np.searchsorted(js, chosen.j)
        grid = np.load(path_for(out, "chronos2_load", 1, history=history), mmap_mode="r")
        return pack(chosen, grid[keep], subset)

    hist_ok = hist.j.isin(js) & closed & eligibility(hist, arrays)
    _, yh, qh = aligned(hist, hist_ok, True)
    coupling = Copulas(error_ranks(yh, qh, scale))
    test_ok = test.j.isin(js) & test.day.eq(case.day) & test.scheduled & eligibility(test, arrays)
    _, observed, predictions = aligned(test, test_ok, False)
    assert len(observed) == 1 and len(scale) == case.sites
    meter = observed[0].astype("float64")
    values = grids(predictions[0], MEMBERS)
    rng = np.random.default_rng([413, zlib.crc32(case.group.encode()), case.day.toordinal()])
    paths = {}
    for model, rank in coupling.ranks(rng, MEMBERS):
        if model in ("iid", "empirical"):
            scenario = np.take_along_axis(values, rank, axis=0)
            np.testing.assert_array_equal(np.sort(scenario, axis=0), np.sort(values, axis=0))
            scores = score_day(scenario, meter, scale)
            keys = ["peak_actual_kwh", "peak_coverage80", "peak_width80_kwh", "peak_ncrps"]
            np.testing.assert_allclose(
                [scores[key] for key in keys], verified.loc[model, keys].astype(float), rtol=2e-6
            )
            paths[model] = 100 * scenario.sum(axis=2) / scale.sum()
    return 100 * meter.sum(axis=1) / scale.sum(), paths, case, scale.sum()


def main():
    observed, paths, case, scale = example()
    style.setup()
    fig = plt.figure(figsize=(145.6 * style.MM, 53 * style.MM))
    left = fig.add_axes([0.080, 0.29, 0.418, 0.55])
    right = fig.add_axes([0.630, 0.29, 0.345, 0.55])
    fig.text(0.005, 0.96, "Three possible paths for one trust", fontsize=7.0, weight="bold")
    fig.text(0.550, 0.96, "Daily peaks from all 64 paths", fontsize=7.0, weight="bold")
    halfhour = np.arange(48) / 2
    # Member numbers do not depend on the observed path or peak.
    for member in range(3):
        series = paths["empirical"][member]
        left.plot(halfhour, series, color=style.BLUE, alpha=0.67, lw=0.78)
        peak = int(series.argmax())
        left.scatter(halfhour[peak], series[peak], color=style.BLUE, s=12, zorder=3)
    left.plot(halfhour, observed, lw=1.2, color=style.CHARCOAL, ls=(0, (3, 1.4)))
    peak = int(observed.argmax())
    left.scatter(halfhour[peak], observed[peak], color=style.CHARCOAL, s=14, zorder=3)
    left.set(
        xlim=(0, 24),
        xticks=[0, 6, 12, 18, 24],
        xlabel="Local time (hour)",
        ylabel="Import (% of training mean)",
    )
    left.grid(axis="y")
    left.spines["left"].set_visible(False)
    for y, model, color in [(1, "iid", style.ASH), (0, "empirical", style.BLUE)]:
        peaks = np.sort(paths[model].max(axis=1))
        # Use the same inverse empirical CDF order statistics as the verification archive.
        lo, hi = np.quantile(peaks, [0.1, 0.9], method="inverted_cdf")
        right.plot(
            peaks, np.full_like(peaks, y + 0.14), "|", ms=5, mew=0.55, color=color, alpha=0.65
        )
        right.plot([lo, hi], [y, y], "-", lw=2.0, color=color, solid_capstyle="butt")
        print(f"{model}: central 80% peak interval, % of training mean, {lo:.2f} to {hi:.2f}")
    right.axvline(observed.max(), color=style.CHARCOAL, lw=0.9, ls=(0, (3, 1.4)))
    right.set_yticks([1, 0], ["Independent\ndraws", "Shared\npast day"])
    right.set(ylim=(-0.47, 1.72), xlabel="Peak import (% of training mean)")
    right.tick_params(axis="y", length=0)
    right.spines["left"].set_visible(False)
    right.grid(axis="x")
    fig.text(
        0.005,
        0.022,
        "Blue lines show possible days. Dots mark their peaks.\nThe dashed line shows the meter readings.",
        color=style.ASH,
        fontsize=6.2,
    )
    fig.text(
        0.550,
        0.022,
        "Each tick marks one peak. Bars span the middle 80%.\nThe dashed line marks the observed peak.",
        color=style.ASH,
        fontsize=6.2,
    )
    fig.savefig(
        HERE / "figures/paths.pdf",
        metadata={"Title": "Trust demand paths and their daily peaks", "CreationDate": None},
    )
    print(
        f"{case.day.date()}, {case.sites} sites, observed peak {observed.max():.2f}% of the {scale:.2f} kWh training mean"
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
