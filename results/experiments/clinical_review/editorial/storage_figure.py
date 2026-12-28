"""Generate Fig. 7 for the hospital electricity manuscript.

Run from the repository root with .venv/bin/python. By default this script uses
the published aggregate CSVs only. Run with --refresh to compute them from the
joint electrification scenario and validate against the chronological replay.
The discharge window always precedes recharge. No site or day is exported.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REVISION = HERE.parent / "revision"
ART = HERE / "draft/figures"
sys.path.insert(0, str(ROOT / "results/papers/clinical_forecasting/focused/figure_code"))
import _nature as nat  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

LABELS = {
    "fixed": "Fixed by hospital",
    "season": "Season and day type",
    "peak probability": "Chronos, peak probability",
    "Chronos issued": "Chronos, one weather path",
    "analogue": "Comparable days",
    "refitted tree": "LightGBM",
    "Chronos": "Chronos, kW reduction",
    "analogue optional": "Comparable days, optional",
    "refitted tree optional": "LightGBM, optional",
    "Chronos optional": "Chronos, optional",
}
Y = np.arange(len(LABELS), dtype=float)
Y[2:] += 0.4
Y[4:] += 0.4
Y[7:] += 0.4
COLD = nat.TEMPERATURE["cold"]
START = 16  # 08:00, in half-hours after midnight
CLOCK = [f"{i:02d}:00" for i in range(0, 25, 4)]
HEAD, FOOT = 74, 76


def write_data(stem, data):
    data.to_csv(ART / f"storage_{stem}_data.csv", index=False, float_format="%.9g")


def refresh():
    """Compute each daily peak before averaging. Each site has equal weight."""
    if Path.cwd() != ROOT:
        raise RuntimeError("Run --refresh from the repository root")
    for folder in (ROOT / "code/src", ROOT / "code/scripts/hospital_forecast_v2", REVISION):
        sys.path.insert(0, str(folder))
    from chronological import inputs, masks, profile, sequential, summarize, w

    sites, e, fy, t, tc = inputs()
    _, _, test = w.panel()
    sub = test[test.j.isin(sites)]
    site = sub.j.to_numpy()
    day = sub.d.to_numpy()
    cold = masks(sub, False, {})["cold day"]
    assert len(day) == 1789 and cold.sum() == 160 and len(np.unique(site[cold])) == 6
    load = np.zeros((len(day), 48))
    shifted = np.zeros_like(load)
    charge = np.zeros((len(day), 49))
    gain = np.zeros((len(day), 33))
    stop = START + 8
    for j in sites:
        sel = site == j
        d = day[sel]
        (lost, h, cop), _, _ = profile(e.loc[j], fy, t[j], tc[:, j])
        capacity = h[fy].max()  # thermal kWh for one hour at the anchor year's heat peak
        rate = 0.25 * capacity  # kW
        x = 2 * w.y[d, j] + lost[d] + h[d] / cop[d]
        load[sel] = x
        gain[sel] = sequential(x, h[d], cop[d], rate)
        # Within-window shift is limited by the actual thermal load, 10% of
        # grid import and store power. The deficit is known at the window end.
        draw = np.minimum(rate, np.minimum(h[d], 0.1 * x * cop[d]))
        move = np.zeros_like(x)
        move[:, START:stop] = -draw[:, START:stop]
        move[:, stop:] = -move.sum(1, keepdims=True) / (48 - stop)
        shifted[sel] = x + move / cop[d]
        charge[sel, 0] = 100
        charge[sel, 1:] = 100 * (1 + 0.5 * np.cumsum(move, axis=1) / capacity)
    np.testing.assert_allclose(load.max(1) - shifted.max(1), gain[:, START], atol=1e-7)
    assert charge.min() >= -1e-7 and charge.max() <= 100 + 1e-7
    np.testing.assert_allclose(charge[:, -1], 100)
    mass = w.mass(w.timing(load), 4)[:, :33]
    write_data(
        "profile",
        pd.DataFrame(
            {
                "local_hour": np.arange(49) / 2,
                "unshifted_kw": np.r_[summarize(sub, cold, load), np.nan],
                "shifted_kw": np.r_[summarize(sub, cold, shifted), np.nan],
                "stored_heat_pct": summarize(sub, cold, charge),
            }
        ),
    )
    write_data(
        "start",
        pd.DataFrame(
            {
                "start_hour": np.arange(33) / 2,
                "peak_inside_pct": summarize(sub, cold, 100 * mass),
                "peak_reduction_kw": summarize(sub, cold, gain),
            }
        ),
    )
    data = pd.read_csv(REVISION / "chronological.csv").query(
        "scenario=='joint' and group=='acute' and sample in ['all', 'cold day']"
    )
    pairs = (
        pd.read_csv(REVISION / "chronological_pairs.csv")
        .query("scenario=='joint' and group=='acute' and sample=='all'")
        .set_index("reference")
    )
    assert set(pairs.records) == {1789} and set(pairs.trusts) == {5}
    output = pd.DataFrame(index=pd.Index(list(LABELS), name="rule"))
    for sample, tag, n in (("all", "all", 1789), ("cold day", "cold", 160)):
        rows = data[data["sample"] == sample].set_index("rule").loc[list(LABELS)]
        assert set(rows.records) == {n}
        output[f"reduction_{tag}_pct"] = rows.reduction
        output[f"higher_peak_{tag}_pct"] = rows.worse
    for metric in ("delta", "lo", "hi"):
        output[f"chronos_minus_rule_{metric}_pp"] = pairs[metric]
    check = output.reduction_all_pct
    np.testing.assert_allclose(
        check["Chronos"] - check, output.chronos_minus_rule_delta_pp.fillna(0), atol=1e-7
    )
    assert np.isclose(output.loc["Chronos", "reduction_all_pct"], 2.19622485)
    write_data("rules", output.reset_index())


def save(fig, name):
    """Fixed size. Numbers and margins refer to unreduced print placement."""
    fig.savefig(
        ART / f"storage_{name}.pdf",
        transparent=True,
        bbox_inches=None,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def time_axes():
    """Stacked strips with a shared local clock, with room for a legend."""
    fig = plt.figure(figsize=(81 * nat.MM, HEAD * nat.MM))
    axes = []
    for bottom, top in [(43, 72), (15, 40)]:
        ax = fig.add_axes([13 / 81, bottom / HEAD, 64.5 / 81, (top - bottom) / HEAD])
        nat.style_axis(ax, "y")
        axes.append(ax)
    axes[0].tick_params(labelbottom=False)
    return fig, *axes


def profile_plot():
    data = pd.read_csv(ART / "storage_profile_data.csv")
    fig, top, lower = time_axes()
    t = data.local_hour.to_numpy()
    base = data.unshifted_kw.iloc[:-1].to_numpy()
    result = data.shifted_kw.iloc[:-1].to_numpy()
    for ax in (top, lower):
        ax.set_xticks(np.arange(0, 25, 4), CLOCK)
        ax.set_xlim(0, 24)
        ax.axvspan(8, 12, fc=COLD, alpha=0.09, ec="none", zorder=0)
    top.stairs(result, t, baseline=None, color="black", linewidth=1.1)
    top.stairs(base, t, baseline=None, color=nat.SECONDARY, linewidth=0.95, linestyle=(0, (3, 1.7)))
    top.set_ylim(2100, 2760)
    top.set_yticks([2200, 2400, 2600], ["2,200", "2,400", "2,600"])
    top.set_ylabel("Grid import (kW)")
    lower.plot(t, data.stored_heat_pct, color="black", lw=1.1)
    lower.set_ylim(0, 108)
    lower.set_yticks([0, 25, 50, 75, 100])
    lower.set_ylabel("Store charge (%)")
    lower.set_xlabel("Local time")
    fig.legend(
        [top.patches[-1], top.patches[-2]],
        ["without storage", "with storage"],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.009),
    )
    save(fig, "profile")


def start_plot():
    data = pd.read_csv(ART / "storage_start_data.csv")
    fig, top, lower = time_axes()
    for ax, values in ((top, data.peak_inside_pct), (lower, data.peak_reduction_kw)):
        ax.set_xticks(np.arange(0, 17, 4), CLOCK[:5])
        ax.set_xlim(-0.15, 16.15)
        nat.reference(ax, x=8)
        ax.plot(data.start_hour, values, color="black", lw=1, marker=".", ms=2.8, mew=0)
        ax.plot([8], [values[START]], marker="D", mec="white", mew=0.45, ms=4.5, mfc=COLD)
    top.set_ylabel("Peak in window\n(% of days)")
    top.set_ylim(-3, 87)
    top.set_yticks([0, 20, 40, 60, 80])
    lower.set_ylabel("Peak reduction (kW)")
    lower.set_ylim(-60, 75)
    lower.set_yticks([-50, -25, 0, 25, 50])
    nat.reference(lower, y=0)
    lower.set_xlabel("Start of four-hour discharge")
    save(fig, "start")


def rule_axis(width, left, right, labels=False):
    fig, ax = nat.panel(width, FOOT, left=left, right=right, top=1, bottom=15)
    nat.style_axis(ax, "x")
    ax.set_ylim(Y[-1] + 0.65, -0.65)
    ax.set_yticks(Y, list(LABELS.values()) if labels else [""] * len(Y))
    ax.tick_params(axis="y", length=0, pad=3)
    for i in [2, 4, 7]:
        ax.axhline((Y[i - 1] + Y[i]) / 2, color="#D6D6D6", lw=0.4, zorder=0.1)
    return fig, ax


def rules_plot():
    data = pd.read_csv(ART / "storage_rules_data.csv").set_index("rule").loc[list(LABELS)]
    for name, key in [("rules", "reduction"), ("risk", "higher_peak")]:
        isrisk = name == "risk"
        fig, ax = rule_axis(36, 1.5, 2) if isrisk else rule_axis(78, 33, 1.6, labels=True)
        a, b = [data[f"{key}_{tag}_pct"].to_numpy() for tag in ("all", "cold")]
        ax.hlines(Y, np.minimum(a, b), np.maximum(a, b), color="#AAAAAA", lw=0.7)
        all_days = ax.plot(a, Y, "D", color="black", ms=3.6, mew=0.35, mec="white")[0]
        cold = ax.plot(b, Y, "D", color=COLD, mfc="white", ms=3.4, mew=0.8)[0]
        if isrisk:
            ax.set_xlim(8, 52)
            ax.set_xticks([10, 20, 30, 40, 50])
            ax.set_xlabel("Days with higher peak (%)")
        else:
            ax.set_xlim(0.95, 3.55)
            ax.set_xticks([1, 1.5, 2, 2.5, 3, 3.5])
            ax.set_xlabel("Mean peak reduction (%)")
            fig.legend(
                [all_days, cold],
                ["all days", "cold days"],
                ncol=2,
                loc="lower center",
                bbox_to_anchor=(0.70, 0.006),
                handlelength=1,
                handletextpad=0.4,
            )
        save(fig, name)
    fig, ax = rule_axis(46, 1.6, 2)
    ax.set_xlim(-0.38, 0.95)
    ax.set_xticks([-0.3, 0, 0.3, 0.6, 0.9], ["−0.3", "0", "0.3", "0.6", "0.9"])
    nat.reference(ax, x=0)
    delta, lo, hi = [data[f"chronos_minus_rule_{m}_pp"] for m in ("delta", "lo", "hi")]
    for y, low, high in zip(Y, lo, hi, strict=True):
        ax.plot([low, high], [y, y], **nat.INTERVAL)
    ax.plot(delta, Y, **nat.MEAN_MARKER)
    ax.set_xlabel("Chronos minus each rule\n(percentage points)")
    save(fig, "pairs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--refresh",
        action="store_true",
        help="Recompute panel data with authenticated local inputs",
    )
    if cli.parse_args().refresh:
        refresh()
    profile_plot()
    start_plot()
    rules_plot()
