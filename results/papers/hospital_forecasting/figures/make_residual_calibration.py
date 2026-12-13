"""Reproduce the supplementary distribution and coverage figure on matched meter intervals."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figure_style import configure, panel
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.special import ndtri

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parents[3] / "code/scripts/hospital_forecast"
sys.path.insert(0, str(SCRIPTS))
from design import DATES, load  # noqa: E402
from engineered_scores import SitePanel  # noqa: E402
from horizon_design import LEADS, TZ, path_for  # noqa: E402
from spatial import LEVELS  # noqa: E402

MODELS = {
    "seasonal_ema": ("Seasonal exponential average", "#56626A", (0, (1.3, 1.4))),
    "lgb_q_calendar": ("Calendar LightGBM", "#AC4E0A", (0, (5, 2))),
    "chronos2_load": ("Chronos-2", "#0072B2", "-"),
    "t0gamma_load": ("T0-gamma", "#825388", (0, (4, 1.5, 1, 1.5))),
    "fixed_pair": ("Equal-weight combination", "#00765E", (0, (7, 1.5))),
}
NOMINAL = (50, 80, 90)
PROBABILITIES = np.arange(1, 100)
INK = "#20272C"
MUTED = "#536168"


def source_data():
    out, manifest, arrays = load("main")
    test = manifest[manifest.split.eq("test")].reset_index(drop=True)
    panel = SitePanel(test, arrays)
    row = np.where(panel.mask)[0]
    observed = panel.y
    assert (len(observed), panel.dates, panel.ns) == (239703, 69, 77)
    # Check every site's contribution against the published cross-lead selection.
    per_site = pd.read_csv(out / "horizons/per_site.csv")
    reads = test.site.iloc[row].value_counts().sort_index()
    for lead in LEADS:
        saved = per_site[per_site.model.eq("chronos2_load") & per_site.lead.eq(lead)].set_index(
            "site"
        )
        np.testing.assert_array_equal(reads, saved.loc[reads.index, "readings"])

    days = (
        pd.to_datetime(arrays["utc"], unit="ns", utc=True)
        .tz_convert(TZ)
        .tz_localize(None)
        .normalize()
    )
    trained = (days >= DATES["main"][0]) & (days <= DATES["main"][1])
    site_mean = np.nanmean(arrays["y"][trained], axis=0, dtype=np.float64)
    scale = site_mean[test.j.to_numpy()[row]]
    assert np.isfinite(scale).all() and (scale > 0).all()
    archived = pd.read_csv(out / "horizons/site_scores.csv").query("group == 'scheduled'")
    blend = pd.read_csv(out / "engineering/stack_scores.csv").query("model == 'fixed_pair'")
    scores = pd.concat([archived, blend]).set_index(["lead", "model"])
    data = []
    for lead in LEADS:
        grids = {
            model: np.load(path_for(out, model, lead), mmap_mode="r")[panel.mask]
            for model in MODELS
            if model != "fixed_pair"
        }
        grids["fixed_pair"] = 0.5 * (grids["chronos2_load"] + grids["lgb_q_calendar"])
        for model, q in grids.items():
            label = MODELS[model][0]
            ref = scores.loc[lead, model]
            assert (ref.rows, ref.dates, ref.sites) == (len(observed), panel.dates, panel.ns)
            assert np.isfinite(q).all() and np.all(q[:, 1:] >= q[:, :-1])
            for nominal in NOMINAL:
                lower = np.flatnonzero(np.isclose(LEVELS, (1 - nominal / 100) / 2)).item()
                upper = np.flatnonzero(np.isclose(LEVELS, (1 + nominal / 100) / 2)).item()
                coverage = 100 * np.mean((q[:, lower] <= observed) & (observed <= q[:, upper]))
                np.testing.assert_allclose(coverage, ref[f"coverage{nominal}"], atol=1e-8)
                data.append(
                    dict(
                        panel="c",
                        lead_days=lead,
                        model=label,
                        x=nominal,
                        x_units="nominal coverage (%)",
                        value=coverage - nominal,
                        units="coverage minus nominal (percentage points)",
                        empirical_coverage_pct=coverage,
                    )
                )
            if lead in (1, 14):
                error = q[:, 6] - observed
                signed = 100 * error / scale
                quantiles = np.percentile(signed, PROBABILITIES)
                if model != "fixed_pair":
                    np.testing.assert_allclose(
                        quantiles[[4, 49, 94]],
                        ref[["signed_p05_pct", "signed_p50_pct", "signed_p95_pct"]].to_numpy(
                            dtype=float
                        ),
                    )
                total = np.bincount(panel.site, weights=observed)
                nmae = 100 * (np.bincount(panel.site, weights=np.abs(error)) / total).mean()
                np.testing.assert_allclose(nmae, ref.site_nmae, rtol=1e-7)
                for percentile, value in zip(PROBABILITIES, quantiles, strict=True):
                    data.append(
                        dict(
                            panel="a" if lead == 1 else "b",
                            lead_days=lead,
                            model=label,
                            x=percentile,
                            x_units="empirical percentile",
                            value=value,
                            units="signed error (% of site training mean import)",
                        )
                    )
    frame = pd.DataFrame(data).sort_values(["panel", "lead_days", "model", "x"])
    return frame.assign(n_halfhours=len(observed), n_dates=panel.dates, n_sites=panel.ns)


def draw(data):
    configure()
    fig = plt.figure(figsize=(180 / 25.4, 125 / 25.4))
    percentiles = [1, 5, 25, 50, 75, 95, 99]
    curves = data[data.panel.isin(["a", "b"])]
    ymin, ymax = 25 * np.floor(curves.value.min() / 25), 25 * np.ceil(curves.value.max() / 25)
    for letter, lead, start in [("a", 1, 0.100), ("b", 14, 0.577)]:
        ax = fig.add_axes([start, 0.605, 0.396, 0.322])
        panel(fig, start - 0.075, 0.962, letter, f"{lead} day{'s' if lead > 1 else ''} ahead")
        for label, colour, style in MODELS.values():
            values = curves[curves.panel.eq(letter) & curves.model.eq(label)].sort_values("x")
            ax.plot(ndtri(values.x / 100), values.value, lw=1.15, color=colour, ls=style)
        ax.axhline(0, color="#888888", lw=0.6, zorder=0)
        ax.set_xlim(ndtri(0.01), ndtri(0.99))
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(ndtri(np.array(percentiles) / 100), percentiles)
        ax.set_yticks(np.arange(np.ceil(ymin / 50) * 50, ymax + 1, 50))
        ax.set_xlabel("Error percentile")
        if letter == "a":
            ax.set_ylabel("Signed error (% of training mean)")
    panel(fig, 0.025, 0.450, "c", "Interval coverage")
    cmap = LinearSegmentedColormap.from_list(
        "coverage difference", ["#AD5538", "#FAFAF9", "#247F75"]
    )
    norm = TwoSlopeNorm(vmin=-6, vcenter=0, vmax=6)
    calibration = data[data.panel.eq("c")]
    names = [entry[0] for entry in MODELS.values()]
    short_names = ["Seasonal EMA", "Calendar LightGBM", "Chronos-2", "T0-gamma", "Combination"]
    label_ax = fig.add_axes([0.025, 0.173, 0.228, 0.206])
    label_ax.set(xlim=(0, 1), ylim=(len(names) - 0.5, -0.5))
    label_ax.axis("off")
    for row, ((_, colour, style), short_name) in enumerate(
        zip(MODELS.values(), short_names, strict=True)
    ):
        label_ax.plot([0, 0.13], [row, row], color=colour, ls=style, lw=1.2)
        label_ax.text(0.19, row, short_name, va="center")
    for idx, lead in enumerate(LEADS):
        ax = fig.add_axes([0.25 + 0.147 * idx, 0.173, 0.133, 0.206])
        grid = calibration[calibration.lead_days.eq(lead)].pivot(
            index="model", columns="x", values="value"
        )
        vals = grid.loc[names, list(NOMINAL)].to_numpy()
        mesh = ax.pcolormesh(
            vals, cmap=cmap, norm=norm, shading="flat", edgecolors="white", linewidth=0.55
        )
        ax.invert_yaxis()
        ax.set_title(f"{lead} day{'s' if lead > 1 else ''}", pad=3)
        ax.set_xticks(np.arange(len(NOMINAL)) + 0.5, NOMINAL)
        ax.set_yticks([])
        ax.tick_params(length=0, pad=2)
        ax.spines[:].set_visible(False)
    fig.text(0.606, 0.104, "Nominal coverage (%)", ha="center")
    cax = fig.add_axes([0.115, 0.050, 0.25, 0.018])
    bar = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=[-6, -3, 0, 3, 6])
    bar.outline.set_visible(False)
    bar.solids.set_rasterized(False)
    bar.ax.tick_params(length=2, pad=1)
    fig.text(0.390, 0.059, "Observed − nominal coverage (percentage points)", va="center")
    fig.savefig(
        HERE / "residual_calibration.pdf",
        metadata={"Title": "Signed errors and prediction interval coverage", "CreationDate": None},
    )
    plt.close(fig)


def main():
    data = source_data()
    data.to_csv(
        HERE.parent / "supplementary_figure_source_data.csv", index=False, float_format="%.10g"
    )
    draw(data)
    print(f"Verified {len(data)} source points across five models and five forecast leads.")


if __name__ == "__main__":
    main()
