"""Compare classic and pretrained forecasts on the paper's five-lead common test panel.

Climatology uses the training quantiles for each site, local weekday and half-hour.
Flat persistence repeats the last original reading available at issue. Its spreads
use exactly the pre-test validation calibration of the weekly persistence baseline.
"""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from design import load, positions
from engineered_scores import SitePanel
from horizon_baselines import empirical_intervals, manifest
from horizon_design import LEADS, path_for

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "results/papers/hospital_forecasting/revision"))
from temporal_analysis import training_profile  # noqa: E402

ARCHIVED = (
    "weekly_persistence",
    "weekly_analog",
    "seasonal_ema",
    "seasonal_sarima",
    "lgb_q_load",
    "lgb_q_calendar",
    "chronos2_load",
    "t0gamma_load",
    "timestral_load",
    "lear",
)


def persistence(keys, original, last_observed):
    sites = keys.j.to_numpy()
    cutoff = keys["last"].to_numpy()
    idx = last_observed[cutoff, sites]
    if np.any((idx < 0) | (idx > cutoff)):
        raise ValueError("No original site reading available at forecast issue")
    return np.broadcast_to(original[idx, sites, None], (len(keys), 50))


def benchmark_grids(out, issues, arrays, test, leads=LEADS):
    """Reconstruct the original forecasts on the full test manifest for each lead."""
    names = pd.read_csv(out / "roster.csv").site
    slot, template, *_ = training_profile(arrays, names, "main")
    target, _ = positions(test)
    climatology = template[slot[target], test.j.to_numpy()[:, None]]
    y = arrays["y"]
    row_index = np.arange(len(y), dtype="int32")[:, None]
    last_observed = np.maximum.accumulate(np.where(np.isfinite(y), row_index, -1), axis=0)

    for lead in leads:
        frame = manifest("main", issues, arrays, lead, out)
        val, replay = (frame.loc[frame.split.eq(part)] for part in ("validation", "test"))
        np.testing.assert_array_equal(replay[["day", "site"]], test[["day", "site"]])
        forecast = empirical_intervals(
            val,
            replay,
            arrays,
            persistence(val, y, last_observed),
            persistence(replay, y, last_observed),
        )
        grids = {key: np.load(path_for(out, key, lead), mmap_mode="r") for key in ARCHIVED}
        grids["chronos3_base_c672"] = np.load(
            out / "chronos3" / f"d{lead:02d}" / "base_c672.npy", mmap_mode="r"
        )
        grids["fixed_pair"] = 0.5 * (grids["chronos2_load"] + grids["lgb_q_calendar"])
        grids["climatology"] = climatology
        grids["last_reading"] = np.maximum(forecast, 0).astype("float32")
        yield lead, grids


def run():
    out, issues, arrays = load("main")
    test = issues.loc[issues.split.eq("test")].reset_index(drop=True)
    panel = SitePanel(test, arrays)
    scores, comparisons = [], []
    for lead, grids in benchmark_grids(out, issues, arrays, test):
        blocks = {}
        for key, grid in grids.items():
            result, blocks[key] = panel.evaluate(grid)
            scores.append(dict(model=key, lead=lead, **result))
        for ref in ("climatology", "last_reading", "weekly_persistence"):
            for key, cell in blocks.items():
                if key != ref:
                    summary = panel.compare({"site_ncrps": cell["site_ncrps"]}, blocks[ref])
                    comparisons.append(dict(model=key, reference=ref, lead=lead, **summary[0]))

    table = pd.DataFrame(scores)
    if not ((table.rows == 239703) & (table.sites == 77) & (table.dates == 69)).all():
        raise ValueError("Scored sample differs from the published main panel")
    for ref in ("climatology", "last_reading", "weekly_persistence"):
        baseline = table.loc[table.model.eq(ref)].set_index("lead").site_ncrps
        table[f"skill_vs_{ref}_pct"] = 100 * (1 - table.site_ncrps / table.lead.map(baseline))
    out = out / "classic_benchmark"
    out.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        for name, records in (("scores", table), ("paired", pd.DataFrame(comparisons))):
            path = Path(tmp) / f"{name}.csv"
            records.to_csv(path, index=False)
            path.replace(out / path.name)


if __name__ == "__main__":
    run()
