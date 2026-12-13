"""Evaluate fixed annual visitor-overlap weights on the original four-venue visit experiment."""

import json
import sys

import numpy as np
from fm_worker import load_new_model, run_new_model
from foundation_origins import windows
from mobility_overlap_footfall import score, visit_forecasts

from sense_energy.config import REPORTS_DIR
from sense_energy.data.mobility import ATTRIBUTION, load_visits


def run(family):
    model = load_new_model(family)

    def predict(y, x, days):
        ctx, cov = windows(y.to_numpy(), x, days - 2, 84, 2)
        q, _ = run_new_model(family, ctx, 2, cov, 32, [0.5], model)
        return np.maximum(0, q[:, -1, 0])

    profile = json.loads((REPORTS_DIR / "mobility2/origin_profiles.json").read_text())
    predictions, _ = visit_forecasts(load_visits(), profile, predict)
    result = {
        "model": family,
        "history_days": 84,
        "weights": "Retrospective full-year 2024 overlaps. Same-day donor visits are oracles.",
        "attribution": ATTRIBUTION,
        **score(predictions),
    }
    (REPORTS_DIR / "foundation_comparison" / f"{family}_overlap_footfall.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run(sys.argv[1])
