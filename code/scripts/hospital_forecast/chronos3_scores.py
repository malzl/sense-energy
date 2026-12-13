"""Compare Chronos-3 Base with the archived Chronos-2 benchmark on common test readings.

Each forecast array uses the benchmark's 13 quantiles and the full test-manifest
row order. Scores cover scheduled half-hours eligible at all five leads. Paired
changes are model minus reference, with a 95% interval from 14-day date blocks.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from design import DATES, OUT
from engineered_scores import SitePanel
from horizon_design import LEADS, path_for
from windows import LENGTH


def score_study(out: Path, contexts):
    destination = out / "chronos3"
    issues = pd.read_parquet(out / "issues.parquet")
    test = issues.loc[issues.split.eq("test")].reset_index(drop=True)
    with np.load(out / "panel.npz") as archive:
        panel = SitePanel(test, {key: archive[key] for key in ("utc", "y")})

    scores, pairs = [], []
    for lead in LEADS:
        directory = destination / f"d{lead:02d}"
        models = [("chronos2_load", LENGTH, path_for(out, "chronos2_load", lead))]
        for context in sorted(set(contexts)):
            models.append(
                (f"chronos3_base_c{context}", context, directory / f"base_c{context}.npy")
            )
        references = []
        for model, context, path in models:
            forecasts = np.load(path, mmap_mode="r")
            summary, blocks = panel.evaluate(forecasts)
            key = dict(study=out.name, lead=lead, model=model, context=context)
            scores.append({**key, **summary})
            for reference, ref_context, ref_blocks in references:
                for difference in panel.compare(blocks, ref_blocks):
                    pairs.append(
                        dict(
                            **key,
                            reference=reference,
                            reference_context=ref_context,
                            rows=summary["rows"],
                            sites=summary["sites"],
                            **difference,
                        )
                    )
            references.append((model, context, blocks))

    # Publish only after every requested model, context, and lead was scored.
    with TemporaryDirectory(dir=destination) as tmp:
        for name, records in (("scores", scores), ("paired", pairs)):
            pd.DataFrame(records).to_csv(Path(tmp) / f"{name}.csv", index=False)
        for name in ("scores.csv", "paired.csv"):
            (Path(tmp) / name).replace(destination / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies", choices=list(DATES), nargs="+", default=list(DATES))
    parser.add_argument(
        "--contexts",
        nargs="+",
        type=int,
        default=[LENGTH],
        help="Chronos-3 history lengths in half-hours (default: 672).",
    )
    args = parser.parse_args()
    if any(context <= 0 for context in args.contexts):
        parser.error("--contexts must contain positive history lengths")
    for study in args.studies:
        score_study(OUT / study, args.contexts)
