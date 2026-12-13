"""One- and fourteen-day context checks on the first scheduled date in each test month.

Run chronos3 in the 3.0.0 environment, chronos2 and score in the study environment.
Forecasts use all site-origins eligible at the five benchmark leads. Only the scoring
step uses the observed targets. The two 672-step arms come from the full archives.
The paired 95% intervals jointly resample 14-day blocks across all sites. There are
only 12 represented blocks, one selected date per month, so these results describe
the selected dates and do not estimate the effect over the full 69-date schedule.
"""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from horizon_design import LEADS, at_lead, path_for
from windows import LENGTH, OUT

DIR = OUT / "main"
RESULT = DIR / "chronos3/context_check"
MAX_CONTEXT = {"chronos2": 8192, "chronos3": 32768}


def select(test, arrays, lead):
    scheduled = test.loc[test.scheduled]
    dates = scheduled.groupby(scheduled.day.dt.to_period("M")).day.min()
    if not dates.index.equals(pd.period_range("2025-06", "2026-05", freq="M")):
        raise ValueError("The monthly calendar no longer matches the specified pilot")
    keys = scheduled.loc[scheduled.day.isin(dates)]
    use = np.logical_and.reduce([at_lead(keys, arrays, h).eligible for h in LEADS])
    all_origins = at_lead(test, arrays, lead)
    keys = all_origins.loc[keys.index[use]]
    horizons = all_origins["first"] + all_origins.n - 1 - all_origins["last"]
    # Match the full archive's native call length, including DST: 689 at D14, 63 at D1.
    if horizons.loc[keys.index].max() != horizons.max():
        raise ValueError("Monthly subset lacks the full archive's native prediction length")
    return keys


def forecast_c2(keys, arrays, context, batch_size):
    from foundation import LEVELS
    from horizon_foundation import forecast_batch, initialize

    model = initialize("chronos2")
    if model.model_context_length != context:
        raise ValueError("Unexpected Chronos-2 context length")
    last = keys["last"].to_numpy()
    if last.min() + 1 < context:
        raise ValueError("Insufficient preceding timestamps")
    sites = keys.j.to_numpy()
    start = keys["first"].to_numpy() - last - 1
    count = keys.n.to_numpy()
    horizon = int((start + count).max())
    target_steps = start[:, None] + np.minimum(np.arange(50), count[:, None] - 1)
    offsets = np.arange(1 - context, 1)
    output = np.empty((len(keys), 50, len(LEVELS)), dtype=np.float32)
    for i in range(0, len(keys), batch_size):
        batch = slice(i, i + batch_size)
        history = arrays["hist"][last[batch, None] + offsets, sites[batch, None]]
        q = forecast_batch("chronos2", model, history, horizon)
        output[batch] = np.take_along_axis(q, target_steps[batch, :, None], axis=1)
    return np.sort(output, axis=-1)


def make_predictions(family, keys, arrays, batch_size, destination):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The benchmark uses a CUDA device")
    torch.set_num_threads(2)
    context = MAX_CONTEXT[family]
    if family == "chronos2":
        q = forecast_c2(keys, arrays, context, batch_size)
    else:
        from chronos import Chronos3Pipeline
        from chronos3_forecast import MODEL_ID, REVISION, forecast

        model = Chronos3Pipeline.from_pretrained(
            MODEL_ID,
            revision=REVISION,
            local_files_only=True,
            device_map="cuda:0",
            dtype=torch.bfloat16,
        )
        if model.model_context_length != context:
            raise ValueError("Unexpected Chronos-3 context length")
        q = forecast(model, keys, arrays, context, batch_size)
    if not np.isfinite(q).all():
        raise ValueError("Non-finite predictions")
    with NamedTemporaryFile(dir=destination, suffix=".npz", delete=False) as tmp:
        np.savez(tmp, row=keys.index.to_numpy(), forecast=np.maximum(q, 0).astype("float32"))
    Path(tmp.name).replace(destination / f"{family}_c{context}.npz")


def score(test, keys, arrays, lead, destination):
    from engineered_scores import SitePanel

    panel = SitePanel(keys, arrays)
    row_indices = keys.index.to_numpy()
    scores, blocks, pairs, coverage = [], {}, [], []
    for family, short_path in (
        ("chronos2", path_for(DIR, "chronos2_load", lead)),
        ("chronos3", DIR / "chronos3" / f"d{lead:02d}" / "base_c672.npy"),
    ):
        short = np.load(short_path, mmap_mode="r")
        if short.shape != (len(test), 50, 13):
            raise ValueError(f"Unexpected reference archive shape at {short_path}")
        context = MAX_CONTEXT[family]
        with np.load(destination / f"{family}_c{context}.npz") as long:
            if not np.array_equal(long["row"], row_indices):
                raise ValueError("Context predictions do not match test-manifest rows")
            for n, q in ((LENGTH, short[row_indices]), (context, long["forecast"])):
                summary, cells = panel.evaluate(q)
                arm = f"{family}_c{n}"
                scores.append(dict(arm=arm, context=n, **summary))
                blocks[arm] = cells

    for model, reference in (
        ("chronos3_c32768", "chronos3_c672"),
        ("chronos2_c8192", "chronos2_c672"),
        ("chronos3_c672", "chronos2_c672"),
        ("chronos3_c32768", "chronos2_c8192"),
    ):
        for result in panel.compare(blocks[model], blocks[reference]):
            pairs.append(dict(model=model, reference=reference, **result))
    # Original meter coverage over the actual site-origin inputs. The benchmark history
    # fills gaps using earlier values; these fills are excluded from original counts.
    prefix = np.vstack(
        [
            np.zeros((1, arrays["y"].shape[1]), dtype="int32"),
            np.cumsum(np.isfinite(arrays["y"]), axis=0, dtype="int32"),
        ]
    )
    end = keys["last"].to_numpy() + 1
    sites = keys.j.to_numpy()
    for n in (LENGTH, *MAX_CONTEXT.values()):
        if end.min() < n:
            raise ValueError("Context predates the archived grid")
        counts = prefix[end, sites] - prefix[end - n, sites]
        coverage.append(
            dict(
                context=n,
                site_origins=len(keys),
                original=int(counts.sum()),
                slots=n * len(keys),
                original_pct=100 * counts.mean() / n,
                median_original_pct=100 * np.median(counts) / n,
                min_original_pct=100 * counts.min() / n,
            )
        )
    for name, records in (("scores", scores), ("paired", pairs), ("history_coverage", coverage)):
        pd.DataFrame(records).to_csv(destination / f"{name}.csv", index=False)
    date_table = pd.DataFrame({"day": keys.day, "scored_half_hours": panel.mask.sum(axis=1)})
    date_table.groupby("day").agg(
        site_origins=("day", "size"), readings=("scored_half_hours", "sum")
    ).to_csv(destination / "schedule.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["chronos2", "chronos3", "score"])
    parser.add_argument("--lead", type=int, choices=[1, 14], default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    os.environ["HF_HUB_OFFLINE"] = "1"
    test = pd.read_parquet(DIR / "issues.parquet").query("split == 'test'").reset_index(drop=True)
    with np.load(DIR / "panel.npz") as archive:
        fields = ("y", "utc") if args.step == "score" else ("y", "utc", "hist")
        arrays = {name: archive[name] for name in fields}
    keys = select(test, arrays, args.lead)
    destination = RESULT if args.lead == 1 else RESULT / f"d{args.lead:02d}"
    destination.mkdir(exist_ok=True, parents=True)
    if args.step == "score":
        score(test, keys, arrays, args.lead, destination)
    else:
        make_predictions(args.step, keys, arrays, args.batch_size, destination)
    print(
        f"{args.step} D{args.lead}: {len(keys)} site-origins, {keys.day.nunique()} dates",
        flush=True,
    )


if __name__ == "__main__":
    main()
