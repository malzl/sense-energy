"""Verify long meter histories for both frozen rivals on the common five-lead site panel.

Run predict with the existing Timestral/T0 interpreter, then score with the study
interpreter. Timestral receives its checkpoint maximum. T0 receives the time grid
from each site's first original meter observation through each issue cutoff. The
common causal fills are used for subsequent gaps, as in the 672-reading control.
"""

import argparse
import json
import os
from importlib.metadata import version
from time import monotonic

import numpy as np
import pandas as pd
from chronos_full_context import LARGE, atomic_archive, paired_results, restore, save_table
from horizon_design import LEADS, at_lead, path_for
from windows import OUT

STUDY = OUT / "main"
DEST = STUDY / "chronos3/rival_endpoints"
CHECKPOINT = {
    "timestral": ("mistralai/Timestral-209M", "9874d252ab0aae16f7f7c999f98f98d6ad7d8365"),
    "t0gamma": ("theforecastingcompany/t0-gamma", "fef67abad3eed4f227c7b536a6e8ee4e9ab1080d"),
}
LABEL = {"timestral": "c32768", "t0gamma": "all_history"}


def target_steps(keys):
    offset = (keys["first"] - keys["last"] - 1).to_numpy()[:, None]
    return offset + np.minimum(np.arange(50), keys.n.to_numpy()[:, None] - 1)


def forecast_inputs(family, model, history, last, sites, width, horizon, steps, batch_size):
    from foundation import LEVELS, run_batches

    x = history[last[:, None] + np.arange(1 - width, 1), sites[:, None]]
    q, _ = run_batches(family, model, x, horizon, None, LEVELS, batch_size, "cuda:0")
    grid = np.take_along_axis(q, steps[:, :, None], axis=1)
    return np.maximum(0, np.sort(grid, axis=-1))


def audit(family, model, arrays, test, leads):
    """Replay the beginning, middle and end of the historical 672-step control."""
    records = []
    for lead in leads:
        keys = at_lead(test, arrays, lead)
        horizon = int((keys["first"] + keys.n - keys["last"] - 1).max())
        old = np.load(path_for(STUDY, family + "_load", lead), mmap_mode="r")
        for i in [0, len(keys) // 2 // 256 * 256, len(keys) // 256 * 256 - 32]:
            origin = keys.iloc[i : i + 32]
            grid = forecast_inputs(
                family,
                model,
                arrays["hist"],
                origin["last"].to_numpy(),
                origin.j.to_numpy(),
                672,
                horizon,
                target_steps(origin),
                32,
            )
            diff = abs(old[i : i + len(origin)] - grid)
            np.testing.assert_array_equal(grid, old[i : i + len(origin)])
            records.append(
                dict(
                    model=family,
                    lead=lead,
                    first_test_row=i,
                    site_origins=len(origin),
                    same_fraction=(diff == 0).mean(),
                    mae_kwh=diff.mean(),
                    maximum_difference_kwh=diff.max(),
                    mean_abs_pct_of_forecast=100 * diff.sum() / grid.sum(),
                )
            )
    DEST.mkdir(parents=True, exist_ok=True)
    save_table(DEST, family + "_control_replay_audit", records)


def predict(family, model, arrays, test, use, lead, batch_size):
    import torch
    from foundation import LEVELS

    start = monotonic()
    full = at_lead(test, arrays, lead)
    horizon = int((full["first"] + full.n - full["last"] - 1).max())
    keys = full.loc[use]
    rows = keys.index.to_numpy()
    last = keys["last"].to_numpy()
    sites = keys.j.to_numpy()
    first_observed = np.isfinite(arrays["y"]).argmax(axis=0)[sites]
    span = last - first_observed + 1
    if family == "timestral":
        assert model.max_context == 32768 and span.min() >= model.max_context
        span = np.full(len(keys), model.max_context)
    elif horizon > model.max_horizon:
        raise ValueError("This benchmark expects a single native T0 forecast pass")
    take = target_steps(keys)
    assert span.min() > 0 and take.min() >= 0 and take.max() < horizon
    dest = DEST / f"d{lead:02d}"
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / f"{family}_{LABEL[family]}.npz"
    partial = target.with_suffix(".partial")
    available = np.zeros(len(rows), dtype=bool)
    forecasts = np.empty((len(keys), 50, len(LEVELS)), dtype=np.float32)
    if target.exists():
        restore(target, rows, forecasts, available)
        assert available.all()
        if target.with_suffix(".json").exists():
            spec = json.loads(target.with_suffix(".json").read_text())
            assert (spec["checkpoint"], spec["revision"]) == CHECKPOINT[family]
            assert spec["context"] == LABEL[family] and spec["origins"] == len(rows)
            return
    elif partial.exists():
        restore(partial, rows, forecasts, available)
    # Equal input widths avoid prepending fictitious readings to shorter site histories.
    remaining = pd.Series(span)[~available]
    count_saved = available.sum()
    for width, ids in remaining.groupby(remaining, sort=True).groups.items():
        indices = ids.to_numpy()
        for offset in range(0, len(indices), 128):
            batch = indices[offset : offset + 128]
            forecasts[batch] = forecast_inputs(
                family,
                model,
                arrays["hist"],
                last[batch],
                sites[batch],
                width,
                horizon,
                take[batch],
                batch_size,
            )
            available[batch] = True
            if available.sum() - count_saved >= 128:
                atomic_archive(partial, rows[available], forecasts[available])
                count_saved = available.sum()
                print(
                    f"{family} D{lead}: saved {count_saved}/{len(rows)}, "
                    f"{monotonic() - start:.1f}s",
                    flush=True,
                )
    assert available.all() and np.isfinite(forecasts).all()
    if not target.exists():
        atomic_archive(partial, rows, forecasts)
        partial.replace(target)
    counts = np.vstack(
        [
            np.zeros((1, arrays["y"].shape[1]), dtype="int32"),
            np.cumsum(np.isfinite(arrays["y"]), axis=0, dtype="int32"),
        ]
    )
    original = counts[last + 1, sites] - counts[last + 1 - span, sites]
    spec = dict(
        checkpoint=CHECKPOINT[family][0],
        revision=CHECKPOINT[family][1],
        runtime=version("timestral" if family == "timestral" else "tfc-t0"),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0),
        lead=lead,
        horizon=horizon,
        origins=len(rows),
        dates=keys.day.nunique(),
        sites=keys.site.nunique(),
        context=LABEL[family],
        steps_min=int(span.min()),
        steps_max=int(span.max()),
        steps_median=float(np.median(span)),
        original_readings=int(original.sum()),
        total_input_slots=int(span.sum()),
        quantiles=LEVELS,
    )
    temp = target.with_suffix(".tmp.json")
    temp.write_text(json.dumps(spec, indent=2) + "\n")
    temp.replace(target.with_suffix(".json"))


def score(test, arrays, use, lead):
    from engineered_scores import SitePanel

    dest = DEST / f"d{lead:02d}"
    keys = at_lead(test, arrays, lead).loc[use]
    rows = keys.index.to_numpy()
    panel = SitePanel(keys, arrays)
    assert (len(panel.y), panel.ns, panel.dates) == (239703, 77, 69)
    forecasts = {}
    with np.load(LARGE / f"d{lead:02d}/large_c32768.npz") as archive:
        np.testing.assert_array_equal(archive["row"], rows)
        forecasts["large_c32768"] = archive["forecast"]
    for family, label in LABEL.items():
        name = f"{family}_{label}"
        with np.load(dest / (name + ".npz")) as archive:
            np.testing.assert_array_equal(archive["row"], rows)
            forecasts[name] = archive["forecast"]
        forecasts[family + "_c672"] = np.load(
            path_for(STUDY, family + "_load", lead), mmap_mode="r"
        )[rows]
    metrics, cells, comparisons = [], {}, []
    archived = pd.read_csv(STUDY / "classic_benchmark/scores.csv")
    archived = archived.loc[archived.lead.eq(lead)].set_index("model")
    for name, grid in forecasts.items():
        result, cells[name] = panel.evaluate(grid)
        if name.endswith("_c672"):
            ref = archived.loc[name.replace("_c672", "_load")]
            for metric in ("rows", "dates", "sites", "site_ncrps", "site_nmae", "coverage80"):
                np.testing.assert_allclose(result[metric], ref[metric], atol=1e-8)
        zero = {metric: np.zeros_like(value) for metric, value in cells[name].items()}
        for interval in panel.compare(cells[name], zero):
            metric = interval["metric"]
            if metric in ("site_ncrps", "coverage80"):
                result[metric + "_lo"] = interval["lo"]
                result[metric + "_hi"] = interval["hi"]
        metrics.append(dict(lead=lead, arm=name, **result))
    official = pd.read_csv(LARGE / f"d{lead:02d}/scores.csv").query("arm == 'large_c32768'")
    if len(official) != 1:
        raise ValueError("Expected one matched primary Chronos-3 Large score")
    for name in ("rows", "dates", "sites", "site_ncrps", "site_nmae", "coverage80"):
        np.testing.assert_allclose(metrics[0][name], official.iloc[0][name])
    for family, label in LABEL.items():
        name = f"{family}_{label}"
        for ref in (family + "_c672", "large_c32768"):
            for record in paired_results(panel, cells[name], cells[ref]):
                comparisons.append(dict(lead=lead, model=name, reference=ref, **record))
    save_table(dest, "scores", metrics)
    save_table(dest, "paired", comparisons)
    print(
        pd.DataFrame(metrics)[["arm", "lead", "site_ncrps", "coverage80", "width80_kwh"]]
        .round(3)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score", "audit"))
    parser.add_argument("--family", choices=CHECKPOINT)
    parser.add_argument("--leads", type=int, nargs="+", choices=LEADS, default=LEADS)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.stage != "score":
        import torch
        from foundation import load_model

        if not args.family or not torch.cuda.is_available():
            parser.error("Inference requires a family and a visible GPU")
        torch.set_num_threads(2)
        model = load_model(args.family, "cuda:0")
    test = pd.read_parquet(STUDY / "issues.parquet").query("split == 'test'").reset_index(drop=True)
    with np.load(STUDY / "panel.npz") as archive:
        fields = ("utc", "y", "hist") if args.stage != "score" else ("utc", "y")
        arrays = {key: archive[key] for key in fields}
    if args.stage == "audit":
        audit(args.family, model, arrays, test, args.leads)
        raise SystemExit(0)
    use = test.scheduled.to_numpy() & np.logical_and.reduce(
        [at_lead(test, arrays, lead).eligible for lead in LEADS]
    )
    for lead in args.leads:
        if args.stage == "predict":
            predict(args.family, model, arrays, test, use, lead, args.batch_size)
        else:
            score(test, arrays, use, lead)
