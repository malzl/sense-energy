"""Verify maximum-context Chronos forecasts on all scheduled common hospital targets.

The default forecast uses amazon/chronos-3-large with 32,768 half-hourly
readings. From the repository root, use the Chronos 3.0.0 environment for
inference and the project environment for scoring:

    python code/scripts/hospital_forecast/chronos_full_context.py predict --leads 1 2 3 7 14
    .venv/bin/python code/scripts/hospital_forecast/chronos_full_context.py score --leads 1 2 3 7 14

Pass `--contexts 32768 672` to add the matched short-context control. Forecasts
share the fixed five-lead eligibility and include the monthly pilot's test rows.
One univariate forecast uses the site meter history and the native prediction
length of the full issue manifest. The compact NPZ saves original test-row
indices in `row` and 13 common quantiles per target slot in `forecast`.
The optional `merge` step takes one lead, one context and completed `--shards`
in order. Adjacent inputs must share at least 16 identical forecasts and the
union must cover the complete schedule. Stop the destination writer first.
"""

import argparse
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np
import pandas as pd
from chronos3_context import DIR, RESULT
from chronos3_context import MAX_CONTEXT as PILOT_MAX
from horizon_design import LEADS, at_lead, path_for
from windows import LENGTH

OUTPUT = DIR / "chronos3/context_full"
LARGE = DIR / "chronos3/large"
LARGE_ID = "amazon/chronos-3-large"
LARGE_REVISION = "7145d9f8c5e26d06b13dd03a26cb3276e22be9f6"
LARGE_SHA256 = "a99ca9fd8fa07d3ad629a41cd4b462db98ba8142e3514820bb35621f3c1a580a"
MAX_CONTEXT = {**PILOT_MAX, "large": 32768}


def atomic_archive(path, keys, forecast):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        np.savez(tmp, row=keys, forecast=forecast)
    Path(tmp.name).replace(path)


def run_inference(family, model, arrays, keys, horizon, batch_size, n):
    if family != "chronos2":
        from chronos3_forecast import forecast

        return forecast(model, keys, arrays, n, batch_size, horizon=horizon)
    from foundation import LEVELS
    from horizon_foundation import forecast_batch

    last = keys["last"].to_numpy()
    sites = keys.j.to_numpy()
    start = keys["first"].to_numpy() - last - 1
    count = keys.n.to_numpy()
    take = start[:, None] + np.minimum(np.arange(50), count[:, None] - 1)
    offsets = np.arange(1 - n, 1)
    q = np.empty((len(keys), 50, len(LEVELS)), dtype=np.float32)
    for i in range(0, len(keys), batch_size):
        batch = slice(i, i + batch_size)
        history = arrays["hist"][last[batch, None] + offsets, sites[batch, None]]
        out = forecast_batch("chronos2", model, history, horizon)
        q[batch] = np.take_along_axis(out, take[batch, :, None], axis=1)
    return np.sort(q, axis=-1)


def restore(path, rows, forecasts, available):
    with np.load(path) as old:
        indices = pd.Index(rows).get_indexer(old["row"])
        q = old["forecast"]
    if (indices < 0).any() or len(np.unique(indices)) != len(indices):
        raise ValueError(f"{path} contains unexpected forecast origins")
    if (
        q.shape != (len(indices), 50, 13)
        or not np.isfinite(q).all()
        or np.any(np.diff(q, axis=-1) < 0)
    ):
        raise ValueError(f"Invalid forecast archive {path}")
    overlap = available[indices]
    if overlap.any():
        np.testing.assert_array_equal(q[overlap], forecasts[indices[overlap]])
    forecasts[indices] = q
    available[indices] = True


def join_verified_shards(rows, shards):
    """Align site-origins, requiring independently recomputed overlap to agree bit for bit."""
    forecasts = np.empty((len(rows), 50, 13), dtype=np.float32)
    available = np.zeros(len(rows), dtype=bool)
    records = []
    for path in shards:
        previously_seen = int(available.sum())
        restore(path, rows, forecasts, available)
        with np.load(path) as source:
            count = len(source["row"])
        overlap = count - (int(available.sum()) - previously_seen)
        if previously_seen and overlap < 16:
            raise ValueError(f"{path} overlaps the preceding shards by fewer than 16 origins")
        records.append(dict(name=path.name, sha256=sha256(path), rows=count, exact_overlap=overlap))
    if not available.all():
        raise ValueError("The forecast shards do not cover the full requested schedule")
    return forecasts, records


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def merge(test, arrays, use, lead, family, context, shards):
    keys = at_lead(test, arrays, lead).loc[use]
    rows = keys.index.to_numpy()
    forecasts, records = join_verified_shards(rows, shards)
    dest = (LARGE if family == "large" else OUTPUT) / f"d{lead:02d}"
    target = dest / f"{family}_c{context}.npz"
    if target.exists():
        with np.load(target) as saved:
            np.testing.assert_array_equal(saved["row"], rows)
            np.testing.assert_array_equal(saved["forecast"], forecasts)
    else:
        atomic_archive(target, rows, forecasts)
    summary = dict(
        lead_days=lead,
        supplied_context=context,
        rows=len(rows),
        shards=records,
        forecast_sha256=sha256(target),
    )
    with NamedTemporaryFile(dir=dest, suffix=".json", delete=False, mode="w") as tmp:
        json.dump(summary, tmp, indent=2)
        tmp.write("\n")
    Path(tmp.name).replace(dest / f"{target.stem}_shards.json")


@lru_cache(maxsize=1)
def large_checkpoint_digest():
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(LARGE_ID, "model.safetensors", revision=LARGE_REVISION)
    if not isinstance(cached, str) or sha256(cached) != LARGE_SHA256:
        raise ValueError(
            f"Cached weights differ from pinned checkpoint {LARGE_ID}@{LARGE_REVISION}"
        )
    return LARGE_SHA256


def write_large_metadata(target, model, keys, lead, horizon, context, batch_size, *, origin):
    from importlib.metadata import version

    import torch
    import transformers

    spec = dict(
        manifest_origin=origin,
        checkpoint=LARGE_ID,
        revision=LARGE_REVISION,
        checkpoint_sha256=large_checkpoint_digest(),
        forecast_sha256=sha256(target),
        parameters=sum(p.numel() for p in model.model.parameters()),
        maximum_context=model.model_context_length,
        supplied_context=context,
        lead_days=lead,
        native_prediction_length=horizon,
        origin_rows=len(keys),
        dates=keys.day.nunique(),
        sites=keys.site.nunique(),
        device=torch.cuda.get_device_name(0),
        dtype=str(next(model.model.parameters()).dtype),
        batch_size=batch_size,
        cross_learning=False,
        chronos_forecasting=version("chronos-forecasting"),
        transformers=transformers.__version__,
        torch=torch.__version__,
    )
    with NamedTemporaryFile(dir=target.parent, suffix=".json", delete=False, mode="w") as tmp:
        json.dump(spec, tmp, indent=2)
        tmp.write("\n")
    Path(tmp.name).replace(target.with_name(target.stem + "_run.json"))


def predict(family, model, test, arrays, use, lead, batch_size, context):
    started = monotonic()
    native = at_lead(test, arrays, lead)
    horizon = int((native["first"] + native.n - native["last"] - 1).max())
    keys = native.loc[use]
    if keys["last"].min() + 1 < context:
        raise ValueError("Archived grid too short for the maximum context")
    rows = keys.index.to_numpy()
    dest = (LARGE if family == "large" else OUTPUT) / f"d{lead:02d}"
    dest.mkdir(exist_ok=True, parents=True)
    filename = f"{family}_c{context}.npz"
    target = dest / filename
    partial = dest / (filename + ".partial")
    available = np.zeros(len(rows), dtype=bool)
    forecasts = np.empty((len(rows), 50, 13), dtype=np.float32)
    if target.exists():
        restore(target, rows, forecasts, available)
        if not available.all():
            raise ValueError(f"Incomplete final archive {target}")
        if family == "large" and not target.with_name(target.stem + "_run.json").exists():
            # The saved rows confirm the schedule. The current hardware and software
            # describe this verification environment; the original batch size is unknown.
            write_large_metadata(
                target,
                model,
                keys,
                lead,
                horizon,
                context,
                None,
                origin="verified_existing_archive; runtime describes verification",
            )
        return
    pilot = (RESULT if lead == 1 else RESULT / f"d{lead:02d}") / filename
    if pilot.exists():
        restore(pilot, rows, forecasts, available)
    if partial.exists():
        restore(partial, rows, forecasts, available)
    remaining = np.flatnonzero(~available)
    chunk_size = 32 * batch_size
    print(f"{family} D{lead}: {len(remaining)}/{len(rows)} to run, horizon {horizon}", flush=True)
    for i in range(0, len(remaining), chunk_size):
        indices = remaining[i : i + chunk_size]
        q = run_inference(family, model, arrays, keys.iloc[indices], horizon, batch_size, context)
        if not np.isfinite(q).all() or np.any(np.diff(q, axis=-1) < 0):
            raise ValueError("Invalid predicted quantiles")
        forecasts[indices] = np.maximum(q, 0)
        available[indices] = True
        atomic_archive(partial, rows[available], forecasts[available])
        print(
            f"{family} D{lead}: {available.sum()}/{len(keys)}, {monotonic() - started:.1f}s",
            flush=True,
        )
    if not available.all():
        raise ValueError("Some site-origins were not forecast")
    if not partial.exists():
        atomic_archive(partial, rows, forecasts)
    partial.replace(target)
    if family == "large":
        write_large_metadata(
            target, model, keys, lead, horizon, context, batch_size, origin="inference"
        )


def load_model(family):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The benchmark uses a CUDA device")
    torch.set_num_threads(2)
    if family != "chronos2":
        from chronos import Chronos3Pipeline
        from chronos3_forecast import MODEL_ID, REVISION

        model = Chronos3Pipeline.from_pretrained(
            LARGE_ID if family == "large" else MODEL_ID,
            revision=LARGE_REVISION if family == "large" else REVISION,
            local_files_only=True,
            device_map="cuda:0",
            dtype=torch.bfloat16,
        )
    else:
        from horizon_foundation import initialize

        model = initialize(family)
    if model.model_context_length != MAX_CONTEXT[family]:
        raise ValueError("Unexpected checkpoint context length")
    return model


def save_table(dest, name, records):
    with NamedTemporaryFile(dir=dest, suffix=".csv", delete=False, mode="w") as tmp:
        pd.DataFrame(records).to_csv(tmp, index=False)
    Path(tmp.name).replace(dest / f"{name}.csv")


def paired_results(panel, model_cells, reference_cells):
    results = panel.compare(model_cells, reference_cells)
    for metric in ("site_ncrps", "site_nmae"):
        row = next(item for item in results if item["metric"] == metric)
        delta = (model_cells[metric] - reference_cells[metric]).sum(axis=0)[panel.active]
        site_change = 100 * delta / panel.total.sum(axis=0)[panel.active]
        np.testing.assert_allclose(site_change.mean(), row["change"], atol=1e-10)
        row.update(
            sites_evaluated=len(site_change),
            sites_with_lower_error=(site_change < 0).sum(),
            median_site_change=np.median(site_change),
            q25_site_change=np.quantile(site_change, 0.25),
            q75_site_change=np.quantile(site_change, 0.75),
        )
    return results


def compare_monthly_context(keys, arrays, lead, forecasts, dest):
    """Isolate checkpoint size by matching both models at their shared 32,768 context."""
    from engineered_scores import SitePanel

    pilot = RESULT if lead == 1 else RESULT / f"d{lead:02d}"
    with np.load(pilot / "chronos3_c32768.npz") as saved:
        pilot_rows = saved["row"]
        rows = keys.index.get_indexer(pilot_rows)
        if (rows < 0).any():
            raise ValueError("A monthly pilot origin is absent from the full schedule")
        subset = {name: q[rows] for name, q in forecasts.items()}
        subset["chronos3_c32768"] = saved["forecast"]
    with np.load(pilot / "chronos2_c8192.npz") as saved:
        np.testing.assert_array_equal(saved["row"], pilot_rows)
        subset["chronos2_c8192"] = saved["forecast"]
    panel = SitePanel(keys.loc[pilot_rows], arrays)
    if (len(panel.y), panel.ns, panel.dates) != (41603, 77, 12):
        raise ValueError("The monthly pilot panel has changed")
    paired, summaries, cells = [], [], {}
    for arm, q in subset.items():
        metrics, cells[arm] = panel.evaluate(q)
        summaries.append(dict(lead=lead, arm=arm, **metrics))
    for arm, refblocks in cells.items():
        if arm == "large_c32768":
            continue
        for result in paired_results(panel, cells["large_c32768"], refblocks):
            paired.append(dict(lead=lead, model="large_c32768", reference=arm, **result))
    save_table(dest, "monthly_matched_scores", summaries)
    save_table(dest, "monthly_matched_paired", paired)


def score(test, arrays, use, lead, family):
    from engineered_scores import SitePanel

    dest = (LARGE if family == "large" else OUTPUT) / f"d{lead:02d}"
    keys = at_lead(test, arrays, lead).loc[use]
    rows = keys.index.to_numpy()
    panel = SitePanel(keys, arrays)
    if (len(panel.y), panel.ns, panel.dates) != (239703, 77, 69):
        raise ValueError("Unexpected common test support")

    c2 = np.load(path_for(DIR, "chronos2_load", lead), mmap_mode="r")[rows]
    tree = np.load(path_for(DIR, "lgb_q_calendar", lead), mmap_mode="r")[rows]
    forecasts = {
        "chronos2_c672": c2,
        "chronos3_c672": np.load(
            DIR / "chronos3" / f"d{lead:02d}" / "base_c672.npy", mmap_mode="r"
        )[rows],
        "weekly_persistence": np.load(path_for(DIR, "weekly_persistence", lead), mmap_mode="r")[
            rows
        ],
        "fixed_pair": 0.5 * (c2 + tree),
    }
    arms = [*(PILOT_MAX.items()), ("large", LENGTH), ("large", MAX_CONTEXT["large"])]
    for arm, n in arms:
        name = f"{arm}_c{n}"
        path = (LARGE if arm == "large" else OUTPUT) / f"d{lead:02d}" / f"{name}.npz"
        if not path.exists():
            continue
        with np.load(path) as predictions:
            np.testing.assert_array_equal(predictions["row"], rows)
            forecasts[name] = predictions["forecast"]
    if family == "large" and not any(name.startswith("large_") for name in forecasts):
        raise FileNotFoundError(f"Large predictions missing in {dest}")
    if family == "large" and "large_c32768" in forecasts and lead in (1, 14):
        compare_monthly_context(keys, arrays, lead, forecasts, dest)

    summaries, cells, comparisons = [], {}, []
    archived = pd.read_csv(DIR / "classic_benchmark/scores.csv")
    archived = archived.loc[archived.lead.eq(lead)].set_index("model")
    archived_names = {
        "chronos2_c672": "chronos2_load",
        "chronos3_c672": "chronos3_base_c672",
        "weekly_persistence": "weekly_persistence",
        "fixed_pair": "fixed_pair",
    }
    for name, grid in forecasts.items():
        summary, cells[name] = panel.evaluate(grid)
        if name in archived_names:
            baseline = archived.loc[archived_names[name]]
            for metric in ("rows", "dates", "sites", "site_ncrps", "site_nmae", "coverage80"):
                np.testing.assert_allclose(summary[metric], baseline[metric], atol=1e-8)
        summaries.append(dict(lead=lead, arm=name, **summary))
    for name in ("large_c32768", "large_c672", "chronos3_c32768", "chronos2_c8192"):
        if name not in cells:
            continue
        for reference in cells:
            if reference == name or (name == "chronos2_c8192" and reference != "chronos2_c672"):
                continue
            for record in paired_results(panel, cells[name], cells[reference]):
                comparisons.append(dict(lead=lead, model=name, reference=reference, **record))

    prefix = np.vstack(
        [
            np.zeros((1, arrays["y"].shape[1]), dtype="int32"),
            np.cumsum(np.isfinite(arrays["y"]), axis=0, dtype="int32"),
        ]
    )
    end = keys["last"].to_numpy() + 1
    j = keys.j.to_numpy()
    coverage = []
    for n in sorted({LENGTH, *MAX_CONTEXT.values()}):
        counts = prefix[end, j] - prefix[end - n, j]
        coverage.append(
            dict(
                lead=lead,
                context=n,
                site_origins=len(keys),
                original=int(counts.sum()),
                slots=n * len(keys),
                original_pct=100 * counts.mean() / n,
                median_original_pct=100 * np.median(counts) / n,
                min_original_pct=100 * counts.min() / n,
            )
        )
    dates = pd.DataFrame({"day": keys.day, "scored_readings": panel.mask.sum(axis=1)})
    dates = dates.groupby("day", as_index=False).agg(
        site_origins=("day", "size"), readings=("scored_readings", "sum")
    )
    for name, records in (
        ("scores", summaries),
        ("paired", comparisons),
        ("history_coverage", coverage),
        ("schedule", dates),
    ):
        save_table(dest, name, records)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=["predict", "score", "merge"])
    parser.add_argument("--family", choices=MAX_CONTEXT, default="large")
    parser.add_argument("--leads", type=int, nargs="+", choices=LEADS, default=LEADS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--contexts", type=int, nargs="+")
    parser.add_argument("--shards", type=Path, nargs="+")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.step == "merge" and (
        len(args.leads) != 1 or len(args.contexts or []) != 1 or len(args.shards or []) < 2
    ):
        parser.error("merge requires one lead, one context and at least two shard paths")
    os.environ["HF_HUB_OFFLINE"] = "1"
    test = pd.read_parquet(DIR / "issues.parquet").query("split == 'test'").reset_index(drop=True)
    with np.load(DIR / "panel.npz") as archive:
        arrays = {
            k: archive[k]
            for k in (("y", "utc", "hist") if args.step == "predict" else ("y", "utc"))
        }
    use = test.scheduled.to_numpy() & np.logical_and.reduce(
        [at_lead(test, arrays, lead).eligible for lead in LEADS]
    )
    model = load_model(args.family) if args.step == "predict" else None
    for lead in args.leads:
        if args.step == "predict":
            for context in args.contexts or [MAX_CONTEXT[args.family]]:
                if context not in (LENGTH, MAX_CONTEXT[args.family]):
                    raise ValueError(f"Unsupported context {context}")
                predict(args.family, model, test, arrays, use, lead, args.batch_size, context)
        elif args.step == "merge":
            merge(test, arrays, use, lead, args.family, args.contexts[0], args.shards)
        else:
            score(test, arrays, use, lead, args.family)


if __name__ == "__main__":
    main()
