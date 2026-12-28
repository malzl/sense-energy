"""Replay Chronos-3 Large on the frozen EpICL donor dates; compare dependence on matched history."""

import argparse
import json
from time import monotonic

import epicl_trust_copula as base
import numpy as np
import pandas as pd
from horizon_design import at_lead

DEST = base.DEST / "large_donor_check"
CONTEXT = 32768


def register():
    from copula_dates import historical_issues
    from horizon_design import TZ
    from horizon_joint import eligibility

    p = json.loads((base.DEST / "protocol.json").read_text())
    assert base.digest(base.DEST / "cases.csv") == p["cases_sha256"]
    assert base.digest(base.DEST / "contexts.csv") == p["context_manifest_sha256"]
    metadata = pd.read_csv(base.DEST / "contexts.csv")
    keys = pd.read_parquet(base.STUDY / "issues.parquet")
    history = historical_issues(keys).reset_index(drop=True)
    with np.load(base.STUDY / "panel.npz") as a:
        arrays = {key: a[key] for key in ("utc", "y")}
    origin = at_lead(history, arrays, 1)
    origin["history_row"] = np.arange(len(origin))
    origin["common_eligible"] = eligibility(history, arrays)
    by_day_site = origin.set_index(["day", "j"], verify_integrity=True)
    select = []
    for row in metadata.itertuples(index=False):
        source = base.DEST / "inputs" / f"t{row.trust_id:02d}.npz"
        assert base.digest(source) == row.input_sha256
        with np.load(source) as a:
            ids = pd.MultiIndex.from_product(
                [pd.DatetimeIndex(a["context_dates"]).as_unit("ns"), a["site_indices"]],
                names=["day", "j"],
            )
        select.append(by_day_site.loc[ids].reset_index().assign(trust_id=row.trust_id))
    donors = pd.concat(select, ignore_index=True)
    assert donors.history_row.is_unique and donors.common_eligible.all() and donors.n.eq(48).all()
    assert set(donors.split.unique()) <= {"train", "validation"}
    close = (donors.day + pd.Timedelta(days=1)).dt.tz_localize(TZ)
    assert close.max() <= pd.Timestamp(p["historical_cutoff"])
    y = arrays["y"]
    last = donors["last"].to_numpy()
    js = donors.j.to_numpy()
    first_observed = np.isfinite(y).argmax(axis=0)[js]
    span = np.minimum(CONTEXT, last - first_observed + 1)
    assert (span > 0).all()
    truth = y[donors["first"].to_numpy()[:, None] + np.arange(48), js[:, None]]
    assert np.isfinite(truth).all()
    counts = np.vstack(
        [np.zeros((1, y.shape[1]), dtype="int32"), np.cumsum(np.isfinite(y), axis=0, dtype="int32")]
    )
    donors["context"] = span
    donors["first_observed"] = first_observed
    donors["original_inputs"] = counts[last + 1, js] - counts[last + 1 - span, js]
    donors = donors.sort_values("history_row").reset_index(drop=True)
    donors["row"] = np.arange(len(donors))
    DEST.mkdir(parents=True, exist_ok=True)
    donors[
        [
            "row",
            "trust_id",
            "history_row",
            "site",
            "j",
            "day",
            "split",
            "issue",
            "first",
            "last",
            "n",
            "first_observed",
            "context",
            "original_inputs",
        ]
    ].to_parquet(DEST / "donors.parquet", index=False)
    sources = dict(
        original_case_hash=p["cases_sha256"],
        base_context_manifest=p["context_manifest_sha256"],
        donor_hash=base.digest(DEST / "donors.parquet"),
        cases=433,
        origins=len(donors),
        donor_dates=int(donors.day.nunique()),
        context_min=int(span.min()),
        context_max=int(span.max()),
        context_median=float(np.median(span)),
        full_context_cases=int(np.sum(span == CONTEXT)),
        observed_pct=100 * donors.original_inputs.sum() / span.sum(),
        earliest=str(donors.day.min().date()),
        latest=str(donors.day.max().date()),
        historical_cutoff=p["historical_cutoff"],
        arms=[
            "base_labels_base_features",
            "large_labels_base_features",
            "large_labels_large_features",
            "matched_base_shared_days",
            "matched_large_shared_days",
        ],
        selection="Identical complete donor dates and site rosters, same site/slot EpICL rows and seeds. "
        "Compute standardized error ranks within each fixed trust's selected donor dates for both models.",
    )
    (DEST / "protocol.json").write_text(json.dumps(sources, indent=2) + "\n")
    print(json.dumps(sources, indent=2))


def forecast(batch_size):
    import torch
    from chronos3_forecast import forecast as predict
    from chronos_full_context import atomic_archive, load_model, restore

    p = json.loads((DEST / "protocol.json").read_text())
    assert p["donor_hash"] == base.digest(DEST / "donors.parquet")
    keys = pd.read_parquet(DEST / "donors.parquet")
    rows = keys.row.to_numpy()
    target = DEST / "historical_large.npz"
    partial = DEST / "historical_large.partial"
    grid = np.empty((len(keys), 50, 13), dtype="float32")
    ready = np.zeros(len(rows), dtype=bool)
    if target.exists():
        restore(target, rows, grid, ready)
        assert ready.all()
        return
    if partial.exists():
        restore(partial, rows, grid, ready)
    with np.load(base.STUDY / "panel.npz") as a:
        hist = a["hist"]
    for j, g in keys.groupby("j"):
        assert g.first_observed.nunique() == 1  # noqa: PD101
        hist[: g.first_observed.iloc[0], j] = np.nan
    model = load_model("large")
    assert model.model_context_length == CONTEXT
    start = monotonic()
    horizon = int((keys["first"] + keys.n - keys["last"] - 1).max())
    remain = keys.loc[~ready].sort_values("context").index.to_numpy()
    for i in range(0, len(remain), batch_size):
        idx = remain[i : i + batch_size]
        batch = keys.loc[idx]
        max_width = int(batch.context.max())
        # Right-align shorter inputs with native missing padding, never pre-activation zeros.
        steps = batch["last"].to_numpy()[:, None] + np.arange(1 - max_width, 1)
        v = hist[steps.clip(min=0), batch.j.to_numpy()[:, None]].copy()
        v[steps < 0] = np.nan
        first = batch.first_observed.to_numpy()[:, None]
        assert not np.isfinite(v[steps < first]).any()
        np.testing.assert_array_equal(np.isfinite(v).sum(axis=1), batch.context.to_numpy())
        assert np.all(np.sum(steps >= first, axis=1) == batch.context.to_numpy())
        q = predict(model, batch, {"hist": hist}, max_width, batch_size, horizon=horizon)
        assert np.isfinite(q).all() and (np.diff(q, axis=-1) >= 0).all()
        grid[idx] = np.maximum(q, 0)
        ready[idx] = True
        if i // batch_size % 8 == 7 or i + batch_size >= len(remain):
            atomic_archive(partial, rows[ready], grid[ready])
            print(f"Large donors {ready.sum()}/{len(keys)}, {monotonic() - start:.1f}s", flush=True)
    assert ready.all()
    partial.replace(target)
    from chronos_full_context import LARGE_ID, LARGE_REVISION

    (DEST / "replay.json").write_text(
        json.dumps(
            dict(
                model=LARGE_ID,
                revision=LARGE_REVISION,
                donor_hash=p["donor_hash"],
                archive_sha256=base.digest(target),
                dtype="bfloat16",
                batch_size=batch_size,
                native_horizon=horizon,
                cross_learning=False,
                torch=torch.__version__,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "forecast"))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.stage == "register":
        register()
    else:
        forecast(args.batch_size)
