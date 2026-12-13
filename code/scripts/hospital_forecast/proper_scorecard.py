"""Verify full issued distributions and paired differences on original half-hour targets."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from chronos3_verification import probability_above
from classic_benchmark import benchmark_grids
from design import load
from engineered_scores import SitePanel
from horizon_design import LEADS, path_for
from spatial import LEVELS
from uncertainty import crps
from verification_examples import training_meter

CLASSIC = (
    "weekly_persistence",
    "weekly_analog",
    "last_reading",
    "climatology",
    "seasonal_ema",
    "seasonal_sarima",
    "lgb_q_load",
    "lgb_q_calendar",
    "fixed_pair",
    "lear",
)
CHRONOS = (
    "large_c32768",
    "large_c672",
    "chronos3_c32768",
    "chronos3_c672",
    "chronos2_c8192",
    "chronos2_c672",
)
RIVALS = ("timestral_c32768", "timestral_c672", "t0gamma_all_history", "t0gamma_c672")


def metrics(panel, grid, levels, threshold):
    q, y = grid, panel.y
    levels = np.asarray(levels, dtype=float)
    if (
        q.shape != (len(y), len(levels))
        or not np.isfinite(q).all()
        or np.any(np.diff(q, axis=1) < 0)
    ):
        raise ValueError("Invalid quantile forecast on scored targets")
    idx = {round(v, 6): i for i, v in enumerate(levels)}
    median = q[:, idx[0.5]]
    ae = abs(y - median)
    loss = crps(y, q, levels)
    block = {"site_nmae": panel.collect(ae), "site_ncrps": panel.collect(loss)}
    summary = {k: panel.estimate(k, v) for k, v in block.items()}
    quantiles = []
    for column, tau in enumerate(levels):
        residual = y - q[:, column]
        pin = np.maximum(tau * residual, (tau - 1) * residual)
        quantiles.append(
            dict(
                level=tau,
                pinball_kwh=pin.mean(),
                below_pct=100 * np.mean(residual < 0),
                at_or_below_pct=100 * np.mean(residual <= 0),
            )
        )
    # Fixed symmetric intervals make the WIS comparable across different native grids.
    wis = 0.5 * ae
    for coverage in (50, 80, 90):
        alpha = (100 - coverage) / 100
        lo, hi = (q[:, idx[round(v, 6)]].astype(float) for v in (alpha / 2, 1 - alpha / 2))
        width = hi - lo
        interval = width + (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
        wis += (alpha / 2) * interval
        summary.update(
            {
                f"coverage{coverage}": 100 * np.mean((lo <= y) & (y <= hi)),
                f"width{coverage}_kwh": width.mean(),
                f"interval_score{coverage}_kwh": interval.mean(),
            }
        )
    brier = (probability_above(q, threshold, levels) - (y > threshold)) ** 2
    summary.update(
        crps_kwh=loss.mean(),
        mae_kwh=ae.mean(),
        wis_kwh=wis.mean() / 3.5,
        brier=brier.mean(),
        p90_pinball_kwh=quantiles[idx[0.9]]["pinball_kwh"],
        sites=panel.ns,
        dates=panel.dates,
        rows=len(y),
        knots=len(levels),
        min_probability=levels[0],
        max_probability=levels[-1],
    )
    return summary, quantiles, block


def score(leads, arms, dest):
    out, issues, arrays = load("main")
    test = issues.query("split == 'test'").reset_index(drop=True)
    panel = SitePanel(test, arrays)
    rid, slots = np.where(panel.mask)
    _, train, _ = training_meter(arrays)
    threshold = np.nanquantile(train, 0.9, axis=0)[test.j.to_numpy()[rid]]
    assert (len(rid), panel.ns, panel.dates) == (239703, 77, 69)
    for lead in leads:
        folder = dest / f"d{lead:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        classic = (
            next(benchmark_grids(out, issues, arrays, test, [lead]))[1]
            if set(arms) & set(CLASSIC)
            else {}
        )
        for arm in arms:
            if arm in CLASSIC:
                grid, levels = classic[arm][panel.mask], LEVELS
            else:
                if arm in CHRONOS:
                    path = out / f"chronos3/native/d{lead:02d}/{arm}.npz"
                else:
                    path = out / f"chronos3/rival_endpoints/d{lead:02d}/{arm}_native.npz"
                with np.load(path) as a:
                    row, levels = a["row"], a["levels"]
                    pos = pd.Index(row).get_indexer(rid)
                    assert (pos >= 0).all() and len(row) == len(set(row)) == 5038
                    grid = a["forecast"][pos, slots]
            summary, detail, blocks = metrics(panel, grid, levels, threshold)
            # Compare the evaluated distribution against the same replay restricted to
            # the original 13 probabilities, isolating the numerical grid choice.
            ids = [list(np.round(levels, 6)).index(round(v, 6)) for v in LEVELS]
            coarse = crps(panel.y, grid[:, ids], LEVELS)
            summary["same_replay_13_ncrps"] = panel.estimate("site_ncrps", panel.collect(coarse))
            summary["same_replay_13_crps_kwh"] = coarse.mean()
            if arm not in CLASSIC:
                root = out / "chronos3"
                if arm in ("chronos3_c672", "chronos2_c672", "timestral_c672", "t0gamma_c672"):
                    prior = (
                        root / f"d{lead:02d}/base_c672.npy"
                        if arm.startswith("chronos3")
                        else path_for(out, arm.split("_")[0] + "_load", lead)
                    )
                    old = np.load(prior, mmap_mode="r")[rid, slots]
                else:
                    prior_dir = (
                        "rival_endpoints"
                        if arm in RIVALS
                        else ("large" if arm.startswith("large") else "context_full")
                    )
                    with np.load(root / prior_dir / f"d{lead:02d}" / (arm + ".npz")) as prior:
                        np.testing.assert_array_equal(prior["row"], row)
                        old = prior["forecast"][pos, slots]
                delta = abs(grid[:, ids] - old)
                summary.update(
                    original_overlap_mae_kwh=delta.mean(dtype=float),
                    original_overlap_max_kwh=delta.max(),
                    original_overlap_exact_pct=100 * np.mean(delta == 0),
                )
            pd.DataFrame([summary]).assign(lead=lead, model=arm).to_csv(
                folder / f"{arm}.csv", index=False
            )
            pd.DataFrame(detail).assign(lead=lead, model=arm).to_csv(
                folder / f"{arm}_quantiles.csv", index=False
            )
            np.savez(folder / f"{arm}_blocks.npz", **blocks)
            print(lead, arm, len(levels), round(summary["site_ncrps"], 4), flush=True)


def combine(dest):
    out, issues, arrays = load("main")
    panel = SitePanel(issues.query("split == 'test'").reset_index(drop=True), arrays)
    summaries, curves, pairs = [], [], []
    manifests = []
    test = issues.query("split == 'test'").reset_index(drop=True)
    from horizon_design import at_lead

    expected = np.flatnonzero(
        test.scheduled.to_numpy()
        & np.logical_and.reduce([at_lead(test, arrays, h).eligible for h in LEADS])
    )
    classic_ref = pd.read_csv(out / "classic_benchmark/scores.csv")
    for lead in LEADS:
        folder = dest / f"d{lead:02d}"
        blocks = {}
        for arm in (*CLASSIC, *CHRONOS, *RIVALS):
            summary = pd.read_csv(folder / f"{arm}.csv")
            assert len(summary) == 1
            if arm in CLASSIC:
                original = classic_ref.query("lead==@lead and model==@arm")
                for col in ("site_ncrps", "site_nmae", "coverage80"):
                    np.testing.assert_allclose(summary[col], original[col], rtol=1e-8)
            else:
                root = out / "chronos3"
                path = (
                    root / "rival_endpoints" / f"d{lead:02d}" / f"{arm}_native.npz"
                    if arm in RIVALS
                    else root / "native" / f"d{lead:02d}" / f"{arm}.npz"
                )
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                with np.load(path) as a:
                    np.testing.assert_array_equal(a["row"], expected)
                    raw = a["raw_forecast"]
                    lvl = a["levels"]
                    assert raw.shape == (len(expected), 50, len(lvl))
                    assert len(lvl) == (103 if arm.startswith(("large", "chronos3")) else 21)
                    valid_slots = np.arange(50) < test.n.to_numpy()[expected, None]
                    crosses = (np.diff(raw, axis=2) < 0).any(2)
                    np.testing.assert_array_equal(
                        a["forecast"], np.maximum(np.sort(raw, axis=2), 0)
                    )
                    manifests.append(
                        dict(
                            model=arm,
                            lead=lead,
                            path=path.relative_to(out),
                            sha256=digest,
                            origins=len(expected),
                            knots=len(lvl),
                            level_min=lvl[0],
                            level_max=lvl[-1],
                            raw_crossed_slot_pct=100 * crosses[valid_slots].mean(),
                        )
                    )
            summaries.append(summary)
            curves.append(pd.read_csv(folder / f"{arm}_quantiles.csv"))
            with np.load(folder / f"{arm}_blocks.npz") as a:
                blocks[arm] = {k: a[k] for k in a.files}
        for model in blocks:
            refs = {"large_c32768", "weekly_persistence"}
            if model in CHRONOS + RIVALS:
                refs.add(model.split("_")[0] + "_c672")
            if model == "lear":
                refs.add("lgb_q_calendar")
            for ref in sorted(refs - {model}):
                for row in panel.compare(blocks[model], blocks[ref]):
                    site_diff = (blocks[model][row["metric"]] - blocks[ref][row["metric"]]).sum(0)
                    pairs.append(
                        dict(
                            lead=lead,
                            model=model,
                            reference=ref,
                            sites_with_lower_loss=int((site_diff[panel.active] < 0).sum()),
                            **row,
                        )
                    )
    for name, frame in (
        ("scores", pd.concat(summaries)),
        ("quantiles", pd.concat(curves)),
        ("paired", pd.DataFrame(pairs)),
        ("native_manifest", pd.DataFrame(manifests)),
    ):
        temp = dest / f"{name}.tmp"
        frame.to_csv(temp, index=False)
        temp.replace(dest / f"{name}.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["score", "combine"])
    p.add_argument(
        "--models",
        nargs="+",
        choices=[*CLASSIC, *CHRONOS, *RIVALS, "classical"],
        default=["classical", *CHRONOS, *RIVALS],
    )
    p.add_argument("--leads", nargs="+", type=int, choices=LEADS, default=LEADS)
    a = p.parse_args()
    dest = (
        Path(__file__).resolve().parents[3]
        / "results/experiments/hospital_forecast/main/classic_benchmark/proper_scores"
    )
    if a.step == "combine":
        combine(dest)
    else:
        models = list(
            dict.fromkeys(
                [arm for item in a.models for arm in (CLASSIC if item == "classical" else (item,))]
            )
        )
        score(a.leads, models, dest)
