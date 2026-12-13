"""Fit the registered donor controls and score trust-day paths on full Large marginals."""

import argparse
import json
import os
import zlib

import numpy as np
import pandas as pd
from epicl_trust_copula import DEST, MEMBERS, STUDY, TRUST, WEIGHTS, digest, features

OUT = DEST / "large_donor_check"
ARMS = ("base_labels_base_features", "large_labels_base_features", "large_labels_large_features")


def prepare():
    from chronos3_trust_scenarios import HISTORY
    from copula import error_ranks
    from verification_examples import training_meter

    donors = pd.read_parquet(OUT / "donors.parquet")
    spec = json.loads((OUT / "protocol.json").read_text())
    assert digest(OUT / "donors.parquet") == spec["donor_hash"]
    cases = pd.read_csv(DEST / "cases.csv", parse_dates=["day"])
    test = pd.read_parquet(STUDY / "issues.parquet").query("split == 'test'").reset_index(drop=True)
    with np.load(STUDY / "panel.npz") as a:
        arrays = {k: a[k] for k in ("utc", "y")}
    _, training, _ = training_meter(arrays)
    scale = np.nanmean(training, axis=0)
    base = np.load(HISTORY, mmap_mode="r")
    with np.load(OUT / "historical_large.npz") as a:
        np.testing.assert_array_equal(a["row"], donors.row)
        history = a["forecast"]
    with np.load(STUDY / "chronos3/large/d01/large_c32768.npz") as a:
        test_lookup = (
            test.iloc[a["row"]]
            .reset_index(drop=True)
            .reset_index()
            .set_index(["day", "j"])["index"]
        )
        largeq = a["forecast"]
    folder = OUT / "matched_inputs"
    folder.mkdir(exist_ok=True)
    for tid, block in cases.groupby("trust_id"):
        source = DEST / "inputs" / f"t{tid:02d}.npz"
        with np.load(source) as a:
            dates = pd.DatetimeIndex(a["context_dates"]).as_unit("ns")
            js = a["site_indices"]
            n = len(js)
            keys = pd.MultiIndex.from_product([dates, js], names=["day", "j"])
            sub = donors.query("trust_id==@tid").set_index(["day", "j"]).loc[keys]
            ix = sub.row.to_numpy()
            shape = (len(dates), n, 48, 13)
            hbase = base[sub.history_row.to_numpy(), :48].reshape(shape).transpose(0, 2, 1, 3)
            hlarge = history[ix, :48].reshape(shape).transpose(0, 2, 1, 3)
            actual = arrays["y"][
                sub["first"].to_numpy()[:, None] + np.arange(48), np.tile(js, len(dates))[:, None]
            ]
            actual = actual.reshape(len(dates), n, 48).transpose(0, 2, 1)
            assert np.isfinite(actual).all()
            zb, zl = (error_ranks(actual, hq, scale[js]) for hq in (hbase, hlarge))
            hr, slots, global_site = a["context_row_keys"].T
            _, h = np.unique(hr, return_inverse=True)
            j = pd.Index(js).get_indexer(global_site)
            assert (j >= 0).all() and len(np.unique(h)) == len(dates)
            xb = features(dates[h], slots, j, hbase[h, slots, j], scale[js[j]], n)
            np.testing.assert_array_equal(xb, a["xtrain"])
            xl = features(dates[h], slots, j, hlarge[h, slots, j], scale[js[j]], n)
            d, s, jt = np.indices((len(block), 48, n)).reshape(3, -1)
            ts = pd.DatetimeIndex(block.day)
            test_rows = test_lookup.loc[
                pd.MultiIndex.from_arrays([ts[d], js[jt]], names=["day", "j"])
            ].to_numpy()
            xql = features(ts[d], s, jt, largeq[test_rows, s], scale[js[jt]], n).reshape(
                a["query"].shape
            )
            np.savez(
                folder / source.name,
                base_x=xb,
                large_x=xl,
                base_query=a["query"],
                large_query=xql,
                y_base=zb[h, slots, j],
                y_large=zl[h, slots, j],
                donor_base=zb,
                donor_large=zl,
                seeds=a["seeds"],
                cases=a["cases"],
                site_indices=js,
            )


def infer(members=MEMBERS):
    from pathlib import Path

    import torch
    from epicl import EpICLRegressor

    weights = Path(os.environ["EPICL_WEIGHTS"])
    assert {n: digest(weights / n) for n in WEIGHTS} == WEIGHTS
    torch.set_num_threads(2)
    for src in sorted((OUT / "matched_inputs").glob("t*.npz")):
        with np.load(src) as a:
            for arm in ARMS if members == MEMBERS else ARMS[-1:]:
                folder = (OUT if members == MEMBERS else OUT / f"members_{members}") / arm
                folder.mkdir(exist_ok=True, parents=True)
                target = folder / src.name
                if target.exists():
                    with np.load(target) as old:
                        assert old["source"].item() == digest(src)
                    continue
                predictor = "large" if arm.endswith("large_features") else "base"
                label = arm.split("_")[0]
                model = EpICLRegressor(
                    size="large",
                    latent=False,
                    n_estimators=1,
                    kv_cache=True,
                    weights=str(weights),
                    device="cuda",
                    n_jobs=2,
                    random_state=0,
                )
                model.fit(a[predictor + "_x"], a["y_" + label])
                query = a[predictor + "_query"]
                result = np.stack(
                    [
                        model.sample_joint(x, n_samples=members, noise=True, random_state=int(seed))
                        for x, seed in zip(query, a["seeds"], strict=True)
                    ]
                )
                assert (
                    result.shape == (len(query), members, query.shape[1])
                    and np.isfinite(result).all()
                )
                temp = target.with_suffix(".tmp.npz")
                np.savez(temp, draws=result, cases=a["cases"], source=digest(src))
                temp.replace(target)
                print(src.name, arm, flush=True)


def path_energy(draws, observed, scale):
    """Energy score of all 48 coincident trust totals, with fixed training scale."""
    from scipy.spatial.distance import pdist

    m, t = draws.shape
    return (np.linalg.norm(draws - observed, axis=1).mean() - pdist(draws).sum() / m**2) / (
        np.sqrt(t) * scale
    )


def score(members=MEMBERS):
    from copula import Copulas, grids, order, pack
    from copula_scores import score_day
    from design import DATES
    from horizon_comparisons import intervals
    from uncertainty import crps
    from verification_examples import training_meter

    cases = pd.read_csv(DEST / "cases.csv", parse_dates=["day"])
    assert (len(cases), cases.trust_id.nunique(), cases.day.nunique()) == (433, 12, 69)
    test = pd.read_parquet(STUDY / "issues.parquet").query("split == 'test'").reset_index(drop=True)
    with np.load(STUDY / "panel.npz") as a:
        arrays = {k: a[k] for k in ("utc", "y")}
    _, train, _ = training_meter(arrays)
    scale = np.nanmean(train, axis=0)
    with np.load(STUDY / "chronos3/native/d01/large_c32768.npz") as a:
        levels = a["levels"]
        days, y, q = pack(test.iloc[a["row"]], a["forecast"], arrays, levels)
    anchor = pd.Timestamp(DATES["main"][4])
    direct = []
    for folder in (TRUST / "native", TRUST / "c672/native"):
        d = pd.read_parquet(folder / "cases.parquet")
        pd.testing.assert_frame_equal(
            cases[["group", "day"]], d[["group", "day"]], check_dtype=False
        )
        np.testing.assert_allclose(
            json.loads((folder / "fit.json").read_text())["quantiles"], levels
        )
        direct.append(np.load(folder / "native_peak_quantiles.npy"))
    rows = []
    for tid, b in cases.groupby("trust_id"):
        filename = f"t{tid:02d}.npz"
        with np.load(OUT / "matched_inputs" / filename) as a:
            js = a["site_indices"]
            copulas = {name: Copulas(a["donor_" + name]) for name in ("base", "large")}
            np.testing.assert_array_equal(a["cases"], b.case)
        sources = {
            "original_base_labels": DEST / "joint_draws" / filename,
            **{arm: OUT / arm / filename for arm in ARMS},
        }
        if members != MEMBERS:
            sources = {ARMS[-1]: OUT / f"members_{members}" / ARMS[-1] / filename}
            copulas = {"large": copulas["large"]}
        samples = {}
        for arm, source in sources.items():
            with np.load(source) as a:
                np.testing.assert_array_equal(a["cases"], b.case)
                samples[arm] = a["draws"].reshape(len(b), members, 48, len(js))
        for i, row in enumerate(b.itertuples(index=False)):
            ix = pd.Index(days).get_loc(row.day)
            actual = y[ix][:, js].astype(float)
            total = actual.sum(axis=1)
            unit = scale[js].sum()
            marginal = grids(q[ix][:, js], members, levels)
            if members == 512:
                # Extreme midpoints extend beyond the two native boundary knots.
                np.testing.assert_array_equal(marginal[0], q[ix][:, js, 0])
                np.testing.assert_array_equal(marginal[-1], q[ix][:, js, -1])
            ranks = {arm: order(z[i]) for arm, z in samples.items()}
            for donor, model in copulas.items():
                rng = np.random.default_rng(
                    [413, zlib.crc32(row.group.encode()), row.day.toordinal()]
                )
                for method, draw in model.ranks(rng, members):
                    if method == "empirical" or (
                        donor == "large" and method in ("iid", "empirical_time")
                    ):
                        ranks[f"{donor}_{method}"] = draw
            for arm, rank in ranks.items():
                scenarios = np.take_along_axis(marginal, rank, axis=0)
                np.testing.assert_array_equal(np.sort(scenarios, axis=0), marginal)
                m = score_day(scenarios, actual, scale[js])
                trajectory = scenarios.sum(axis=2)
                m.update(
                    path_energy=path_energy(trajectory, total, unit),
                    peak_mae_kwh=abs(np.median(trajectory.max(axis=1)) - total.max()),
                )
                rows.append(dict(group=row.group, day=row.day, method=arm, **m))
            for method, native in zip(("direct_c32768", "direct_c672"), direct, strict=True):
                pred = native[row.case]
                peak = total.max()
                loss = crps(np.array([peak]), pred[None, :], levels)[0]
                lo, med, hi = (pred[list(levels).index(p)] for p in (0.1, 0.5, 0.9))
                rows.append(
                    dict(
                        group=row.group,
                        day=row.day,
                        method=method,
                        peak_ncrps=100 * loss / unit,
                        peak_crps_kwh=loss,
                        peak_mae_kwh=abs(peak - med),
                        peak_width80_kwh=hi - lo,
                        peak_coverage80=float(lo <= peak <= hi),
                    )
                )
    raw = pd.DataFrame(rows)
    assert raw.groupby("method").size().eq(433).all()
    selected = [
        "peak_crps_kwh",
        "peak_ncrps",
        "peak_mae_kwh",
        "peak_width80_kwh",
        "peak_coverage80",
        "aggregate_coverage80",
        "peak_timing_mae_h",
        "energy_score",
        "variogram_score",
        "path_energy",
    ]
    out = OUT / ("native_scores" if members == MEMBERS else f"native_scores_{members}")
    out.mkdir(exist_ok=True)
    raw.to_parquet(out / "trust_days.parquet", index=False)
    groups = {
        m: f.set_index(["group", "day"], verify_integrity=True)
        .sort_index()[selected]
        .dropna(axis=1)
        for m, f in raw.groupby("method")
    }
    summaries, paired = [], []
    for method, g in groups.items():
        summaries.append(intervals(g, anchor, 14, True, "native").assign(method=method))
        for ref in (
            {
                "large_empirical",
                "large_iid",
                "direct_c32768",
                "base_labels_base_features",
            }
            & set(groups)
        ) - {method}:
            cols = g.columns.intersection(groups[ref].columns)
            diff = g[cols] - groups[ref][cols]
            paired.append(
                intervals(diff, anchor, 14, True, "native").assign(method=method, reference=ref)
            )
    pd.concat(summaries).to_csv(out / "scores.csv", index=False)
    pd.concat(paired).to_csv(out / "paired.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["prepare", "infer", "score"])
    p.add_argument("--members", type=int, choices=(64, 512), default=MEMBERS)
    args = p.parse_args()
    if args.step == "prepare":
        prepare()
    else:
        {"infer": infer, "score": score}[args.step](args.members)
