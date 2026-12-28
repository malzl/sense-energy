"""Reproduce the SENSE dependence controls and select a mixture on validation dates.

Run from the authorised project root with the ICML arrays already prepared.
Only the three aggregate tables in summaries/ contain no case data. The case scores in
local/nhs/rank_choice.npz are private and follow test/index.csv row order.

Each alternative rearranges the same 28 values in each half-hour. Weight
denotes the probability of the alternative, with the remaining mass on
historical error ranks. We select one rule for all sites and decisions by
mean capacity use over nine settings. No test score or archived aggregate
result enters the choice of dependence rule or weight.
"""

import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

os.environ.update(
    OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", SPANS_SLOTS="48"
)

import numpy as np
import pandas as pd
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parent
TRAJECTORIES = ROOT.parent / "icml_trajectories"
CANDIDATES = ("levels", "weekday", "gaussian")


def clinical_source():
    # The archived clinical preprocessor imports a different module named score.
    original = sys.path.copy()
    previous = sys.modules.pop("score", None)
    try:
        import nhs_source

        return nhs_source
    finally:
        sys.path[:] = original
        sys.modules.pop("score", None)
        if previous is not None:
            sys.modules["score"] = previous


src = clinical_source()
sys.path.insert(1, str(TRAJECTORIES))
import budget  # noqa: E402
import temporal_selection as selection  # noqa: E402
from data import LOCAL, OUT, load  # noqa: E402
from score import summarize  # noqa: E402
from score_paths import matched_donors  # noqa: E402
from trajectory_metrics import evaluate, mix, ranks, trajectories  # noqa: E402

assert Path(sys.modules["score"].__file__).resolve() == ROOT / "score.py"


def matching_days(meta, site, early):
    """Last 28 complete days of the same type through t-2, on the raw calendar."""
    origin = pd.Timestamp(2024 if early else 2025, 6, 1)
    target = src.date.get_loc(origin) + meta.day.to_numpy()
    np.testing.assert_array_equal(src.date[target].dayofweek, meta.week.to_numpy())
    weekend = src.date.dayofweek >= 5
    donors = np.empty((len(meta), 28), dtype=int)
    for category in (False, True):
        # Restrict the donor pool to the period available before the last issue.
        eligible = np.flatnonzero(
            src.valid[: target.max() - 1, site] & (weekend[: target.max() - 1] == category)
        )
        rows = weekend[target] == category
        end = np.searchsorted(eligible, target[rows] - 2, side="right")
        assert np.all(end >= 28)
        donors[rows] = eligible[end[:, None] + np.arange(-28, 0)]
    assert np.all(donors <= target[:, None] - 2)
    assert np.all(weekend[donors] == weekend[target, None])
    paths = src.y[donors, site]
    if not early:
        # Original helper hard-codes June 2025 and is valid for test only.
        np.testing.assert_array_equal(paths, matched_donors(meta, site))
    return paths


def panels(meta, early):
    """Regenerate each case and verify the row order, labels and fixed margins."""
    phase = "train" if early else "test"
    archived = {key: load("nhs", phase, key) for key in ("daily", "alt", "y")}
    cursor = 0
    for m, q, order, obs, old, _, _ in src.cases(early):
        site = int(m.j.iloc[0])
        expected = meta.loc[meta.j.eq(site)]
        if expected.empty:
            continue
        ix = np.searchsorted(m.day.to_numpy(), expected.day.to_numpy())
        part = m.iloc[ix].reset_index(drop=True)
        part["cluster"] = pd.factorize(src.r.trust)[0][site]
        pd.testing.assert_frame_equal(part, expected.reset_index(drop=True), check_dtype=False)
        np.testing.assert_array_equal(meta.index[cursor : cursor + len(part)], expected.index)
        cursor += len(part)
        q, order, obs = q[ix], order[ix], obs[ix]
        # Same per-site random streams, with Gaussian draws before permutations,
        # as in score_paths.py. No simulation seeds chosen from observed performance.
        rng = np.random.default_rng(413 + site)
        z = ndtri(src.GRID)[order] @ rng.normal(size=(len(q), 28, 28))
        paths = {
            "history": src.assemble(q, order),
            "levels": src.assemble(q, ranks(old[ix])),
            "weekday": src.assemble(q, ranks(matching_days(part, site, early))),
            "gaussian": src.assemble(q, z.argsort(-1).argsort(-1)),
        }
        if not early:
            flat = np.broadcast_to(np.arange(28), order.shape)
            paths["independent"] = src.assemble(q, rng.permuted(flat, axis=-1))
        for key, actual in (("y", obs), ("alt", paths["levels"]), ("daily", paths["history"])):
            np.testing.assert_array_equal(actual, archived[key][expected.index])
        marginal = np.sort(paths["history"], axis=1)
        for series in paths.values():
            np.testing.assert_array_equal(np.sort(series, axis=1), marginal)
        yield obs, paths
    assert cursor == len(meta)


def choose():
    meta, train, valid = selection.split("nhs")
    validation = meta.iloc[valid]
    raw = {name: [] for name in ("history", *CANDIDATES, "target")}
    for obs, paths in panels(validation, True):
        for name, y in {**paths, "target": obs}.items():
            raw[name].append(selection.values(y))
    values = {
        name: {k: np.concatenate([case[k] for case in records]) for k in selection.K}
        for name, records in raw.items()
    }
    rows = []
    for name in CANDIDATES:
        for weight in selection.WEIGHTS:
            use = selection.measure(
                validation, values["history"], values[name], values["target"], weight
            )
            rows.append(dict(method=name, weight=weight, use=use))
    grid = pd.DataFrame(rows)
    assert np.ptp(grid.loc[grid.weight.eq(0), "use"]) < 1e-10
    # Prefer less mass on the alternative, then lexical order in the event of a tie.
    best = grid.sort_values(["use", "weight", "method"], ascending=[False, True, True]).index[0]
    grid["selected"] = grid.index == best
    grid["training"] = len(train)
    grid["embargo"] = len(meta) - len(train) - len(valid)
    grid["validation"] = len(valid)
    grid["dates"] = validation.day.nunique()
    grid["series"] = validation.j.nunique()
    offset = src.date.get_loc("2024-06-01")
    grid["start"] = src.date[offset + validation.day.min()].date().isoformat()
    grid["end"] = src.date[offset + validation.day.max()].date().isoformat()
    grid.to_csv(OUT / "selected_dependence_validation.csv", index=False)
    print(grid.to_string(index=False), flush=True)
    return grid.loc[best, "method"], float(grid.loc[best, "weight"])


def mixture(history, alternate, weight):
    # For exact empirical gap CRPS use the discrete mixture, not a weighted
    # average of the two component CRPS values. Replication is exact at quarters.
    if weight == 0:
        return history
    if weight == 1:
        return alternate
    if weight == 0.5:
        return mix(history, alternate)
    assert weight in (0.25, 0.75)
    return (
        (1 - weight) * history[0] + weight * alternate[0],
        (1 - weight) * history[1] + weight * alternate[1],
        np.concatenate(
            [history[2]] * int(4 - 4 * weight) + [alternate[2]] * int(4 * weight), axis=1
        ),
        selection.mix(history[3], alternate[3], weight),
    )


def joint(forecast, reward):
    """Reuse the same mixture for a choice of duration, start and abstention."""
    # Unlike selection.values, trajectory_metrics omits the 15% capacity.
    capacities = (5, 10, 20)
    pred = [
        d * forecast[3][k][:, capacities.index(d)]
        for k, d in zip(budget.WIDTH, budget.POWER, strict=True)
    ]
    achieved = budget.evaluate(pred, reward)
    return {key: achieved[key] for key in ("joint", "joint_0", "joint_5")}


def check_mixtures(obs, history, alternative):
    """Check all six scores against direct replication of paths on a subset."""
    a, b = trajectories(history), trajectories(alternative)
    for weight in selection.WEIGHTS:
        mixed = mixture(a, b, weight)
        weighted = evaluate(mixed, obs)
        count = int(4 * weight)
        repeated = np.concatenate([history] * (4 - count) + [alternative] * count, axis=1)
        direct = evaluate(trajectories(repeated), obs)
        for key in weighted:
            np.testing.assert_allclose(weighted[key], direct[key], atol=1e-10, rtol=0)
        reward = budget.reductions(obs)
        replicated = budget.evaluate(budget.reductions(repeated), reward)
        for key, actual in joint(mixed, reward).items():
            np.testing.assert_allclose(actual, replicated[key], atol=1e-10, rtol=0)


def compare_archive(summary):
    """The seven old control results serve as an independent numerical check only."""
    archive = pd.read_csv(TRAJECTORIES / "dependence.csv")
    archive = archive.loc[
        archive.ref.eq("whole_day") & ~archive.method.str.startswith("nested")
    ].copy()
    archive["method"] = archive.method.replace({"whole_day": "history"})
    new = summary[summary.method.ne("rank_choice") & ~summary.metric.str.startswith("joint")]
    comparison = new.merge(archive, on=["method", "metric"], suffixes=("", "_old"), validate="1:1")
    assert len(comparison) == len(new) == len(archive) == 7 * 6
    cols = ("mean", "diff", "low", "high")
    for col in cols:
        comparison[f"abs_difference_{col}"] = abs(comparison[col] - comparison[f"{col}_old"])
        assert comparison[f"abs_difference_{col}"].max() < 1e-10
    for key, old in [("larger", "positive"), ("series", "sites"), ("N", "n"), ("days", "days_old")]:
        np.testing.assert_array_equal(comparison[key], comparison[old])
    return comparison[["method", "metric", *(f"abs_difference_{col}" for col in cols)]]


def test(method, weight):
    meta = pd.read_csv(LOCAL / "nhs/test/index.csv")
    assert len(meta) == 21240 and meta.j.nunique() == 77
    logs = {}
    for obs, paths in panels(meta, False):
        if not logs:
            check_mixtures(obs[:16], paths["history"][:16], paths[method][:16])
        forecasts = {name: trajectories(z) for name, z in paths.items()}
        for name in ("weekday", "levels"):
            forecasts[name + "_half"] = mix(forecasts["history"], forecasts[name])
        forecasts["rank_choice"] = mixture(forecasts["history"], forecasts[method], weight)
        reward = budget.reductions(obs)
        for name, forecast in forecasts.items():
            logs.setdefault(name, []).append(evaluate(forecast, obs) | joint(forecast, reward))
    results = {
        name: {key: np.concatenate([row[key] for row in records]) for key in records[0]}
        for name, records in logs.items()
    }
    summary = summarize(meta, results)
    check = compare_archive(summary)
    check.to_csv(OUT / "selected_dependence_check.csv", index=False)
    summary.to_csv(OUT / "selected_dependence.csv", index=False)
    with NamedTemporaryFile(dir=LOCAL / "nhs", delete=False) as tmp:
        np.savez(tmp, **results["rank_choice"])
    Path(tmp.name).replace(LOCAL / "nhs/rank_choice.npz")
    print(summary.pivot(index="method", columns="metric", values="mean").round(6).to_string())
    print(summary.query('method=="rank_choice"').round(6).to_string(index=False))
    print("Maximum absolute differences from the archive", check.iloc[:, 2:].max().to_dict())


if __name__ == "__main__":
    selection.configure()
    test(*choose())
