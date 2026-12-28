"""Reconstruct the original trajectory comparisons for the joint budget decision."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from data import LOCAL, ROOT, load

sys.path.insert(0, str(ROOT.parent / "icml_trajectories"))
from trajectory_metrics import ranks  # noqa: E402


def _load_clinical():
    # The archived clinical helpers import their own module named score.
    # Restore the forecasting evaluation module and search path after loading them.
    path = sys.path.copy()
    scoring = sys.modules.pop("score", None)
    try:
        import nhs_source

        return nhs_source
    finally:
        sys.path[:] = path
        sys.modules.pop("score", None)
        if scoring is not None:
            sys.modules["score"] = scoring


def _clinical_sample():
    from sample import choose

    clinical = _load_clinical()
    date, valid, y = clinical.date, clinical.valid, clinical.y
    _, _, sub = clinical.panel()
    selected = choose(sub)
    test = pd.read_csv(LOCAL / "nhs/test/index.csv")
    sites = selected.j.to_numpy()
    days = selected.slotday.to_numpy()
    np.testing.assert_array_equal(sites, np.repeat(np.arange(77), 20))
    idx = pd.MultiIndex.from_frame(test[["j", "day"]]).get_indexer(
        pd.MultiIndex.from_arrays([sites, days])
    )
    assert (idx >= 0).all() and len(np.unique(idx)) == len(idx)
    before = date < "2025-06-01"
    means = np.array([y[valid[:, j] & before, j].mean() for j in range(77)])
    scale = means[sites]
    target = y[days + date.get_loc("2025-06-01"), sites]
    np.testing.assert_allclose(load("nhs", "test", "y")[idx], target / scale[:, None])
    return idx, scale


def path_inputs(domain, root):
    """Return original test row positions and both PathFM alternatives in that order."""
    if domain == "nhs":
        idx, scale = _clinical_sample()
        folder = Path(root) / "samples"
    else:
        from public_inference import choose_public
        from public_score import historical_scale

        frame = choose_public(domain)
        idx = frame.index.to_numpy()
        scale = historical_scale(domain, frame, load(domain, "test", "y")[idx])
        folder = Path(root) / domain
    raw = np.concatenate(
        [np.load(folder / f"batch{k:04d}.npy") for k in range(0, len(idx), 20)]
    ).astype(float)
    assert raw.shape == (len(idx), 28, 48) and np.isfinite(raw).all()
    assert (scale > 0).all()
    # Transfer the ranks before clipping negative draws, as in the trajectory comparison.
    margins = np.sort(load(domain, "test", "daily")[idx], axis=1)
    transfer = np.take_along_axis(margins, ranks(raw).transpose(0, 2, 1), axis=1)
    np.testing.assert_array_equal(np.sort(transfer, axis=1), margins)
    return idx, {"pathfm": np.maximum(raw, 0) / scale[:, None, None], "pathfm_ranks": transfer}


def clinical_alternatives():
    """Restore day-type, Gaussian and independent ranks for each clinical test case."""
    from scipy.special import ndtri
    from score_paths import matched_donors

    clinical = _load_clinical()
    assemble = clinical.assemble
    test = pd.read_csv(LOCAL / "nhs/test/index.csv")
    daily = load("nhs", "test", "daily")
    assert daily.shape == (len(test), 28, 48)
    result = {key: np.empty(daily.shape) for key in ("weekday", "gaussian", "independent")}
    assigned = np.zeros(len(test), dtype=bool)
    for frame, q, order, *_ in clinical.cases(False):
        j = int(frame.j.iloc[0])
        idx = np.flatnonzero(test.j == j)
        np.testing.assert_array_equal(test.day.to_numpy()[idx], frame.day.to_numpy())
        np.testing.assert_array_equal(daily[idx], assemble(q, order))
        assert not assigned[idx].any()
        assigned[idx] = True
        rng = np.random.default_rng(413 + j)
        z = ndtri(clinical.GRID)[order] @ rng.normal(size=(len(q), 28, 28))
        flat = np.broadcast_to(np.arange(28), order.shape)
        margins = np.sort(daily[idx], axis=1)
        for key, rank in (
            ("weekday", ranks(matched_donors(frame, j))),
            ("gaussian", z.argsort(-1).argsort(-1)),
            ("independent", rng.permuted(flat, axis=-1)),
        ):
            arr = assemble(q, rank)
            np.testing.assert_array_equal(np.sort(arr, axis=1), margins)
            result[key][idx] = arr
    assert assigned.all()
    return result
