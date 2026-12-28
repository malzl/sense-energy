"""Independent arithmetic and design checks on the refit experiments."""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from refit_study import PASSES, plan, spec, verify
from refit_scores import pooled

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "tables"


def test_prediction_bytes_and_design():
    verify(ROOT)
    assert (
        hashlib.sha256((ROOT / "history_prediction.json").read_bytes()).hexdigest()
        == "fafdc78c95737cd9958e6d361a35951e2612e21ce856981ca72a87f6c65c13e5"
    )
    rows = list(plan("history"))
    assert len(rows) == 10
    folds = []
    for i in range(5):
        a, b = [spec("uci", *arg) for arg in rows if arg[3] == i]
        assert a.register == b.register and a.filename != b.filename
        np.testing.assert_array_equal(a.holdout, b.holdout)
        folds.extend(a.holdout)
    np.testing.assert_array_equal(sorted(folds), np.arange(1200))
    assert len(set(spec("uci", *arg).register for arg in plan("seeds"))) == 4
    for k in (1, 2, 3):
        folds = np.concatenate([spec("uci", *arg).holdout for arg in plan("repeat") if arg[1] == k])
        np.testing.assert_array_equal(np.sort(folds), np.arange(1200))


def test_pooled_status_is_within_date():
    base = dict(
        day=np.arange(10).reshape(5, 2), group=np.arange(5), site=np.arange(5), bit=np.zeros(5)
    )
    fits = []
    baseline = np.arange(20).reshape(5, 2, 2)
    for k in range(5):
        fit = dict(base, train=np.arange(5) != k, cr_16=baseline + k)
        fits.append(fit)
    a = pooled(base, fits, 16)
    withheld = baseline + np.arange(5)[:, None, None]
    reused = baseline + (10 - np.arange(5)[:, None, None]) / 4
    np.testing.assert_allclose(a[:, :2], reused.reshape(-1, 2))
    np.testing.assert_allclose(a[:, 2:], withheld.reshape(-1, 2))


def test_forecast_on_record():
    pred = json.loads((ROOT / "history_prediction.json").read_text())["predictions"]
    z = pd.read_csv(DATA / "study_history.csv")
    assert len(z) == 20 and set(z.epoch) == set(PASSES)
    for src in ("sense", "uci"):
        for t in PASSES:
            record = pred[src][str(t)]
            aa, ab, ba, bb = record["cells"]
            v50 = 100 * (1 - (ab + bb) / (aa + ba))
            v70 = 100 * (1 - (7 * ab + 3 * bb) / (7 * aa + 3 * ba))
            p = v50 - v70
            np.testing.assert_allclose(
                [record["V50"], record["V70"], record["P70"]], [v50, v70, p], atol=1.0e-10
            )
            both = z[(z.data == src) & (z.epoch == t)].set_index("share")
            b, r = both.loc[50], both.loc[70]
            np.testing.assert_allclose([r.aa, r.ab, r.ba, r.bb], record["cells"])
            np.testing.assert_allclose(
                [r.recorded, r["shift"], r.predicted, r.distortion, r.change, r.recorded_error],
                [p, p, v70, r.withheld - r.reused, r.distortion - b.distortion, r.distortion - p],
                atol=1.0e-10,
            )


def test_repeated_fits():
    z = pd.read_csv(DATA / "study_seeds.csv")
    assert (
        len(z) == 350
        and len(z.drop_duplicates(["data", "condition", "rep", "epoch", "share"])) == 350
    )
    s = z.share / 100
    v = 100 * (1 - (s * z.ab + (1 - s) * z.bb) / (s * z.aa + (1 - s) * z.ba))
    np.testing.assert_allclose(v, z.predicted, atol=1.0e-10)
    np.testing.assert_allclose(z.g, (z.ab + z.ba - z.aa - z.bb) / 2, atol=1.0e-10)
    np.testing.assert_allclose(z["shift"], z.balanced - v, atol=1.0e-10)
    a = pd.read_csv(DATA / "mix.csv").sort_values(["data", "epoch", "share"])
    keys = ["g", "shift", "predicted"]
    np.testing.assert_allclose(z[z.rep == 0].sort_values(["data", "epoch", "share"])[keys], a[keys])
    r = pd.read_csv(DATA / "study_repeat.csv")
    assert len(r) == 40 and len(r.drop_duplicates(["data", "rep", "epoch"])) == 40
    np.testing.assert_allclose(r.distortion, r.withheld - r.reused, atol=1.0e-10)
    np.testing.assert_allclose(
        r[r.rep == 0].sort_values(["data", "epoch"]).distortion, a[a.share == 70].distortion
    )


def test_prediction_accuracy_across_training_runs():
    fits = pd.read_csv(DATA / "study_seeds.csv").query("epoch == 16 and share == 70")
    repeats = pd.read_csv(DATA / "study_repeat.csv").query("epoch == 16")
    history = pd.read_csv(DATA / "study_history.csv").query("epoch == 16 and share == 70")
    targets = {"sense": ([9.4, 0.5, 8.0, 2.2], 6.17), "uci": ([10.3, 0.3, 9.2, 2.1], 7.83)}
    for src, (summary, approx) in targets.items():
        p = fits.loc[fits.data == src, "shift"]
        b = repeats.loc[repeats.data == src, "distortion"]
        assert (len(p), len(b)) == (7, 4)
        values = [p.mean(), p.std(ddof=1), b.mean(), b.std(ddof=1)]
        np.testing.assert_allclose(np.round(values, 1), summary)
        assert abs(p.mean() - b.mean()) < b.std(ddof=1)
        h = history.set_index("data").loc[src]
        fixed = 100 * (2 * h.share / 100 - 1) * h.g / ((h.aa + h.ba) / 2)
        np.testing.assert_allclose([fixed, round(fixed, 2)], [h.linear, approx])
        assert abs(fixed - h.distortion) < abs(h.recorded - h.distortion)
    issue = pd.read_csv(DATA / "mix.csv").query("epoch == 16 and share != 50")
    assert len(issue) == 8
    errors = [abs(issue.distortion - pred).mean() for pred in (issue["shift"], issue.linear, 0)]
    np.testing.assert_allclose(np.round(errors, 2), [3.03, 3.97, 12.46])


def test_sense_training_schedules():
    original = pd.read_csv(DATA / "mix.csv").query("epoch == 16 and share == 70 and data == 'sense'")
    schedules = pd.read_csv(DATA / "vary_fold.csv").query("epoch == 16 and data == 'sense'")
    by_input = schedules.set_index("regime")
    fixed = by_input.loc["fixed"]
    assert (fixed.positive_series, fixed.series) == (55, 77)
    estimates = [
        original.distortion.item(),
        by_input.loc["undiluted", "distortion"],
        by_input.loc["variable_alone", "distortion"],
        fixed.distortion,
        fixed.distortion14_lo,
        fixed.distortion14_hi,
    ]
    np.testing.assert_allclose(np.round(estimates, 2), [8.54, 9.39, 2.10, -0.78, -12.73, 4.47])


def test_reused_date_rankings_at_unequal_shares():
    grid = pd.read_csv(DATA / "mix.csv").query("epoch == 16")
    assert set(grid.data) == {"sense", "uci"}
    for _, panel in grid.groupby("data"):
        assert sorted(panel.share) == [10, 30, 50, 70, 90]
        assert panel[["early", "midnight", "g"]].nunique().eq(1).all()
        unequal = panel[panel.share != 50]
        # The denominator of the relative gain is positive. Its sign therefore
        # follows from the absolute gain at fixed scores.
        gain = unequal.early - unequal.midnight - (2 * unequal.share / 100 - 1) * unequal.g
        assert (gain * unequal.reused > 0).all()
        assert (unequal["shift"] * unequal.distortion > 0).all()

def test_forecast_selection_on_the_same_dates():
    """Only the issue time comparison reverses at the shares used in the paper."""
    issue = pd.read_csv(DATA / "mix.csv").query("epoch == 16 and share == 70").set_index("data")
    history = pd.read_csv(DATA / "study_history.csv").query(
        "epoch == 16 and share == 70"
    ).set_index("data")
    assert set(issue.index) == set(history.index) == {"sense", "uci"}
    cols = ["reused", "withheld"]
    np.testing.assert_array_equal(
        issue.loc[["sense", "uci"], cols].round(1), [[-3.9, 4.6], [-7.2, 5.1]]
    )
    assert (history[cols] > 0).all().all()
    omitted_gain = history.withheld - history.reused
    np.testing.assert_array_equal(omitted_gain.loc[["sense", "uci"]].round(1), [7.8, 8.3])
