"""Week ahead choice among 332 discharge blocks. Write aggregate results only."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joint import recalibrate, reconstruct
from transport import inputs, mapindex, mass, minimum, prepare, ramp, ranks, weighted

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "controls"))
from controls import fixed_schedule, pick, take  # noqa: E402
from kernels import block_reductions  # noqa: E402

HOURS = 168
TWO_HOUR_CHOICES = HOURS - 1
CHOICES = TWO_HOUR_CHOICES + HOURS - 3


def schedule(action):
    four = action >= TWO_HOUR_CHOICES
    return np.where(four, action - TWO_HOUR_CHOICES, action), np.where(four, 4, 2)


def replay(y, action):
    """Directly discharge the selected schedule on the observed week."""
    start, duration = schedule(action)
    lag = np.arange(HOURS) - start[:, None]
    u = ((lag >= 0) & (lag < duration[:, None])) * (0.4 / duration[:, None])
    np.testing.assert_allclose(u.sum(1), 0.4, rtol=0, atol=1e-14)
    return y.max(axis=1) - np.maximum(0.0, y - u).max(axis=1)


def reweight_members(test, target, a, task, folder):
    """Reuse the two marginal calibration targets and verify all reference scores."""
    from reweight import fit, score

    x, y = test["x"], test["y"]
    r = ramp(x)
    w, diag = fit(test["m"], r, target, a)
    assert w.min() >= 0 and np.isfinite(diag).all()
    np.testing.assert_allclose(w.sum(1), 1.0, atol=1e-10, rtol=0)
    assert (diag[:, 1] <= diag[:, 0] + 1e-12).all()
    # The targets and the fitted masses use only model forecasts at the current
    # issue, with rank functions learned on the previous estimation sample.
    # Outcomes enter here only to check replication of the aggregate tables.
    case_mass = mass(test)
    prior = pd.read_csv(folder / f"{task}_fit.csv").iloc[0]
    assert prior.task == task and prior.n == len(y) and prior.members == w.shape[1]
    diagnostic = {
        "initial": case_mass @ diag[:, 0],
        "fit": case_mass @ diag[:, 1],
        "gap": case_mass @ diag[:, 2],
        "max_gap": diag[:, 2].max(),
        "iterations": case_mass @ diag[:, 3],
        "ess": case_mass @ (1 / (w**2).sum(1)),
        "mass_moved": 50 * case_mass @ np.abs(w - 1 / w.shape[1]).sum(1),
    }
    for key, value in diagnostic.items():
        np.testing.assert_allclose(value, prior[key], rtol=0, atol=1e-8)
    scores = score(test["m"], w, test["ymin"], "limit")
    scores.update(score(r, w, ramp(y), "ramp"))
    scores.update(score(x.max(2), w, y.max(1), "peak"))
    hourly = []
    for lo in range(0, len(y), 48):
        sl = slice(lo, lo + 48)
        grid = x[sl].transpose(0, 2, 1)
        n, h, p = grid.shape
        loss = score(grid.reshape(n * h, p), np.repeat(w[sl], h, axis=0), y[sl].ravel(), "hour")
        hourly.append(loss["hour"].reshape(n, h).mean(1))
    scores["hour"] = np.concatenate(hourly)
    saved = pd.read_csv(folder / f"{task}_paired.csv").set_index("measure")
    assert set(scores) == set(saved.index) and (saved.n == len(y)).all()
    assert (saved.task == task).all() and saved.index.is_unique
    delta = max(
        abs((case_mass @ values) - saved.loc[key, "reweight"]) for key, values in scores.items()
    )
    print(
        task, len(scores), "reweighted mean scores checked, maximum difference", delta, flush=True
    )
    assert delta < 1e-8
    return w


def choices(train, test, task, reweight_folder):
    # The same rank map defines the revised capacity and the conventional
    # resampling comparison, which takes whole paths at those ranks.
    idx, target = ranks(test["m"], mapindex(train, test))
    q = np.where(test["m"] <= 0.0, 0.0, target)
    a = recalibrate(train, test, "ramp")
    n = len(q)
    preferences = {k: np.empty((n, CHOICES)) for k in ["native", "joint", "affine", "resample"]}
    if reweight_folder is not None:
        w = reweight_members(test, target, a, task, reweight_folder)
        preferences["reweight"] = np.empty((n, CHOICES))
    maximum_error = {k: 0.0 for k in preferences}
    for lo in range(0, n, 48):
        sl = slice(lo, lo + 48)
        x = test["x"][sl]
        joint, actual_ramp, _ = reconstruct(x, test["m"][sl], q[sl], a[sl])
        # These are precisely the two corrections in joint.joint_batch.
        sc = x * (actual_ramp / np.maximum(ramp(x), 1e-14))[:, :, None]
        affine = np.maximum(0.0, sc + (q[sl] - minimum(sc))[:, :, None])
        resample = np.take_along_axis(x, idx[sl, :, None], axis=1)
        native = block_reductions(x)
        preferences["native"][sl] = native.mean(1)
        if reweight_folder is not None:
            preferences["reweight"][sl] = np.einsum("ij,ijk->ik", w[sl], native)
        for name, paths in [("joint", joint), ("affine", affine), ("resample", resample)]:
            gains = block_reductions(paths)
            preferences[name][sl] = gains.mean(1)
            maximum_error[name] = max(maximum_error[name], np.abs(gains - native).max())
            if name == "joint":
                # Every matched member must agree separately at every start and duration.
                assert maximum_error[name] < 1e-9
            if name == "resample":
                np.testing.assert_array_equal(
                    gains, np.take_along_axis(native, idx[sl, :, None], axis=1)
                )
    actions = {k: pick(v) for k, v in preferences.items()}
    y = test["y"]
    outcomes = block_reductions(y)
    assert outcomes.shape == (n, CHOICES)
    actions["fixed"] = fixed_schedule(train, test)
    actions["oracle"] = pick(outcomes)
    gains = {}
    for method, action in actions.items():
        gains[method] = take(outcomes, action)
        np.testing.assert_allclose(gains[method], replay(y, action), rtol=0, atol=1e-12)
    np.testing.assert_allclose(gains["oracle"], outcomes.max(1), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(actions["native"], actions["joint"])
    return preferences, actions, gains, maximum_error


def analyse(args, task):
    train, test = [inputs(args, task, k) for k in ("train", "test")]
    for part, data in [("train", train), ("test", test)]:
        with np.load((args.contexts or args.paths) / f"{task}_{part}_contexts.npz") as src:
            np.testing.assert_array_equal(src["series"], data["series"])
            np.testing.assert_array_equal(src["block"], data["block"])
        assert data["x"].shape[1:] == (112, HOURS)
        assert data["y"].shape == (len(data["x"]), HOURS) and data["y"].min() >= 0
        prepare(data)
    outcomes, actions, gains, max_error = choices(train, test, task, args.reweight)
    w, paired = mass(test), weighted(test)
    np.testing.assert_allclose(paired.sum(1), 1.0, rtol=0, atol=1e-12)
    oracle = gains["oracle"]
    starts = {m: schedule(a)[0] for m, a in actions.items()}
    durations = {m: schedule(a)[1] for m, a in actions.items()}
    records = []
    comparisons = []

    # The weight of a series is independent of the number of eligible issues.
    # All percentages use the same test weeks and paired multiplier draws.
    def interval(x):
        arr = np.asarray(x, dtype=float)
        value = float(w @ arr)
        lo, hi = np.percentile(paired @ arr, [2.5, 97.5])
        return value, lo, hi

    for name in ("fixed", *outcomes, "oracle"):
        action = actions[name]
        gain = gains[name]
        assert np.all(gain <= oracle + 1e-12)
        changed = action != actions["native"]
        row = dict(
            task=task,
            method=name,
            cases=len(w),
            series=len(np.unique(test["series"])),
            clusters=len(np.unique(test["cluster"])),
            blocks=len(np.unique(test["block"])),
            series_without_fit=len(np.setdiff1d(test["series"], train["series"])),
            n_changed=int(changed.sum()),
        )
        for key, values in {
            "gain": 100 * gain,
            "gap_to_oracle": 100 * (oracle - gain),
            "changed_pct": 100 * changed,
            "start_changed_pct": 100 * (starts[name] != starts["native"]),
            "duration_changed_pct": 100 * (durations[name] != durations["native"]),
            "four_hour_pct": 100 * (durations[name] == 4),
            "positive_gain_pct": 100 * (gain > 1e-12),
        }.items():
            row[key], row[key + "_low"], row[key + "_high"] = interval(values)
        row["share_of_oracle_pct"] = 100 * (w @ gain) / (w @ oracle)
        if name in outcomes:
            row["forecast_gain"] = 100 * (w @ take(outcomes[name], action))
            # Departure in expected gains includes all candidate schedules.
            diff = np.abs(outcomes[name] - outcomes["native"])
            row["max_mean_gain_change"] = 100 * diff.max()
            if name in {"native", "joint"}:
                row["max_matched_gain_change"] = 100 * max_error[name]
        records.append(row)
    contrasts = [
        ("native", "fixed"),
        ("joint", "fixed"),
        ("joint", "native"),
        ("affine", "native"),
        ("resample", "native"),
        ("joint", "affine"),
        ("joint", "resample"),
        ("affine", "resample"),
    ]
    if args.reweight is not None:
        contrasts.extend([("reweight", "native"), ("joint", "reweight")])
    for name, reference in contrasts:
        diff = 100 * (gains[name] - gains[reference])
        changed = actions[name] != actions[reference]
        row = dict(task=task, method=name, reference=reference, n_changed=int(changed.sum()))
        for key, values in {
            "gain_diff": diff,
            "changed_pct": 100 * changed,
            "win_pct": 100 * (diff > 1e-10),
            "loss_pct": 100 * (diff < -1e-10),
            "absolute_diff": np.abs(diff),
        }.items():
            row[key], row[key + "_low"], row[key + "_high"] = interval(values)
        comparisons.append(row)
    folder = args.output
    folder.mkdir(exist_ok=True, parents=True)
    stats = pd.DataFrame(records)
    pairs = pd.DataFrame(comparisons)
    stats.to_csv(folder / f"{task}_decisions.csv", index=False)
    pairs.to_csv(folder / f"{task}_paired.csv", index=False)
    print(
        stats[["task", "method", "cases", "gain", "changed_pct", "share_of_oracle_pct"]].to_string(
            index=False
        ),
        flush=True,
    )
    print(
        pairs[["method", "reference", "gain_diff", "gain_diff_low", "gain_diff_high"]].to_string(
            index=False
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--contexts", type=Path)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reweight",
        type=Path,
        help="directory with fitted mass diagnostics and reference mean scores from reweight.py",
    )
    parser.add_argument("task", choices=["sites", "ontario", "brazil"])
    args = parser.parse_args()
    args.model, args.n = "pathfm", 112
    if not __debug__:
        raise RuntimeError("Enable assertions for the member and schedule checks")
    analyse(args, args.task)


if __name__ == "__main__":
    main()
