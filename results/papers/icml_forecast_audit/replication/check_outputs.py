"""Check the panel, assignments and shapes in each public run."""

import numpy as np
from forward import later, ordered
from inputs import DEST, REGISTERS
from pairs import pair

STEPS = (0, 1, 4, 16, 32, 64)
DESIGNS = ("scale", "history", "issue")


def expected():
    for panel in ("uci", "noaa"):
        for design in DESIGNS:
            for model, seed in [("tiny", 342), ("mini", 594)]:
                yield panel, model, seed, design, "_random", STEPS
            yield panel, "tiny", 342, design, "_rotated", STEPS
        yield panel, "tiny", 342, "scale", "", STEPS
    yield "uci", "ttm", 342, "scale", "_random", STEPS
    yield "uci", "tiny", 1132, "scale", "_random_mixed", STEPS[:4]
    for design in ("scale", "issue"):
        for schedule in ("_random_future", "_future_rotated", "_random_future_rotated"):
            yield "uci", "tiny", 718, design, schedule, (0, 4, 16, 64)

    for schedule in ("_future", "_random_future_early", "_random_future_late"):
        yield "uci", "tiny", 718, "issue", schedule, (0, 4, 16, 64)
    for seed in range(840, 845):
        yield "uci", "tiny", seed, "issue", "_random_future_folds_early", (16,)


def check():
    panels = {p: pair(p) for p in ("uci", "noaa")}
    panels["future"] = ordered("uci")
    future = later("uci")
    initial = {}
    held_out = np.zeros(len(panels["future"][0]), dtype=int)
    total = 0
    for panel, model, seed, design, schedule, epochs in expected():
        forward = "future" in schedule
        stem = "future" if forward else "alloc"
        if model == "ttm":
            filename = f"ttm_{panel}_{seed}_{design}{schedule}.npz"
        else:
            filename = f"{stem}_{panel}_{model}_{seed}_{design}{schedule}.npz"
        raw, _, j, group, day = panels["future" if forward else panel]
        n = len(raw)
        train = np.zeros(n, dtype=bool)
        train[np.random.default_rng([seed, 40268]).permutation(n)[: round(0.8 * n)]] = True
        if forward:
            train[:] = True
        is_fold = "_folds_" in schedule
        if is_fold:
            folds = np.array_split(np.random.default_rng(411089).permutation(n), 5)
            train[folds[seed - 840]] = False
        tagged = train.copy()
        if schedule.endswith(("_early", "_late")):
            sub = np.flatnonzero(train)
            common = np.random.default_rng([seed, 59677]).permutation(len(sub))[
                : round(0.8 * len(sub))
            ]
            tagged[sub[common]] = False
            expected_counts = (960, 192) if is_fold else (1200, 240)
            assert (train.sum(), tagged.sum()) == expected_counts
        if model == "ttm":
            with np.load(REGISTERS / f"ttm_register_{panel}_{seed}_{design}.npz") as f:
                bit = f["bit"]
        elif "random" in schedule:
            bit = np.load(REGISTERS / f"register_{panel}_{model}_{seed}_{design}.npy")
        else:
            bit = np.random.default_rng([seed, 81231]).integers(0, 2, n)
        with np.load(DEST / filename) as z:
            fields = {
                "site": j,
                "group": group,
                "day": day,
                "train": train,
                "tagged": tagged,
                "bit": bit,
            }
            # Chronological metadata are written only at epoch zero.
            if forward and 0 in epochs:
                fields.update(
                    zip(
                        ("future_j", "future_scale", "future_group", "future_day"),
                        future[1:],
                        strict=True,
                    )
                )
            for key, reference in fields.items():
                np.testing.assert_array_equal(z[key], reference, err_msg=filename + " " + key)
            # At epoch zero the same pretrained model must give the same
            # scores for each representation, regardless of the schedule.
            if is_fold:
                held_out += ~z["train"]
                assert {k for k in z.files if k.startswith(("cr_", "future_cr_"))} == {
                    "cr_16",
                    "future_cr_16",
                }
            if 0 in epochs:
                for label in ("cr_0", "future_cr_0") if forward else ("cr_0",):
                    key = (panel, model, design, forward, label)
                    baseline = initial.setdefault(key, z[label])
                    np.testing.assert_allclose(
                        z[label], baseline, rtol=0, atol=1e-5, err_msg=filename + " " + label
                    )
            for e in epochs:
                cr = z[f"cr_{e}"]
                assert cr.shape == (n, 2, 2) and np.isfinite(cr).all()
                if model == "ttm":
                    np.testing.assert_array_equal(cr, z[f"ma_{e}"])
                if forward:
                    f = z[f"future_cr_{e}"]
                    assert f.shape == (len(future[1]), 2) and np.isfinite(f).all()
        total += 1
    np.testing.assert_array_equal(held_out, np.ones_like(held_out))
    assert total == 36
    print("Verified", total, "runs and", len(future[1]), "later forecast cases.")


if __name__ == "__main__":
    check()
