"""Rebuild both public panels. Check the arrays used for the reported runs."""

import hashlib
import json
from pathlib import Path

import numpy as np
from forward import later, ordered
from pairs import pair
from sampling import read


def digest(a):
    x = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str((x.shape, x.dtype.str)).encode("ascii"))
    h.update(x.view(np.uint8))
    return h.hexdigest()


def fingerprints():
    found = {}
    for source, inputs, seeds in [
        ("uci", pair("uci"), [342, 594, 1132]),
        ("noaa", pair("noaa"), [342, 594]),
        ("forward", ordered("uci"), [718]),
    ]:
        n = len(inputs[0])
        assert inputs[0].shape == (n, 2, 399) and np.isfinite(inputs[0]).all()
        sep = 28 if source == "noaa" else 14
        assert np.all(np.diff(inputs[-1], axis=1) == sep)
        assert np.all(inputs[1] > 0)
        for label, a in zip(
            ("window", "normalisation", "unit", "group", "day"), inputs, strict=True
        ):
            found[source + "_" + label] = digest(a)
        for seed in seeds:
            mask = np.zeros(n, dtype=bool)
            mask[np.random.default_rng([seed, 40268]).permutation(n)[: round(0.8 * n)]] = True
            if source == "forward":
                mask[:] = True
            found[source + "_train_" + str(seed)] = digest(mask)
    for label, a in zip(
        ("window", "unit", "normalisation", "group", "day"), later("uci"), strict=True
    ):
        found["later_" + label] = digest(a)
    store = read("uci")
    bank = store["x"][:, : store["ends"][0] - 336]
    bad = np.pad((~np.isfinite(bank)).cumsum(1), ((0, 0), (1, 0)))
    js, offs = np.where(bad[:, 399:] == bad[:, :-399])
    found["background_bank"] = digest(bank)
    found["background_series"] = digest(js)
    found["background_offset"] = digest(offs)
    return found


if __name__ == "__main__":
    expected = json.loads(Path(__file__).with_name("input_checks.json").read_text())
    actual = fingerprints()
    failed = [
        k for k in sorted(actual.keys() | expected.keys()) if actual.get(k) != expected.get(k)
    ]
    if failed:
        raise ValueError(f"Different panel inputs for {failed}")
    print("Verified", len(actual), "input checks, including pair order, dates, scales and masks.")
