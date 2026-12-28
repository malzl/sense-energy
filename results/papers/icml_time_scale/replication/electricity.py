"""Reproduce the two electricity tables from weekly mean scores."""

from collections import defaultdict
import csv
from pathlib import Path

import numpy as np


def main():
    weeks = defaultdict(dict)
    keys = ("Direct", "Repeated2", "Repeated3", "Repeated4", "Original")
    counts = {}
    with Path(__file__).with_name("electricity_weeks.csv").open() as source:
        for record in csv.DictReader(source):
            name = record["source"], record["model"]
            week, method = int(record["issue"]), record["procedure"]
            assert (week, method) not in weeks[name]
            weeks[name][week, method] = float(record["score"])
            assert counts.setdefault(name, int(record["series"])) == int(record["series"])
    assert len(weeks) == 10
    total = 0
    print("All changes use Direct as denominator. Positive values indicate lower CRPS.")
    for name, a in sorted(weeks.items()):
        n = len(a) // len(keys)
        assert n in (10, 20)
        total += n * counts[name]
        x = np.array([[a[t, k] for k in keys] for t in range(n)])
        direct, _, repeated, _, original = x.mean(axis=0)
        step = 100 * (direct - repeated) / direct
        detail = 100 * (repeated - original) / direct
        reduction = 100 * (1 - x.mean(axis=0) / direct)
        assert np.isclose(step + detail, reduction[-1])
        w = np.random.default_rng(10863).exponential(size=(9999, n // 2)).repeat(2, axis=1)
        draws = w @ x
        low, high = np.percentile(100 * (1 - draws[:, 2] / draws[:, 0]), [2.5, 97.5])
        pick = x[: n // 2, :4].mean(0).argmin()
        later = x[n // 2 :].mean(0)
        last = 100 * (1 - later[pick] / later[0])
        print(
            *name,
            f"step {step:.2f} [{low:.2f}, {high:.2f}], detail {detail:.2f}, "
            f"total {reduction[-1]:.2f}, factors 2 and 4 {reduction[1]:.2f}, "
            f"{reduction[3]:.2f}, earlier choice {keys[pick]}, later gain {last:.2f}",
        )
    assert total == 2 * 570


if __name__ == "__main__":
    main()
