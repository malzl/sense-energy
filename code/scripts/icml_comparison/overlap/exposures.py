"""Count actual readings, issue origins and temporal overlap for the fitted crop streams."""

import os

import numpy as np
import pandas as pd
from sampling import DOSES, OUT, SEEDS, SOURCES, C, H, blocks, read


def coverage(first, width):
    # Number of windows covering each half-hour, given counts at the left endpoint.
    assert not first[:, -width + 1 :].any()
    z = first.cumsum(axis=1, dtype=np.int32)
    z[:, width:] -= z[:, :-width].copy()
    return z


def summary(d, source):
    site = d["j"]
    day = d["day"] * 48
    gap = day - d["origin"]
    assert np.all(gap == 15)
    ix = day[:, None] + np.arange(48)
    weights = 1 / np.bincount(site)[site]
    rows = []
    for seed in SEEDS:
        streams = {(f, p): list(blocks(d, f, p, seed)) for f in [0, 1] for p in [0, 1]}
        for f in [0, 1]:
            for (s, a), (t, b) in zip(streams[f, 0], streams[f, 1], strict=True):
                np.testing.assert_array_equal(s, t)
                assert a.max() + H <= d["origin"].min() and b.max() + H <= d["x"].shape[1]
                assert np.all(d["fold"][s] == f)
        for dose in DOSES:
            # Merge the two contemporary fits. Each series occurs in exactly one.
            starts = np.zeros(d["x"].shape, np.int32)
            n = []
            for f in [0, 1]:
                n.append(sum(len(a) for _, a in streams[f, 1][:dose]))
                for s, a in streams[f, 1][:dose]:
                    np.add.at(starts, (s, a), 1)
            assert n[0] == n[1]
            dense = coverage(starts, H)
            ctx_starts = np.roll(starts, -C, axis=1)
            context = coverage(ctx_starts, C)
            count = dense[site[:, None], ix]
            inputs = context[site[:, None], ix]
            exact = starts[site, d["origin"]]
            all_in_one = starts[site[:, None], day[:, None] + np.arange(48 - H, 1)]
            own = np.stack(
                [
                    count.mean(1),
                    (count > 0).mean(1),
                    count.any(1),
                    np.all(count > 0, 1),
                    np.any(all_in_one > 0, 1),
                    exact,
                    exact > 0,
                    (inputs > 0).mean(1),
                    ((count == 0) & (inputs > 0)).mean(1),
                ],
                axis=1,
            )
            assert np.all((exact > 0) <= np.all(count > 0, axis=1))
            same = np.zeros_like(count)
            for i in np.unique(site):
                other = np.flatnonzero((d["g"] == d["g"][i]) & (d["fold"] != d["fold"][i]))
                if len(other):
                    same[site == i] = dense[other].sum(0)[ix[site == i]]
            mask = d["sib"][site]
            metrics = [
                "target_presentations",
                "target_fraction",
                "any_target",
                "all_targets",
                "one_crop_covers_day",
                "same_issue_presentations",
                "same_issue_fraction",
                "context_fraction",
                "context_only_fraction",
            ]
            record = dict(
                source=source,
                seed=seed,
                dose=dose,
                n_crops_per_fit=n[0],
                cases=len(site),
                series=len(np.unique(site)),
                groups=len(np.unique(d["g"])),
                dates=len(np.unique(day)),
                siblings=d["sib"].sum(),
                sibling_cases=mask.sum(),
            )
            record.update(dict(zip(metrics, np.average(own, 0, weights=weights), strict=True)))
            if np.any(mask):
                record["sibling_fraction"] = np.average(
                    (same[mask] > 0).mean(1), weights=weights[mask]
                )
                record["sibling_any_day"] = np.average(same[mask].any(1), weights=weights[mask])
            rows.append(record)
    return rows


if __name__ == "__main__":
    os.umask(0o077)
    data = pd.DataFrame([row for source in SOURCES for row in summary(read(source), source)])
    data.to_csv(OUT / "exposures.csv", index=False)
    print(data.groupby(["source", "dose"]).mean().drop(columns="seed").round(5).to_string())
