"""Case construction. No daily arrays or fitted weights are released in the review bundle."""

from pathlib import Path

import numpy as np
import pandas as pd
from features import features
from peak_spans import soft_targets

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"
OUT = ROOT / "summaries"
for d in (LOCAL, OUT):
    d.mkdir(exist_ok=True)
TAU = np.array([0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95])


def clinical(early):
    from nhs_source import assemble, cases, r

    for m, q, order, obs, old, _scale, _hist in cases(early):
        daily = assemble(q, order)
        levels = assemble(q, old.transpose(0, 2, 1).argsort(-1, kind="stable").argsort(-1))
        m["cluster"] = pd.factorize(r.trust)[0][m.j.to_numpy()]
        yield m, obs, old, daily, levels, q


def prepare(domain, source, train):
    split = "train" if train else "test"
    folder = LOCAL / domain / split
    folder.mkdir(exist_ok=True, parents=True)
    records = {k: [] for k in ["x", "y", "label", "daily", "alt", "meta"]}
    for m, obs, old, daily, alt, q in source:
        assert np.isfinite(obs).all() and (obs >= 0).all()
        xa = features(q, old, daily, m)
        assert np.isfinite(xa).all()
        records["x"].append(xa)
        records["y"].append(obs)
        records["label"].append(soft_targets(obs))
        records["meta"].append(m)
        if not train:
            records["daily"].append(daily)
            records["alt"].append(alt)
    m = pd.concat(records.pop("meta"), ignore_index=True)
    assert not m.duplicated(["j", "day"]).any()
    m.to_csv(folder / "index.csv", index=False)
    for k, data in records.items():
        if data:
            np.save(folder / (k + ".npy"), np.concatenate(data))
    print(domain, split, len(m), m.j.nunique(), m.day.nunique(), m.cluster.nunique(), flush=True)


def load(domain, part, key):
    return np.load(LOCAL / domain / part / (key + ".npy"), mmap_mode="c")


if __name__ == "__main__":
    for early in [True, False]:
        prepare("nhs", clinical(early), early)
