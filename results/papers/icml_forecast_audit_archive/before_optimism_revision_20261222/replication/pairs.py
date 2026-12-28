"""Pair complete histories from the same public series in chronological order."""

import numpy as np
from sampling import read


def pair(source):
    if source == "noaa":
        from noaa import load

        x, _ = load()
        days = np.arange(15, 364)
        history = x[days[:, None] * 24 + np.arange(-351, 48)]
        valid = np.isfinite(history).all(1)
        rows = []
        for j in range(x.shape[1]):
            last = -1
            for k in np.flatnonzero(valid[28:, j] & valid[:-28, j]):
                if days[k] >= last:
                    rows.append((j, k))
                    last = days[k] + 45
        j, k = np.asarray(rows).T
        index = k[:, None] + np.array([0, 28])
        a = history[index, :, j[:, None]]
        assert a.shape == (len(k), 2, 399) and np.isfinite(a).all()
        return a.astype("f"), np.full(len(k), 100.0), j, j, days[index]
    d = read(source)
    site, day = d["j"], d["day"]
    raw = d["x"][site[:, None], d["origin"][:, None] + np.arange(-336, 63)]
    valid = np.isfinite(raw).all(1)
    pairs = []
    for j in np.unique(site):
        z = np.flatnonzero((site == j) & valid)
        end = -1
        for k in z:
            if day[k] < end:
                continue
            other = z[day[z] == day[k] + 14]
            if len(other):
                pairs.append((k, other[0]))
                end = day[k] + 23
    ix = np.asarray(pairs)
    assert np.unique(ix).size == ix.size and (site[ix[:, 0]] == site[ix[:, 1]]).all()
    assert np.all(np.diff(day[ix], axis=1) == 14)
    j = site[ix[:, 0]]
    assert min(np.diff(day[ix[j == k]].ravel()).min() for k in np.unique(j)) >= 9
    return raw[ix, :, :] if raw.ndim == 3 else raw[ix], d["scale"][j], j, d["g"][j], day[ix]
