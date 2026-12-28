"""Measure the added value of EMOS on temperature at fixed load model and output method."""

import numpy as np
import pandas as pd
from recalibrate import FIELDS, PUBLIC, ROOT, SITE, TYPES
from recalibration_report import WEIGHT, bounds, estimates


def read(key, slots):
    combined = {}
    for folder in (ROOT, ROOT / "learned"):
        paths = [folder / f"{key}_{u:02d}.npz" for u in slots]
        if all(p.is_file() for p in paths):
            scores = 0
            for offset, path in zip(slots, paths, strict=True):
                with np.load(path) as f:
                    assert f["offset"] == offset
                    methods = tuple(f["methods"])
                    scores = scores + f["blocks"]
            for j, label in enumerate(methods):
                combined[label] = scores[j].sum(2)
    return combined


def main():
    rows = []
    for path in sorted(ROOT.glob("emos_*_00.npz")):
        name = path.stem[:-3]
        key = name.removeprefix("emos_")
        for minutes, slots in [(1440, [0]), (720, [0, 24]), (360, [0, 12, 24, 36])]:
            if not (SITE / f"{key}_{minutes}.npz").is_file():
                continue
            new = read(name, slots)
            if not new:
                continue
            old = read(key, slots)
            if not old:
                continue
            assert set(TYPES) <= set(old) and set(TYPES) <= set(new)
            for method in new:
                if method not in old:
                    continue
                for baseline in dict.fromkeys((method, "original")):
                    treated, control = new[method], old[baseline]
                    np.testing.assert_array_equal(treated[..., 0], control[..., 0])
                    use = ["crps", "mae", "coverage80", "width80", "twcrps95", "brier95"]
                    columns = [FIELDS.index(k) for k in use]
                    delta = (treated[..., 1:] - control[..., 1:]) * WEIGHT
                    sites, draws = estimates(control[..., 0], delta[:, :, columns])
                    row = dict(
                        key=key,
                        refresh_h=minutes // 60,
                        method_with_emos=method,
                        method_original_inputs=baseline,
                        forecasts=int(control[..., 0].sum()),
                        sites=len(sites),
                        lower_crps_sites=int((sites[:, 0] < 0).sum()),
                    )
                    for j, metric in enumerate(use):
                        row["delta_" + metric] = sites[:, j].mean()
                        bounds(row, "delta_" + metric, draws[:, j])
                    rows.append(row)
    if rows:
        path = PUBLIC / "input_contrasts.csv"
        pd.DataFrame(rows).to_csv(path.with_suffix(".tmp"), index=False, float_format="%.9g")
        path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    main()
