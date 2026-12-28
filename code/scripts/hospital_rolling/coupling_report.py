"""Paired trial of temperature postprocessing, holding the electricity model fixed."""

import numpy as np
import pandas as pd
from recalibration_report import PUBLIC, bounds, estimates
from weather_coupling import ARCHIVE, ARMS, STATS


def folded(values, ids):
    # values[sites,origins,metrics]
    assert np.isfinite(values).all(-1).sum() == np.isfinite(values).any(-1).sum()
    n = np.zeros((max(ids) + 1, len(values)))
    total = np.zeros((*n.shape, values.shape[-1]))
    np.add.at(n, ids, np.isfinite(values[..., 0].T))
    np.add.at(total, ids, np.nan_to_num(values.transpose(1, 0, 2)))
    return n, total


def main():
    with np.load(ARCHIVE) as f:
        assert tuple(f["arms"]) == ARMS and tuple(f["fields"]) == STATS
        scores, weather, norm, counts = f["scores"], f["weather"], f["norm"], f["counts"]
        b = f["anchors"]
    ids = (b - b[0]) // (14 * 48)
    mask = np.isfinite(scores[:, 0, :, 0, 0])
    np.testing.assert_array_equal(mask.sum(1), counts[:, 3])
    print(
        "Validation profiles per site",
        np.percentile(counts[:, 2], [0, 25, 50, 75, 100]),
        "under 14",
        (counts[:, 2] < 14).sum(),
    )
    rows, contrasts, by_hour = [], [], []
    for label, unit, x, methods in [
        ("temperature", "C", weather.mean(axis=3), ("raw", "emos", "qrf")),
        ("daily_peak", "kW", scores[:, :, :, 0], ARMS),
        ("afternoon", "kWh", scores[:, :, :, 1], ARMS),
    ]:
        names = STATS
        if label != "temperature":
            scale = norm[:, int(label == "afternoon")]
            x = np.concatenate([x, x[..., :1] * 100 / scale[:, None, None, None]], axis=-1)
            names = (*names, "crps_pct")
        for group, keep in [
            ("all", np.ones(len(x), bool)),
            ("at_least_28_validation_days", counts[:, 2] >= 28),
        ]:
            methods_data = {}
            for j, method in enumerate(methods):
                values = x[keep, j]
                np.testing.assert_array_equal(np.isfinite(values[..., 0]), mask[keep])
                n, total = folded(values, ids)
                site, draws = estimates(n, total)
                methods_data[method] = site, draws
                row = dict(
                    group=group,
                    target=label,
                    units=unit,
                    method=method,
                    sites=len(site),
                    site_days=int(n.sum()),
                )
                for i, k in enumerate(names):
                    factor = 100 if k == "coverage80" else 1
                    row[k] = site[:, i].mean() * factor
                    bounds(row, k, draws[:, i] * factor)
                rows.append(row)
                if group == "all" and label == "temperature":
                    for hour in range(24):
                        hh = weather[:, j, :, hour]
                        v, rep = estimates(*folded(hh, ids))
                        entry = dict(
                            hour=hour,
                            method=method,
                            sites=len(v),
                            cases=int(n.sum()),
                            crps=v[:, 0].mean(),
                            coverage80=v[:, 3].mean() * 100,
                        )
                        bounds(entry, "crps", rep[:, 0])
                        by_hour.append(entry)
            pairs = [(k, "raw") for k in methods[1:]]
            if label == "temperature":
                pairs.append(("qrf", "emos"))
            else:
                pairs.extend(
                    [
                        ("emos_simschaake", "emos_ecc"),
                        ("qrf_simschaake", "qrf_ecc"),
                        ("qrf_ecc", "emos_ecc"),
                        ("qrf_simschaake", "emos_simschaake"),
                    ]
                )
            for new, ref in pairs:
                site, draws = methods_data[new]
                raw, rd = methods_data[ref]
                row = dict(
                    group=group,
                    target=label,
                    units=unit,
                    method=new,
                    reference=ref,
                    lower_crps_sites=int((site[:, 0] < raw[:, 0]).sum()),
                    sites=len(site),
                )
                for i, k in enumerate(names):
                    factor = 100 if k == "coverage80" else 1
                    row["delta_" + k] = (site[:, i] - raw[:, i]).mean() * factor
                    bounds(row, "delta_" + k, (draws[:, i] - rd[:, i]) * factor)
                contrasts.append(row)
    for name, data in [
        ("weather_paths", rows),
        ("weather_contrasts", contrasts),
        ("temperature_hourly", by_hour),
    ]:
        pd.DataFrame(data).to_csv(PUBLIC / (name + ".csv"), index=False, float_format="%.10g")
    print(
        pd.DataFrame(rows)
        .query("group=='all'")[["target", "method", "crps", "coverage80", "crps_pct"]]
        .to_string(index=False)
    )
    print(
        pd.DataFrame(contrasts)
        .query("group=='all'")[
            ["target", "method", "reference", "delta_crps", "delta_crps_lo", "delta_crps_hi"]
        ]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
