"""Combine the aggregate summaries. Do not retain case forecasts or identifiers."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TASKS = (
    "nhs",
    "electricity",
    "redset",
    "fev_entsoe_15T",
    "fev_redset_15T",
    "fev_redset_1H",
    "fev_solar_with_weather_15T",
    "fev_solar_with_weather_1H",
)


def read(kind):
    frames = []
    for task in TASKS:
        frame = pd.read_csv(HERE / (task + "_" + kind + ".csv"))
        assert set(frame["task"]) == {task}
        assert not frame.duplicated(["ref", "method", "metric"]).any()
        assert np.isfinite(frame[["diff", "mean", "ref_mean", "low", "high"]].to_numpy()).all()
        assert np.isfinite(frame["skill"]).sum() == (frame.ref_mean > 0).sum()
        assert (frame[["mean", "ref_mean"]].to_numpy() >= -1.0e-10).all()
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main():
    dep = read("dependence")
    probe = read("probes")
    obj = read("objectives")
    classical = read("classical")
    x = dep.query('ref=="history" and method=="adaptive" and metric in ("peak","total","ramp")')
    for check in (probe, obj, classical):
        z = check.query(
            'ref=="history" and method=="adaptive" and metric in ("peak","total","ramp")'
        )
        np.testing.assert_allclose(
            x[["mean", "ref_mean", "low", "high"]],
            z[["mean", "ref_mean", "low", "high"]],
            atol=1.0e-9,
            rtol=0.0,
        )
    a = dep.query(
        'ref=="history" and method in ("adaptive","equal","rank_net","affine_net","pool","rank_cal","empirical_site")'
    )
    b = probe.query(
        'ref=="history" and ((method=="adaptive" and metric not in ("peak","total","ramp")) or method=="leave_one_out")'
    )
    c = obj.query(
        'ref=="history" and (method in ("energy_fit","combined","individually_fitted","variogram_fit","energy_variogram_fit") or (method=="adaptive" and metric in ("variogram","energy_variogram_mean")))'
    )
    d = classical.query(
        'ref=="history" and method in ("expert","analogue","gaussian_fit","overall")'
    )
    df = pd.concat([a, b, c, d], ignore_index=True)
    assert not df.duplicated(["task", "method", "metric"]).any()
    assert len(
        obj.query('method=="adaptive" and ref=="energy_variogram_fit" and metric=="variogram"')
    ) == len(TASKS)
    rolled = []
    for task in TASKS[:3]:
        z = pd.read_csv(HERE / (task + "_round28.csv"))
        rolled.append(z.query('ref=="history" and method in ("adaptive28","pool28")'))
    df = pd.concat([df, *rolled], ignore_index=True)
    df.to_csv(HERE / "overview.csv", index=False)
    direct = pd.concat(
        [
            dep.query(
                'method=="adaptive" and ref in ("history","pool","rank_cal","empirical_site","rank_net","affine_net","equal")'
            ),
            classical.query(
                'method=="adaptive" and ref in ("expert","overall","analogue","gaussian_fit")'
            ),
            obj.query(
                'method=="adaptive" and ref in ("energy_fit","variogram_fit","energy_variogram_fit")'
            ),
            obj.query(
                'method=="adaptive" and ref=="history" and metric not in ("scaled_mean","peak","total","ramp")'
            ),
            probe.query(
                'method=="adaptive" and ref=="pool" and metric not in ("peak","total","ramp")'
            ),
        ],
        ignore_index=True,
    )
    assert not direct.duplicated(["task", "method", "ref", "metric"]).any()
    direct.to_csv(HERE / "adaptive_vs_controls.csv", index=False)
    print(
        df.query('metric=="scaled_mean"')
        .pivot(index="task", columns="method", values="skill")
        .round(3)
        .to_string()
    )
    print(
        df.query('metric=="energy"')
        .pivot(index="task", columns="method", values="skill")
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
