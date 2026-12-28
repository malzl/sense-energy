"""Differences in rolling scores by pre-existing site characteristics, matched by issue."""

import time

import numpy as np
import pandas as pd
from features import prepare_inputs
from grid import DEST, END, SCHEDULE, load
from stream import RAM
from summarise import average, comparator, publish, read
from verify import L


def weekly(x):
    return np.concatenate([x[:, :, :, :5].sum(3, keepdims=True), x[:, :, :, 5:L]], axis=3)


def group(name, a):
    base = RAM / "scores"
    ids, s = read(base / name)
    if not len(ids):
        return None
    ref = comparator(name)
    jds, v = read(base / ref)
    if v is None:
        return None
    common, ii, jj = np.intersect1d(ids, jds, return_indices=True)
    if not len(common):
        return None
    new, old = weekly(s[ii]), weekly(v[jj])
    assert np.array_equal(new[..., 0], old[..., 0])
    x = np.concatenate([new[..., :6], old[..., 1:2]], axis=-1).astype("d")
    groups = dict(
        service=a["service"],
        area=pd.qcut(a["area"], 3, labels=False),
        chp=a["chp"],
        profile=a["cluster"],
        region=a["region"],
        all=np.zeros(len(a["scale"]), int),
    )
    # Resample dates synchronously. Bootstrap means first within each site.
    block = (common - common.min()) // 672
    n = 1 + block.max()
    z = np.zeros((n, *x.shape[1:4], 3), "d")
    np.add.at(z, block, x[..., [0, 1, 6]])
    w = np.random.default_rng(20261221).exponential(size=(3999, n))
    overall = x.sum(axis=0)
    site = average(overall)
    rows = []
    for c, step in enumerate(SCHEDULE):
        rep = (w @ z[:, :, c].reshape(n, -1)).reshape(3999, len(a["scale"]), 7, 3)
        reps = average(rep)
        for k, levels in groups.items():
            for value in np.unique(levels[np.isfinite(levels)]):
                mask = levels == value
                if mask.sum() < 3:
                    continue
                count = (z[:, mask, c, :, 0].sum(1) > 0).sum(0)
                den = (overall[mask, c, :, 0] > 0).sum(0)
                m = np.nansum(site[mask, c], 0) / np.maximum(1, den[:, None])
                avg = np.nansum(reps[:, mask], 1) / np.maximum(1, den[None, :, None])
                draws = np.stack([avg[..., 0], avg[..., 0] - avg[..., 1]], axis=-1)
                bounds = np.quantile(draws, [0.025, 0.975], axis=0)
                bounds[:, count < 8, :] = np.nan
                for d in range(7):
                    if den[d] < 3:
                        continue
                    rows.append(
                        dict(
                            model=name,
                            reference=ref,
                            refresh_minutes=30 * step,
                            elapsed_day=d + 1,
                            paired_baskets=len(common),
                            group=k,
                            band=int(value),
                            sites=den[d],
                            crps_pct=m[d, 0] * 100,
                            lo95=bounds[0, d, 0] * 100,
                            hi95=bounds[1, d, 0] * 100,
                            delta_pct=(m[d, 0] - m[d, -1]) * 100,
                            delta_lo95=bounds[0, d, 1] * 100,
                            delta_hi95=bounds[1, d, 1] * 100,
                            mae_pct=m[d, 1] * 100,
                            bias_pct=m[d, 2] * 100,
                            coverage80=m[d, 3] * 100,
                            width80_pct=m[d, 4] * 100,
                        )
                    )
    return pd.DataFrame(rows)


def run():
    a = prepare_inputs(load("main"))
    dest = DEST / "groups"
    dest.mkdir(exist_ok=True)
    keys = [
        "calendar",
        "type",
        "estate",
        "control",
        "solar",
        "ifs",
        "combined",
        "full",
        "krige",
        "outside",
        "placebo",
        "outsidewx",
        "precip",
        "air",
        "beds",
        "traffic",
        "pollen",
        "weather",
        "strict_trust_0_control",
        "strict_site_0_control",
        "rotate_temperature",
        "rotate_solar",
        "rotate_trust",
        "rotate_cluster",
        "rotate_all",
        "full_temperature",
        "full_solar",
    ]
    seen = {}
    while True:
        t = time.time()
        for key in keys:
            try:
                counts = [
                    len(list((RAM / "scores" / k).glob("*.npz"))) for k in (key, comparator(key))
                ]
                if min(counts) < 1 or seen.get(key) == counts:
                    continue
                df = group(key, a)
                if df is not None:
                    publish(df, dest / (key + ".csv"))
                    print(key, counts, flush=True)
                    seen[key] = counts
            except Exception:
                import traceback

                print("FAILED", key, traceback.format_exc(), flush=True)
        if t > END + 180:
            break
        time.sleep(max(5, min(1800, END + 200 - time.time())))


if __name__ == "__main__":
    run()
