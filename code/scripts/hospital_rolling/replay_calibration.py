"""Reconstruct every level of an issued demand forecast on the local host."""

import numpy as np
from conditional_calibration import NAMES, learned_maps
from grid import load
from recalibrate import PRIOR, RAM, ROOT, TYPES, VISITS, WINDOW, Replay, fit, forecast, transform


def restore(key, offset, i, method):
    """Result is (probabilities, kWh quantiles) in original site and lead order."""
    name = key.removeprefix("emos_")
    panel = "visit" if name in VISITS else "main"
    a = load(panel)
    with np.load(ROOT / f"{key}_{offset:02d}.npz") as f:
        np.testing.assert_array_equal(a["split"], f["split"])
        np.testing.assert_array_equal(a["anchors"], f["anchors"])
        assert int(f["offset"]) == offset and f["window"] == WINDOW and f["prior"] == PRIOR
        p = f["levels"]
        origins = f["anchors"] + offset
        assert 0 <= i < len(origins)
        # Exclude every update on and after the requested issue.
        updates = f["updates"][: i + 1].copy()
        updates[-1] = 0
        coef = f["fits"][i]
        support = f["support"][i]
    b = origins[i] - offset
    u = origins[i]
    if key != name and not name.startswith("cpu_"):
        file = RAM / "emos_native" / f"{name}_{offset:02d}" / f"{i:04d}.npz"
        with np.load(file) as f:
            assert f["origin"] == u
            q = (f["q"][:, :336] / a["scale"][:, None, None]).astype("f")
            levels = f["p"]
    else:
        replay = Replay(name[4:]) if name.startswith("cpu_") else None
        if key != name:
            from calibrated_inputs import apply

            apply(replay.a, panel)
        q, levels = forecast(a, name, b, replay, offset)
    np.testing.assert_array_equal(p, levels)
    hist = np.zeros(updates.shape[1:], dtype=np.int32)
    for d in range(7):
        ends = origins[:i] + (d + 1) * 48
        hist[:, d] = updates[:i][(ends <= u) & (ends > u - WINDOW * 48), :, d].sum(0)
    np.testing.assert_array_equal(hist.sum((0, 2, 3)), support)
    n = len(q)
    if method in NAMES:
        _, maps, _ = learned_maps(updates, origins[: i + 1], p)
        indices = maps[-1, NAMES.index(method)]
        mode = 3
        maps = np.pad(indices, ((0, 0), (0, 0), (2, 0), (0, 0)))
    else:
        mode = TYPES.index(method)
        maps, _ = fit(hist, np.zeros((n, 7, 5, 7)), np.zeros((n, 7)), p)
    ix = np.searchsorted(p, [0.1, 0.5, 0.9])
    z = np.empty_like(q, dtype=float)
    for j in range(n):
        for h, x in enumerate(q[j]):
            lo, med, hi = x[ix]
            transform(
                x,
                z[j, h],
                mode,
                maps[j, h // 48],
                coef[j, h // 48],
                (u + h) % 48 // 12,
                med,
                max(hi - lo, 0.01),
            )
    valid = a["ok"][u]
    z[~valid] = np.nan
    assert (np.diff(z[valid], axis=-1) >= -1e-10).all()
    return p, z * a["scale"][:, None, None]


def check(key, offset, i, method):
    from cadence_scores import path_for

    a = load("visit" if key in VISITS else "main")
    t = a["anchors"][i] + offset
    p, z = restore(key, offset, i, method)
    scale = a["scale"][:, None]
    obs = a["y"][t : t + 336].T
    predicted = z[:, :, np.searchsorted(p, 0.5)]
    if method == "original":
        with np.load(path_for(key, t - offset, offset)) as f:
            error = f["residual"]
    else:
        with np.load(ROOT / f"{key}_{offset:02d}.npz") as f:
            if "residual_scratch" in f.files:
                with np.load(RAM / "recalibration_errors" / str(f["residual_scratch"])) as g:
                    error = g["residual"][i, TYPES.index(method) - 1]
            else:
                error = f["residual"][i, TYPES.index(method) - 1]
    result = (predicted[:, : obs.shape[1]] - obs) / scale
    mask = np.isfinite(error[:, : obs.shape[1]])
    np.testing.assert_allclose(result[mask], error[:, : obs.shape[1]][mask], rtol=2e-6, atol=2e-6)
    print(key, offset, i, method, len(p), "levels", mask.sum(), "residuals verified", flush=True)


if __name__ == "__main__":
    check("large", 0, 100, "site")
    check("large", 0, 131, "affine")
    check("c2", 0, 327, "clock")
    check("cpu_uni", 0, 120, "pooled")
