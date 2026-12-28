import numpy as np
from common import *

rng = np.random.default_rng(108)
for task in TASKS:
    m, y, p = profiles(task, "train")
    m = m.iloc[:23]
    y = y[:23]
    p = p[:23]
    f = get_features(m, y, p)
    for k, o in enumerate(ORIGINS):
        z = y.copy()
        z[:, o * y.shape[1] // 24 :] = rng.uniform(
            100, 999, size=z[:, o * y.shape[1] // 24 :].shape
        )
        a = get_features(m, z, p)
        for key in f:
            assert np.array_equal(f[key][:, 3 * k : 3 * k + 3], a[key][:, 3 * k : 3 * k + 3]), (
                task,
                key,
            )
    print(task, "future perturbation passed")
for n in [1, 8, 25, 28]:
    a = rng.normal(size=(11, 3, n))
    y = rng.normal(size=(11, 3))
    direct = np.abs(a - y[..., None]).mean(-1) - 0.5 * np.abs(a[..., None] - a[..., None, :]).mean(
        (-1, -2)
    )
    np.testing.assert_allclose(crps(np.sort(a, axis=-1), y), direct)
print("direct CRPS checks passed")
