"""Direct CRPS check of the leave-one-period-out correction for raw empirical residuals."""

import numpy as np
import pandas as pd
from exact import PAPER, archive, crps


def check(z, arm):
    n = len(z)
    assert n >= 2
    obs = z.transpose(1, 0, 2)
    f = z[:, arm].T
    # Compute CRPS directly, including the pairwise term in each distribution.
    b = crps(f, obs[0]) - crps(f, obs[1])
    vhat = (n * b + (1 - 2 * arm) * np.abs(obs[0] - obs[1])) / (n - 1)
    out = f.T[np.where(~np.eye(n, dtype=bool))[1].reshape(n, n - 1)].transpose(0, 2, 1)
    v = crps(out, obs[0]) - crps(out, obs[1])
    np.testing.assert_allclose(vhat, v, rtol=0, atol=2.0e-12)
    # Independently verify the score difference by the first moment representation.
    m = (np.abs(f - obs[0, :, :, None]) - np.abs(f - obs[1, :, :, None])).mean(-1)
    np.testing.assert_allclose(b, m, rtol=0, atol=2.0e-12)
    assert np.all((v - b) * (1 - 2 * arm) >= -2.0e-12)
    return np.column_stack([b.mean(1), v.mean(1), vhat.mean(1), np.max(np.abs(v - vhat), axis=1)])


def run():
    _, _, err, _, _, _ = archive()
    rows = []
    for kind, errors in zip(["minute", "hour"], err, strict=True):
        x = errors[:30]
        for arm in (0, 1):
            for size in (0, 8):
                out = []
                for site in range(x.shape[1]):
                    ix = np.flatnonzero(np.isfinite(x[:, site]).all((1, 2)))
                    if len(ix) < max(size, 2):
                        continue
                    y = x[ix, site]
                    if size:
                        for k in range(len(ix) // size):
                            out.append(check(y[k * size : (k + 1) * size], arm))
                    else:
                        out.append(check(y, arm))
                z = np.concatenate(out)
                rows.append(
                    [kind, ("early", "late")[arm], size, len(z), *z[:, :3].mean(0), z[:, 3].max()]
                )
    tab = pd.DataFrame(
        rows,
        columns=[
            "timing",
            "source",
            "size_zero_all",
            "cases",
            "included",
            "leave_one_out",
            "corrected",
            "maximum_absolute_error",
        ],
    )
    print(tab.to_string(index=False))
    tab.to_csv(PAPER / "leaveout.csv", index=False)


if __name__ == "__main__":
    run()
