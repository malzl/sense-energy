"""Paired CRPS comparisons for the wave of 40 sample dates drawn before weather matching."""

import os
import sys

for k in ["MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[k] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from inputs import DEST, ROOT, SRC  # noqa: E402

sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
from common import load_panel  # noqa: E402
from score import Panel, crps13, test_cases  # noqa: E402

ARCHIVE = {
    "tigge": "large_c32768_temp",
    "flag": "large_c32768_flag",
    "typical": "large_c32768_tempclim",
}
PAIRS = [
    ("mean", "control"),
    ("mean", "tigge"),
    ("control", "tigge"),
    ("tigge", "flag"),
    ("mean", "flag"),
    ("control", "flag"),
    ("tigge", "typical"),
]


def predictions(name, ix):
    if name in ARCHIVE:
        data = SRC / "forecasts/d01" / (ARCHIVE[name] + ".npy")
        q = np.load(data, mmap_mode="r")[ix]
    else:
        q = np.concatenate(
            [np.load(DEST / f"{name}_{lo:04d}.npy") for lo in range(0, len(ix), 128)]
        )
    assert q.shape == (len(ix), 48, 13) and np.isfinite(q).all()
    assert q.min() >= 0 and np.all(np.diff(q, axis=2) >= 0)
    return q.astype(float)


def run():
    with np.load(DEST / "paths.npz") as f:
        ix = f["ix"]
    a, r = load_panel()
    c = test_cases(1)
    sub = c.iloc[ix]
    assert (
        not sub.clock_change.any()
        and (sub.observed > 0).all()
        and not sub.duplicated(["j", "day"]).any()
    )
    include = np.zeros(len(c), bool)
    include[ix] = True
    # Keep the original June 1 anchor for calendar blocks. Empty blocks are excluded.
    panels = {b: Panel(c, a, r, block_days=b, extra_mask=include[:, None]) for b in (7, 14, 28)}
    p = panels[14]
    assert sub.observed.sum() == len(p.y)
    assert np.array_equal(p.mask.any(axis=1), include)
    slots = p.mask[ix]
    assert len(p.sites) == 77 and sub.day.nunique() == 37 and len(p.y) == 130840
    stats = dict(
        sites=len(p.sites),
        trusts=sub.site.map(r.set_index("site").trust).nunique(),
        dates=sub.day.nunique(),
        site_days=len(ix),
        half_hours=len(p.y),
    )
    scores = []
    losses = {}
    for name in ["mean", "control", *ARCHIVE]:
        q = predictions(name, ix)[slots]
        v = crps13(p.y, q)
        losses[name] = v
        scores.append(
            dict(
                arm=name,
                **stats,
                crps_pct=p.scaled(v),
                crps_kwh=v.mean(),
                cover80_pct=100 * np.mean((q[:, 1] <= p.y) & (q[:, -2] >= p.y)),
                width80_kwh=(q[:, -2] - q[:, 1]).mean(),
            )
        )
    differences = []
    for arm, ref in PAIRS:
        for b in [14, 7, 28] if (arm, ref) == ("mean", "control") else [14]:
            z = panels[b].paired(losses[arm], losses[ref])
            assert abs(z["change"] - p.scaled(losses[arm]) + p.scaled(losses[ref])) < 1e-8
            differences.append(
                dict(
                    arm=arm,
                    reference=ref,
                    **stats,
                    block_days=b,
                    blocks=z["blocks"],
                    valid_draws=z["draws"],
                    delta_pp=z["change"],
                    lo_pp=z["lo"],
                    hi_pp=z["hi"],
                    sites_improved=z["sites_better"],
                )
            )
    ra = np.load(DEST / "replay_control.npy")
    rb = np.load(DEST / "replay_mean.npy")
    np.testing.assert_array_equal(ra, rb)
    n = len(ra)
    chk = Panel(sub.iloc[:n].reset_index(drop=True), a, r)
    expected = predictions("tigge", ix[:n])
    sx = crps13(chk.y, ra[chk.mask].astype(float))
    sy = crps13(chk.y, expected[chk.mask])
    replay = dict(
        site_days=n,
        half_hours=len(chk.y),
        same_across_gpus=bool(np.array_equal(ra, rb)),
        quantile_mae_kwh=np.abs(ra - expected).mean(),
        max_site_mae_pct_mean=100
        * np.max(np.abs(ra - expected).mean((1, 2)) / expected.mean((1, 2))),
        replay_crps_pct=chk.scaled(sx),
        archived_crps_pct=chk.scaled(sy),
        delta_pp=chk.scaled(sx - sy),
    )
    for label, rows in [("scores", scores), ("paired", differences), ("replay", [replay])]:
        table = pd.DataFrame(rows)
        print(table.round(6).to_string(index=False))
        table.to_csv(DEST / f"{label}.csv", index=False, float_format="%.10g", mode="x")


if __name__ == "__main__":
    run()
