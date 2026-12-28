"""Audit of the aggregate forecasts against the per-step forecasts on the hospital test year.

    .venv/bin/python code/scripts/icml_scout/tomo_audit.py

For every complete site-day and every queried window: does the realised sum, maximum or minimum fall inside the
central 80% interval (a) of the model's direct aggregate forecast, (b) of the per-step margins completed by equal
ranks (comonotone), (c) of the per-step margins completed independently? Also the coverage of the per-step 80%
interval itself. Intervals: 1,999 draws of 14-day date blocks.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tomo_lib import OUT, load, margin_draws  # noqa: E402


def main():
    D = load("base_c8192_test")
    q, agg, masks, meta, L, AL, obs = (
        D["q"],
        D["agg"],
        D["masks"],
        D["meta"],
        D["levels"],
        D["agg_levels"],
        D["obs"],
    )
    full = np.isfinite(obs).all(1)
    q, agg, obs = q[full], agg[full], obs[full]
    day = D["cases"].day.to_numpy()[full]
    block = ((day - day.min()) / np.timedelta64(14, "D")).astype(int)
    lo_i, hi_i = int(np.argmin(abs(AL - 0.1))), int(np.argmin(abs(AL - 0.9)))
    ks = np.flatnonzero(meta.kind.eq("window").to_numpy())
    rng = np.random.default_rng(0)
    hit = {}  # (agg, size, source) -> per-case hit rate over the windows of that size
    n = 200
    step_hit = (
        (obs >= q[:, :, int(np.argmin(abs(L - 0.1)))])
        & (obs <= q[:, :, int(np.argmin(abs(L - 0.9)))])
    ).mean(1)
    for lo in range(0, len(q), 1500):
        sl = slice(lo, lo + 1500)
        z = margin_draws(q[sl], L, n).astype(np.float32)
        ind = np.take_along_axis(z, rng.random(z.shape).argsort(1), 1)
        for k in ks:
            m = masks[k]
            size = int(meta["size"][k])
            for a, an, fn in (
                (0, "sum", lambda x: x.sum(-1)),
                (1, "maximum", lambda x: x.max(-1)),
                (2, "minimum", lambda x: x.min(-1)),
            ):
                t = fn(obs[sl][:, m])
                for src, lo_v, hi_v in (
                    ("aggregate forecast", agg[sl, k, a, lo_i], agg[sl, k, a, hi_i]),
                    (
                        "per-step forecasts, equal ranks",
                        *np.quantile(fn(z[:, :, m]), [0.1, 0.9], axis=1),
                    ),
                    (
                        "per-step forecasts, independent",
                        *np.quantile(fn(ind[:, :, m]), [0.1, 0.9], axis=1),
                    ),
                ):
                    hit.setdefault((an, size, src), {}).setdefault(k, []).append(
                        ((t >= lo_v) & (t <= hi_v)).astype(np.float32)
                    )
    rows = []
    ids = np.unique(block)
    members = [np.flatnonzero(block == i) for i in ids]
    brng = np.random.default_rng(1)
    picks = [
        np.concatenate([members[i] for i in brng.integers(0, len(ids), len(ids))])
        for _ in range(1999)
    ]

    def ci(v):
        bs = [v[p].mean() for p in picks]
        return np.quantile(bs, [0.025, 0.975])

    for (an, size, src), by_k in hit.items():
        v = np.mean(
            [np.concatenate(c) for c in by_k.values()], axis=0
        )  # per-case mean over windows of this size
        lo_, hi_ = ci(v)
        rows.append(
            dict(
                aggregate=an,
                window_steps=size,
                source=src,
                coverage=100 * v.mean(),
                lo=100 * lo_,
                hi=100 * hi_,
            )
        )
    lo_, hi_ = ci(step_hit)
    for an in ("sum", "maximum", "minimum"):
        rows.append(
            dict(
                aggregate=an,
                window_steps=1,
                source="per-step forecast",
                coverage=100 * step_hit.mean(),
                lo=100 * lo_,
                hi=100 * hi_,
            )
        )
    out = pd.DataFrame(rows).sort_values(["aggregate", "source", "window_steps"])
    out.to_csv(OUT / "audit_coverage.csv", index=False)
    print("site-days", len(q))
    print(
        out.pivot(index=["aggregate", "window_steps"], columns="source", values="coverage")
        .round(1)
        .to_string()
    )


if __name__ == "__main__":
    main()
