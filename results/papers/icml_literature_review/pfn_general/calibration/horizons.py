"""Compare maximum changes on nested evaluation windows within identical forecasts."""

from concurrent.futures import ThreadPoolExecutor
from zlib import crc32

import numpy as np
import pandas as pd
from benchmark import inputs
from combine_paths import assign, crps, exact
from evaluate import OUT
from optimality.certificate import pairwise
from public_inputs import LEVELS, tasks
from streams import quantiles


def score(task):
    name, fam, x, q, ctx, y = inputs(task)
    h = y.shape[1]
    if h < 96:
        return []
    x = x[:, np.random.default_rng(crc32(name.encode()) + 741).permutation(64)[:32]]
    q = q[:, 0]
    z = quantiles(q, 32, LEVELS)
    paths = {"native": x}
    for key, v in [("full", z), ("cap", z.clip(q[:, None, :, 3], q[:, None, :, -4]))]:
        paths[key + "_rank"] = assign(x, v)
        paths[key + "_penalty"] = exact(x, v)
        paths[key + "_pairs"] = pairwise(x, paths[key + "_penalty"], lam=4, sweeps=2)
    rows = []
    for T in (2, 4, 8, 16, 24, 48, 96):

        def ramp(v):
            return np.abs(np.diff(v[..., :T], axis=-1)).max(-1, keepdims=True)

        for key, p in paths.items():
            vals = ramp(p)
            a = ramp(y)
            true = crps(vals, a).mean()
            step = crps(p[..., :T], y[:, :T]).mean()
            rows.append(
                dict(
                    task=name,
                    group=fam,
                    n=len(y),
                    T=T,
                    method=key,
                    ramp=true,
                    step=step,
                    predicted=vals.mean(),
                    observed=a.mean(),
                )
            )
    return rows


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as executor:
        df = pd.DataFrame([row for rows in executor.map(score, tasks()) for row in rows])
    df.to_csv(OUT / "horizons_raw.csv", index=False, float_format="%.10g")
    ans = []
    for T, g in df.groupby("T"):
        ratio = g.pivot(index=["task", "group"], columns="method", values="ramp")
        ident = pd.factorize(ratio.index.get_level_values("group"))[0]
        w = np.random.default_rng(42).exponential(size=(4999, ident.max() + 1))[:, ident]
        w = w / w.sum(1, keepdims=True)
        for base in ("native", "full_rank", "cap_rank"):
            for k in ratio:
                val = np.log(ratio[k] / ratio[base])
                out = 100 * (1 - np.exp(val.mean()))
                lo, hi = np.percentile(100 * (1 - np.exp(w @ val)), [2.5, 97.5])
                ans.append(
                    dict(
                        T=T,
                        method=k,
                        ref=base,
                        units=len(ratio),
                        groups=ident.max() + 1,
                        gain=out,
                        lo=lo,
                        hi=hi,
                    )
                )
    tab = pd.DataFrame(ans)
    tab.to_csv(OUT / "horizons.csv", index=False, float_format="%.6g")
    print(
        tab[tab.ref.eq("native")]
        .pivot(index="T", columns="method", values="gain")
        .round(2)
        .to_string()
    )
    print(df.task.unique())
