"""Daily mean, daily peak and half-hour of the daily peak of every scenario run, in one small file per run set.

    from collect import get;  z = get(a, "large", "temperature", "g4")  ->  dict(mean, peak, hour) [issue, site, lead day]

Values are % of the mean demand of the site, NaN where an issue was not run. A set is read again when it has grown.
"""

import numpy as np
from response import KEYS, forecasts
from scenario_base import RAM

STORE = RAM / "collected"


def get(a, model, inputs, name):
    STORE.mkdir(exist_ok=True, mode=0o700)
    folder = RAM / "runs" / f"{model}_{inputs}" / name
    n = len(list(folder.glob("*[0-9].npz")))
    if not n and not (name == "issued" and (model, inputs) in KEYS):
        return None
    f = STORE / f"{model}_{inputs}_{name}.npz"
    if f.exists():
        with np.load(f) as z:
            if int(z["n"]) == n:
                return {k: z[k] for k in ("mean", "peak", "hour")}
    p = forecasts(a, model, inputs, name, paths=True)
    top = np.where(np.isfinite(p).all(-1), np.nan_to_num(p).argmax(-1), np.nan)
    out = dict(mean=p.mean(-1), peak=p.max(-1), hour=(top / 2 + 16.5) % 24)
    np.savez(f, n=n, **out)
    return out
