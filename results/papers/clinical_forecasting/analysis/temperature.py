"""Read only complete one-day forecast arrays. Report changes on matched observations."""

import numpy as np
import pandas as pd
from common import load_panel
from common_paper import OUT, D
from score import Panel, crps13, test_cases

a, r = load_panel()
summary, changes = [], []
for period in ("test", "confirm"):
    path = D / ("forecasts/d01" if period == "test" else "forecasts/confirm_d01")
    if period == "confirm" and not all(
        (path / f"large_c32768_{m}.npy").exists() for m in ["flag", "temp", "tempclim"]
    ):
        continue
    c = test_cases(1) if period == "test" else pd.read_parquet(D / "inputs/confirm.parquet")
    panel = Panel(c, a, r)
    scores = {}
    for m in [
        "weekly_analogue",
        "kde_holiday",
        "lgb_long",
        "lgb_long_tempclim",
        "lgb_long_temp",
        "lgb_long_refit",
        "lgb_long_tempclim_refit",
        "lgb_long_temp_refit",
        "large_c32768_none",
        "large_c32768_flag",
        "large_c32768_tempclim",
        "large_c32768_temp",
    ]:
        file = path / (m + ".npy")
        if not file.exists():
            continue
        q = np.load(file, mmap_mode="r")
        assert q.shape == (len(c), 48, 13) and np.isfinite(q).all() and (q >= 0).all()
        values = q[panel.mask].astype(float)
        assert np.all(np.diff(values, axis=1) >= -1e-6)
        lo, hi = values[:, 1], values[:, -2]
        loss = dict(
            crps=crps13(panel.y, values), cover80=(lo <= panel.y) & (panel.y <= hi), width80=hi - lo
        )
        row = dict(
            crps=panel.scaled(loss["crps"]),
            unscaled_kwh=loss["crps"].mean(),
            cover80=100 * loss["cover80"].mean(),
            width_kwh=loss["width80"].mean(),
            slots=len(panel.y),
            days=len(np.unique(panel.day)),
        )
        sv = 100 * panel.site_means(loss["crps"] / panel.scale)
        summary.append(
            dict(period=period, model=m, **row, acute=sv[r.acute].mean(), other=sv[~r.acute].mean())
        )
        scores[m] = loss["crps"]
    for model, ref in [
        ("large_c32768_flag", "large_c32768_none"),
        ("large_c32768_temp", "large_c32768_flag"),
        ("large_c32768_temp", "large_c32768_tempclim"),
        ("lgb_long_temp", "lgb_long"),
        ("lgb_long_temp", "lgb_long_tempclim"),
        ("large_c32768_temp", "lgb_long_temp"),
        ("large_c32768_temp", "lgb_long_temp_refit"),
        ("lgb_long_temp_refit", "lgb_long_refit"),
        ("lgb_long_temp_refit", "lgb_long_tempclim_refit"),
    ]:
        if model in scores and ref in scores:
            changes.append(
                dict(
                    period=period,
                    model=model,
                    reference=ref,
                    **panel.paired(scores[model], scores[ref]),
                )
            )
for file, data in [("temperatures", summary), ("temperature_pairs", changes)]:
    frame = pd.DataFrame(data)
    frame.to_csv(OUT / "analysis" / f"{file}.csv", index=False, float_format="%.8f")
    print(frame.round(3).to_string(index=False))
