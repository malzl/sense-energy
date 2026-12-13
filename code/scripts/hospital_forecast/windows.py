"""Model input windows common to the pretrained and locally trained transformers."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "code/reports/hospital_forecast"
LENGTH = 672
STAGES = {
    "main": ("load", "temp_only", "calendar", "weather"),
    "mobility": ("load", "temp_only", "calendar", "weather", "visits", "traffic"),
}
CAL = ["clock_sin", "clock_cos", "weekday_sin", "weekday_cos", "holiday"]
EXTRA = ["visit_lag", "visit_week", "usual_flow", "recent_flow"]


def load_inputs(study):
    out = OUT / study
    a = dict(np.load(out / "panel.npz"))
    k = pd.read_parquet(out / "issues.parquet")
    if study == "mobility":
        v = pd.read_parquet(
            OUT.parent / "updated_mobility/demand_hierarchy/panel.parquet",
            columns=["day", "site", *EXTRA],
        )
        dates = (
            pd.to_datetime(a["utc"], unit="ns", utc=True)
            .tz_convert("Europe/London")
            .tz_localize(None)
            .normalize()
        )
        sites = pd.read_csv(out / "roster.csv", index_col=0).index
        for c in EXTRA:
            a[c] = (
                v.pivot(index="day", columns="site", values=c)
                .reindex(index=dates, columns=sites)
                .to_numpy("float32")
            )
    return out, k, a


def windows(k, a, stage, horizon):
    j = k.j.to_numpy()[:, None]
    last = k["last"].to_numpy()[:, None]
    past = last + np.arange(1 - LENGTH, 1)
    future = np.minimum(
        last + np.arange(1, horizon + 1), (k["first"] + k.n - 1).to_numpy()[:, None]
    )
    ix = np.column_stack([past, future])
    x = a["hist"][past, j]
    ext = {}
    if stage not in ("load", "temp_only"):
        for i, col in enumerate(CAL):
            ext[col] = a["calendar"][ix, i]
    if stage in ("temp_only", "weather", "visits", "traffic"):
        ext["issued_temp"] = (a["weather"][ix, j] - 12) / 8
    for name in EXTRA[: {"visits": 2, "traffic": 4}.get(stage, 0)]:
        vals = a[name][ix, j]
        # Neutral value for missing reports. Centre on information available before issue.
        ok = np.isfinite(vals[:, :LENGTH])
        center = np.nansum(vals[:, :LENGTH], axis=1, keepdims=True) / np.maximum(
            ok.sum(axis=1, keepdims=True), 1
        )
        ext[name] = np.where(np.isfinite(vals), vals - center, 0).astype("float32")
    return x, ext


def save_predictions(out, name, p):
    if not np.isfinite(p).all():
        raise ValueError(f"{name} produced non-finite forecasts")
    tmp = out / (name + ".tmp.npy")
    np.save(tmp, np.maximum(p, 0).astype("float32"))
    tmp.replace(out / (name + ".npy"))
