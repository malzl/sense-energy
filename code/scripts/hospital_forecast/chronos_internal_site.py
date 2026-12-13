"""Audit the native Chronos-2 quantile head and frozen-checkpoint scaling on the horizon benchmark."""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from design import DATES, load, positions
from engineered_scores import SitePanel
from horizon_design import LEADS, TZ, at_lead, path_for
from horizon_foundation import initialize
from spatial import LEVELS
from uncertainty import crps
from windows import LENGTH

from sense_energy.experiments.zero_shot import _to_array


def native_grid(pipe, keys, arrays):
    levels = pipe.quantiles
    last = keys["last"].to_numpy()
    ix, _ = positions(keys)
    steps = ix - last[:, None] - 1
    length = int(steps.max()) + 1
    if length > pipe.model_prediction_length or np.min(steps) < 0:
        raise ValueError("This controlled audit expects single-pass forecasts")
    offset = np.arange(1 - LENGTH, 1)
    result = np.empty((*steps.shape, len(levels)), dtype="float32")
    for start in range(0, len(keys), 256):
        sl = slice(start, start + 256)
        x = arrays["hist"][last[sl, None] + offset, keys.j.to_numpy()[sl, None]]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            q, _ = pipe.predict_quantiles(
                torch.from_numpy(x[:, None]),
                prediction_length=length,
                quantile_levels=levels,
                batch_size=128,
                cross_learning=False,
            )
        result[sl] = np.take_along_axis(_to_array(q, torch), steps[sl, :, None], axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite quantile head")
    return result, length


def score(panel, q, levels):
    q = q[panel.mask]
    y = panel.y
    median = q[:, levels.index(0.5)]
    stats = {
        "site_nmae": abs(y - median),
        "site_bias": median - y,
        "site_ncrps": crps(y, q, np.asarray(levels)),
    }
    for pct, lo, hi in [(80, 0.1, 0.9), (90, 0.05, 0.95), (98, 0.01, 0.99)]:
        # Flat tails beyond the stored range: q01/q99 equal q05/q95 for the shorter grid.
        low = q[:, levels.index(max(lo, levels[0]))]
        high = q[:, levels.index(min(hi, levels[-1]))]
        stats.update(
            {
                f"coverage{pct}": (low <= y) & (y <= high),
                f"above{pct}": y > high,
                f"below{pct}": y < low,
                f"width{pct}_kwh": high - low,
            }
        )
    blocks = {name: panel.collect(v) for name, v in stats.items()}
    return {name: panel.estimate(name, m) for name, m in blocks.items()}, blocks


def run(study, pipe):
    out, k, a = load(study)
    test = k[k.split.eq("test")].reset_index(drop=True)
    t, _ = positions(test)
    raw = a["y"][t, test.j.to_numpy()[:, None]]
    clock = (
        pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert(TZ).tz_localize(None).normalize()
    )
    trained = (clock >= DATES[study][0]) & (clock <= DATES[study][1])
    hi = np.nanquantile(a["y"][trained], 0.90, axis=0)[test.j.to_numpy(), None]
    selections = {
        "scheduled": None,
        "high import": test.scheduled.to_numpy()[:, None] & (raw > hi),
        "cold spells": test.cold_spell,
        "heatwaves": test.heatwave,
        "bank holidays": test.holiday,
    }
    panels = {
        name: SitePanel(test, a, selection=z)
        for name, z in selections.items()
        if z is None or np.any(z)
    }
    native = list(pipe.quantiles)
    old = LEVELS.tolist()
    ix = [native.index(q) for q in old]
    rows, pairs, checks = [], [], []
    norm = pipe.model.instance_norm
    if not norm.use_arcsinh:
        raise ValueError("Expected the trained checkpoint to enable asinh")
    for h in LEADS:
        keys = at_lead(test, a, h)
        try:
            head, nsteps = native_grid(pipe, keys, a)
            norm.use_arcsinh = False
            linear, _ = native_grid(pipe, keys, a)
        finally:
            norm.use_arcsinh = True
        old_head = np.maximum(0, np.sort(head[..., ix], axis=-1))
        full = np.maximum(0, np.sort(head, axis=-1))
        off = np.maximum(0, np.sort(linear, axis=-1))
        archive = np.load(path_for(out, "chronos2_load", h), mmap_mode="r")
        mask = panels["scheduled"].mask
        delta = abs(old_head[mask] - archive[mask])
        # Scores on the two grids must come from the same forward pass, independent
        # of cross-device rounding differences against the previously saved archive.
        for name, grid in [("native", head), ("old13", head[..., ix]), ("asinh_off", linear)]:
            v = grid[mask]
            levels = old if name == "old13" else native
            median = v[:, levels.index(0.5)]
            checks.append(
                dict(
                    lead=h,
                    model=name,
                    steps=nsteps,
                    rows=len(v),
                    crossings_pct=100 * np.mean(np.any(np.diff(v, axis=-1) < 0, axis=-1)),
                    changed_median_pct=100
                    * np.mean(median != np.sort(v, axis=-1)[:, levels.index(0.5)]),
                    negative_lowest_pct=100 * np.mean(v[:, 0] < 0),
                    negative_median_pct=100 * np.mean(median < 0),
                    archive_mean_abs_kwh=float(delta.mean()),
                    archive_max_abs_kwh=float(delta.max()),
                    archive_exact_pct=100 * np.mean(delta == 0),
                )
            )
        options = [
            ("archive", archive, old),
            ("old13", old_head, old),
            ("core19", full[..., 1:-1], native[1:-1]),
            ("native21", full, native),
            ("asinh_off21", off, native),
        ]
        for group, p in panels.items():
            stored = {}
            for arm, grid, lv in options:
                summary, b = score(p, grid, lv)
                rows.append(
                    dict(
                        lead=h,
                        group=group,
                        model=arm,
                        sites=p.ns,
                        dates=p.dates,
                        rows=len(p.y),
                        **summary,
                    )
                )
                refs = {
                    "old13": ["archive"],
                    "core19": ["old13"],
                    "native21": ["old13", "core19"],
                    "asinh_off21": ["native21"],
                }
                for ref in refs.get(arm, []):
                    pairs.extend(
                        dict(lead=h, group=group, model=arm, reference=ref, **u)
                        for u in p.compare(b, stored[ref])
                    )
                stored[arm] = b
        print(study, h, nsteps, "verified", flush=True)
    dest = out / "chronos_internal"
    dest.mkdir(exist_ok=True)
    for name, data in [("site_scores", rows), ("site_paired", pairs), ("heads", checks)]:
        pd.DataFrame(data).to_csv(dest / (name + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", choices=list(DATES), nargs="+", default=list(DATES))
    args = p.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model = initialize("chronos2")
    for study in args.studies:
        run(study, model)
