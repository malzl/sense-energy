"""Replay the seven hospital footfall probes with issued IFS and the expanded NHS visit panel."""

import argparse
import sys

import numpy as np
import pandas as pd
from updated_mobility import OUT, source

from sense_energy.analysis.flexibility import plan_threshold, realised_peak
from sense_energy.config import PROJECT_ROOT
from sense_energy.experiments import forecast_probe as fp
from sense_energy.experiments import poc
from sense_energy.experiments.fm_covariates import CovariateWindows, clean
from sense_energy.experiments.zero_shot import _fill
from sense_energy.models.foundation import load_chronos2


def run(family, extra=None):
    if extra:
        sys.path.append(extra)
    sys.path.insert(0, str(PROJECT_ROOT / "code/scripts/external"))
    import torch
    from fm_worker import load_new_model, run_new_model
    from foundation_probes import windows_as_arrays

    torch.set_num_threads(2)
    v, mvp, _, matched = source()
    cfg, panel = fp.setup(tuple(matched.index))
    cfg = {**cfg, "covariates": {**cfg.get("covariates", {}), "price": False, "neso": False}}
    cw = CovariateWindows(cfg, panel, "ifs")
    origins = poc.make_origins(panel, cfg, fp.MOBILITY_START, fp.MOBILITY_END, 1)
    model = load_chronos2("cuda") if family == "chronos" else load_new_model(family)
    levels = list(cfg["quantiles"])
    ix = pd.DatetimeIndex(panel.local_date)
    dest = OUT / "models" / family
    dest.mkdir(parents=True, exist_ok=True)
    for j, site in enumerate(panel.sites):
        output = dest / f"{site}.parquet"
        if output.exists() and "in80" in pd.read_parquet(output):
            continue
        raw = panel.y_raw[site].to_numpy()
        # Historical inputs are filled within the issue context only.
        history = raw
        daily = v[matched[site]]
        same = daily.reindex(ix).to_numpy()
        prev = daily.reindex(ix - pd.Timedelta(days=1)).to_numpy()
        uni = mvp.university.reindex(ix).to_numpy()
        eligible = [
            o
            for o in origins
            if np.isfinite(raw[o.target_pos]).all()
            and raw[o.target_pos].min() >= 0
            and raw[o.target_pos].sum() > 0
            and np.isfinite(same[o.target_pos]).all()
            and np.isfinite(raw[max(0, o.origin_pos - 335) : o.origin_pos + 1]).sum() >= 168
        ]
        out = []
        for length, variants in [
            (cfg["context_periods"], fp.MOBILITY_VARIANTS),
            (336, ("base", "oracle")),
        ]:
            for k in range(0, len(eligible), 16):
                block = eligible[k : k + 16]
                horizon = max(o.target_pos[-1] - o.origin_pos for o in block)
                starts = [
                    np.clip(np.arange(o.origin_pos - length + 1, o.origin_pos + 1), 0, len(raw) - 1)
                    for o in block
                ]
                ctx = np.stack([_fill(history[t]).astype("float32") for t in starts])
                base = [cw.window(o, j, site, length, horizon) for o in block]
                for variant in variants:
                    windows = []
                    for o, t, (p, f) in zip(block, starts, base, strict=True):
                        p, f = p.copy(), f.copy()
                        u = np.arange(o.origin_pos + 1, o.origin_pos + horizon + 1)
                        if variant == "prev_day":
                            p["visits_prev_day"] = clean(prev[t])
                        if variant in ("oracle", "uni_oracle"):
                            series = same if variant == "oracle" else uni
                            p["visits"] = clean(series[t])
                            f["visits"] = clean(series[u])
                        windows.append((p, f))
                    if variant == "plain":
                        windows = None
                    if family == "chronos":
                        q, _ = fp.predict(model, ctx, horizon, levels, windows, batch_size=64)
                    else:
                        cov, past = windows_as_arrays(windows)
                        q, _ = run_new_model(family, ctx, horizon, cov, 16, levels, model, past)
                    for n, o in enumerate(block):
                        y = raw[o.target_pos] * 2
                        pred = np.sort(q[n, o.target_pos - o.origin_pos - 1], axis=1) * 2
                        med = pred[:, levels.index(0.5)]
                        err = y[:, None] - pred
                        power = np.nanmean(raw[max(0, o.origin_pos - 671) : o.origin_pos + 1]) * 0.4
                        out.append(
                            dict(
                                site=site,
                                day=str(o.target_day),
                                method=f"{variant}_{length}",
                                abs_error=abs(y - med).sum(),
                                demand=y.sum(),
                                peak_error=abs(y.max() - med.max()),
                                peak=y.max(),
                                timing=0.5 * abs(np.where(y == y.max())[0] - med.argmax()).min(),
                                actual_curve=y,
                                pred_curve=med,
                                power=power,
                                pinball=np.maximum(
                                    np.array(levels) * err, (np.array(levels) - 1) * err
                                ).mean(),
                                in80=int(((pred[:, 0] <= y) & (y <= pred[:, -1])).sum()),
                                nonflat=int(np.ptp(y) > 0),
                                slots=len(y),
                            )
                        )
        frame = pd.DataFrame(out)
        if len(frame):
            for _, batch in frame.groupby("slots"):
                y = np.stack(batch.actual_curve)
                med = np.stack(batch.pred_curve)
                power = batch.power.to_numpy()
                cap = plan_threshold(med.clip(0), power, 2 * power)
                frame.loc[batch.index, "attainable"] = y.max(axis=1) - plan_threshold(
                    y, power, 2 * power
                )
                frame.loc[batch.index, "cut"] = y.max(axis=1) - realised_peak(
                    cap, y, power, 2 * power
                )
            frame = frame.drop(columns=["actual_curve", "pred_curve", "power"])
        if frame.empty:
            frame["in80"] = pd.Series(dtype=int)
        frame["history_source"] = "raw_available_at_issue"
        frame.to_parquet(output.with_suffix(".tmp"), index=False)
        output.with_suffix(".tmp").replace(output)
        print(family, site, len(eligible), j + 1, len(panel.sites), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("family")
    a.add_argument("--extra")
    o = a.parse_args()
    run(o.family, o.extra)
