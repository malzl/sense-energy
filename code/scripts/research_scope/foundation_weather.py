"""Run the member-weather and split-channel sensitivities on prespecified benchmark cases.

The pilot uses the three original Exeter mobility hospitals and the first, middle and
last of the 69 PoC dates. --full uses the entire original member/weather schedule.
"""

import argparse
import fcntl

import numpy as np
import pandas as pd
from fm_worker import load_new_model, run_new_model
from foundation_probes import windows_as_arrays

from sense_energy.config import REPORTS_DIR
from sense_energy.experiments import forecast_extensions as ext
from sense_energy.experiments import poc
from sense_energy.experiments.ensemble import mixture_quantiles
from sense_energy.experiments.fm_covariates import CovariateWindows
from sense_energy.experiments.forecast_probe import MOBILITY_SITES, setup
from sense_energy.experiments.zero_shot import _assemble, contexts_for


def run(family, full, part="both"):
    cfg, panel = setup(None if full else MOBILITY_SITES)
    benchmark = poc.make_origins(
        panel, cfg, cfg["test_start"], cfg["test_end"], cfg["origin_stride_days"]
    )
    days = benchmark if full else [benchmark[i] for i in (0, len(benchmark) // 2, -1)]
    model = load_new_model(family)
    cw = CovariateWindows(cfg, panel, "ifs")
    ids = {s: i for i, s in enumerate(panel.sites)}
    levels = cfg["quantiles"]
    out = REPORTS_DIR / "foundation_comparison"
    prefix = family + ("_full" if full else "_pilot")
    if part != "both":
        prefix += "_" + part
    cache = out / (prefix + "_weather_chunks")
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    mid = levels.index(0.5)

    def forecast(keys, x, h, windows):
        cov, past = windows_as_arrays(windows)
        return run_new_model(family, x, h, cov, 16, levels, model, past)[0]

    horizon = max(int(o.target_pos[-1] - o.origin_pos) for o in days)
    for o in days if part != "split" else []:
        path = cache / f"members_{o.target_day}.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
            continue
        start_frame = len(frames)
        keys, x, h = contexts_for(panel, [o], cfg)
        h = horizon
        base = [cw.window(o, ids[s], s, x.shape[1], h) for _, s in keys]
        members = [cw.member_weather(o, ids[s], s, h) for _, s in keys]
        if any(w[v].shape[0] != 51 for w in members for v in cw.weather_vars):
            raise ValueError("The selected issue must have all 51 ensemble members")
        features, historical = windows_as_arrays(base)
        q, _ = run_new_model(family, x, h, features, 16, levels, model, historical)
        frames.append(_assemble("ifs_mean", keys, q, q[:, :, mid], panel, levels))
        columns = list(base[0][1])
        member_future = {}
        for variable in cw.weather_vars:
            past = np.stack([p[variable] for p, _ in base])
            mu = past.mean(axis=1)
            sigma = past.std(axis=1)
            sigma = np.where(sigma > 1.0e-6, sigma, 1.0)
            raw_members = np.stack([w[variable] for w in members])
            member_future[variable] = (raw_members - mu[:, None, None]) / sigma[:, None, None]
        members_q = []
        for i in range(51):
            for variable, values in member_future.items():
                features[:, columns.index(variable), -h:] = values[:, i]
            q, _ = run_new_model(family, x, h, features, 16, levels, model, historical)
            members_q.append(q)
        member = np.stack(members_q)
        frames.append(
            _assemble("ifs_control", keys, member[0], member[0, :, :, mid], panel, levels)
        )
        mix = np.stack([mixture_quantiles(member[:, j], levels) for j in range(len(keys))])
        frames.append(
            _assemble("ifs_mixture", keys, mix, member[:, :, :, mid].mean(axis=0), panel, levels)
        )
        spans = o.target_pos - o.origin_pos - 1
        spread = pd.DataFrame(
            member[:, :, :, mid][:, :, spans].transpose(1, 2, 0).reshape(-1, 51),
            columns=[str(i) for i in range(51)],
        )
        spread.insert(0, "target", np.tile(panel.index[o.target_pos], len(keys)))
        spread.insert(0, "site_code", np.repeat(panel.sites, len(spans)))
        spread.to_parquet(cache / f"spread_{o.target_day}.parquet", index=False)
        temp = path.with_suffix(".partial")
        pd.concat(frames[start_frame:]).to_parquet(temp, index=False)
        temp.replace(path)
        print(family, part, o.target_day, flush=True)
    split_days = (
        poc.make_origins(panel, cfg, ext.RECORD_START, ext.RECORD_END, ext.SPLIT_STRIDE)
        if full
        else days
    )
    if part == "members":
        split_days = []
    all_history = {}
    if full and split_days:
        first = pd.Timestamp(split_days[0].target_day) - pd.Timedelta(days=43)
        all_history = {
            o.target_day: o
            for o in poc.make_origins(
                panel,
                cfg,
                str(first.date()),
                str(pd.Timestamp(split_days[-1].target_day).date()),
                1,
            )
        }
    for o in [] if full else split_days:
        start = o.origin_time.tz_convert(cfg["timezone"]).tz_localize(
            None
        ).normalize() - pd.Timedelta(days=44)
        end = pd.Timestamp(o.target_day)
        for old in poc.make_origins(panel, cfg, str(start.date()), str(end.date()), 1):
            all_history[old.target_day] = old
    hist, missing = ext.forecast_history(cw, panel, list(all_history.values()))
    for start in range(0, len(split_days), 20):
        slice_days = split_days[start : start + 20]
        path = cache / f"split_{start:04}.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
            continue
        start_frame = len(frames)
        keys, x, h = contexts_for(panel, slice_days, cfg)
        for variant in ext.SPLIT_VARIANTS:
            windows = [
                ext.split_window(cw, hist, o, ids[s], s, x.shape[1], h, variant) for o, s in keys
            ]
            q = forecast(keys, x, h, windows)
            frames.append(_assemble(variant, keys, q, q[:, :, mid], panel, levels))
        temp = path.with_suffix(".partial")
        pd.concat(frames[start_frame:]).to_parquet(temp, index=False)
        temp.replace(path)
        print(family, part, start + len(slice_days), len(split_days), flush=True)
    frame = pd.concat(frames, ignore_index=True)
    frame.to_parquet(out / f"{prefix}_weather.parquet", index=False)
    per, table, _ = poc.score(frame, panel, levels)
    table = table.merge(per.groupby("model").n.sum().rename("observed_slots"), on="model")
    table["split_history_missing_run_fraction"] = missing
    table.dropna(axis=1, how="all").to_csv(out / f"{prefix}_weather.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=("timestral", "t0gamma"))
    p.add_argument("--full", action="store_true")
    p.add_argument("--part", choices=("both", "members", "split"), default="both")
    args = p.parse_args()
    folder = REPORTS_DIR / "foundation_comparison"
    folder.mkdir(parents=True, exist_ok=True)
    run_name = args.family + ("_full" if args.full else "_pilot")
    if args.part != "both":
        run_name += "_" + args.part
    with (folder / ("." + run_name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (folder / (run_name + "_weather.csv")).exists():
            run(args.family, args.full, args.part)
