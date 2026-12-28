"""Public benchmark windows for the path experiments: contexts, truths, seasonal errors and thresholds.

    .venv/bin/python code/scripts/icml_scout/pub_data.py --tasks ercot_1H LOOP_SEATTLE_1H ...

For each fev-bench task (univariate target, no covariates in this pilot) and each of its evaluation windows, saves
the item contexts (last ``--context`` values, left-padded with NaN), the truth over the horizon, the seasonal error
that fev uses to scale errors, and the first-passage threshold of fps-bench (the maximum of the last min(H, n)
context values). The task definitions are the public fev-bench file; nothing here touches the hospital data.
"""

import argparse
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/icml_scout/public"
YAML = Path("/tmp/claude-1018/s/533246995823/scratchpad/fev/tasks.yaml")

# univariate targets without covariates among the 94 fps-bench tasks
DEFAULT = [
    "ercot_1H",
    "ercot_1D",
    "ercot_1W",
    "ercot_1M",
    "LOOP_SEATTLE_5T",
    "LOOP_SEATTLE_1H",
    "LOOP_SEATTLE_1D",
    "M_DENSE_1H",
    "M_DENSE_1D",
    "SZ_TAXI_15T",
    "SZ_TAXI_1H",
    "redset_5T",
    "redset_15T",
    "redset_1H",
    "hospital_admissions_1D",
    "hospital_admissions_1W",
    "hospital",
    "restaurant",
    "hierarchical_sales_1W",
    "solar_1D",
    "solar_1W",
    "australian_tourism",
    "world_tourism",
    "world_co2_emissions",
    "world_life_expectancy",
    "uk_covid_utla_1D/new",
    "uk_covid_utla_1W/cumulative",
    "ecdc_ili",
    "us_consumption_1M",
    "us_consumption_1Q",
    "us_consumption_1Y",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="*", default=DEFAULT)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--yaml", default=str(YAML))
    args = p.parse_args()
    import fev
    from fev.metrics import _abs_seasonal_error_per_item

    configs = yaml.safe_load(Path(args.yaml).read_text())["tasks"]
    by_name = {c.get("task_name") or c["dataset_config"]: c for c in configs}
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    for name in args.tasks:
        dest = OUT / "data" / (name.replace("/", "__") + ".npz")
        if dest.exists():
            continue
        cfg = by_name[name]
        task = fev.Task(**cfg)
        if (
            task.is_multivariate
            or cfg.get("known_dynamic_columns")
            or cfg.get("past_dynamic_columns")
        ):
            print(name, "skipped: multivariate or covariates", flush=True)
            continue
        target = task.target if isinstance(task.target, str) else task.target[0]
        ctx, ys, ses, taus, win = [], [], [], [], []
        for w, window in enumerate(task.iter_windows()):
            past, _ = window.get_input_data()
            truth = window.get_ground_truth()
            y_past = [np.asarray(v, dtype=np.float64) for v in past[target]]
            y_true = np.stack([np.asarray(v, dtype=np.float64) for v in truth[target]])
            lengths = np.array([len(v) for v in y_past])
            se = _abs_seasonal_error_per_item(
                y_past=np.concatenate(y_past)[:, None],
                y_past_lengths=lengths,
                seasonality=task.seasonality,
            )[:, 0]
            c = np.full((len(y_past), args.context), np.nan, np.float32)
            tau = np.full(len(y_past), np.nan)
            for i, v in enumerate(y_past):
                seg = v[-args.context :]
                c[i, args.context - len(seg) :] = seg
                tail = v[-min(task.horizon, len(v)) :]
                tau[i] = np.nanmax(tail) if np.isfinite(tail).any() else np.nan
            ctx.append(c)
            ys.append(y_true)
            ses.append(se)
            taus.append(tau)
            win.append(np.full(len(y_past), w))
        ctx = np.concatenate(ctx)
        # drop leading columns that are NaN for every item
        keep = np.flatnonzero(np.isfinite(ctx).any(0))
        ctx = ctx[:, keep.min() :] if len(keep) else ctx[:, -1:]
        np.savez_compressed(
            dest,
            ctx=ctx,
            y=np.concatenate(ys),
            se=np.concatenate(ses),
            tau=np.concatenate(taus),
            window=np.concatenate(win),
            horizon=task.horizon,
            seasonality=task.seasonality,
        )
        print(
            name,
            "items x windows",
            ctx.shape[0],
            "context",
            ctx.shape[1],
            "horizon",
            task.horizon,
            flush=True,
        )


if __name__ == "__main__":
    main()
