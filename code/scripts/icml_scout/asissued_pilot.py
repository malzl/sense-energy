# ruff: noqa: B023, E731
"""Public pilot of the remedy: show the model the history of a forecast input as it was forecast, not as it turned out.

Rule fixed before the first run (25 December 2026). Model: Chronos-2, frozen, official fev-bench windows.
The future of the covariates is the model's own median forecast in every arm except the oracle, so no arm has outside information.
Context: the last B = 12 horizon blocks before the issue (all arms use the same truncated context).
  O  true history, true future (oracle)
  P  true history, no future values
  M  true history, forecast future (plug-in, the case known to fail)
  A  forecast history (each past block replaced by the forecast issued at its start), forecast future
  D  both: true history as a past-only input, and the forecast as issued for past and future as a second input
     (added after the first run, in which A restored the coverage but scored worse than P)
Prediction: A restores the coverage that M loses (within five points of P) and is no worse than P on the official SQL.
If A stays as far below P as M does, the model cannot learn the reliability of an input from its context.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

torch.set_num_threads(int(os.environ.get("SCREEN_THREADS", "4")))
import fev  # noqa: E402
from chronos import Chronos2Pipeline  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plugin_pilot import OUT, SNAP, YAML, Q, as_dataset, coverage, to_arrays  # noqa: E402

B = 12


def main():
    cfgs = {
        (x.get("task_name") or x["dataset_config"]): x
        for x in yaml.safe_load(YAML.read_text())["tasks"]
    }
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    for name in sys.argv[1:]:
        t0 = time.time()
        cfg = dict(cfgs[name])
        cfg["dataset_path"] = SNAP  # noqa: E702
        task = fev.Task(**cfg)
        K = list(cfg["known_dynamic_columns"])
        H = task.horizon  # noqa: E702
        arms = {a: [] for a in "OPMAD"}
        truth = []
        used = 0  # noqa: E702
        for window in task.iter_windows():
            past, future, targets = pipe._fev_window_to_df(window, as_univariate=False)
            idc, tsc = window.id_column, window.timestamp_column
            past = past.sort_values([idc, tsc]).reset_index(drop=True)
            if past.groupby(idc).size().min() < (B + 4) * H:
                continue
            kw = dict(
                id_column=idc,
                timestamp_column=tsc,
                prediction_length=H,
                quantile_levels=[float(q) for q in Q],
                batch_size=64,
            )
            g = past.groupby(idc, sort=False)
            hist = past.copy()
            for b in range(B, 0, -1):  # forecast issued b blocks before the issue
                head = g.head(-b * H)
                bf = pipe.predict_df(head[[idc, tsc] + K], target=K, **kw)
                wide = bf.pivot_table(
                    index=[idc, tsc], columns="target_name", values="0.5", aggfunc="first"
                ).reset_index()
                m = hist[[idc, tsc]].merge(wide, on=[idc, tsc], how="left")
                for c in K:
                    hist[c] = np.where(m[c].notna().to_numpy(), m[c].to_numpy(), hist[c].to_numpy())
            cf = pipe.predict_df(past[[idc, tsc] + K], target=K, **kw)
            wide = cf.pivot_table(
                index=[idc, tsc], columns="target_name", values="0.5", aggfunc="first"
            ).reset_index()
            fhat = future[[idc, tsc]].merge(wide, on=[idc, tsc], how="left")
            for c in future.columns:
                if c not in fhat.columns:
                    fhat[c] = future[c].to_numpy()
            fhat = fhat[future.columns]
            cut = lambda d: d.groupby(idc, sort=False).tail(
                B * H
            )  # same truncated context for every arm  # noqa: B023, E731
            aO = to_arrays(
                pipe.predict_df(cut(past), future_df=future, target=targets, **kw), window, targets
            )
            aP = to_arrays(pipe.predict_df(cut(past), target=targets, **kw), window, targets)
            aM = to_arrays(
                pipe.predict_df(cut(past), future_df=fhat, target=targets, **kw), window, targets
            )
            aA = to_arrays(
                pipe.predict_df(cut(hist), future_df=fhat, target=targets, **kw), window, targets
            )
            both = past.copy()
            for c in K:
                both[c + "_forecast"] = hist[c].to_numpy()
            fboth = fhat[[idc, tsc] + K].rename(columns={c: c + "_forecast" for c in K})
            aD = to_arrays(
                pipe.predict_df(cut(both), future_df=fboth, target=targets, **kw), window, targets
            )
            gt = window.get_ground_truth().with_format("numpy")
            truth.append({k: np.stack([np.asarray(v, "f8") for v in gt[k]]) for k in aO})
            used += 1  # noqa: E702
            for a, v in zip("OPMAD", (aO, aP, aM, aA, aD)):  # noqa: B905
                arms[a].append(v)
        # official score needs every window: score the pinball loss and coverage on the windows used, and the official SQL if all were used
        lev = np.array([float(q) for q in Q])

        def pin(a, y):
            tot = n = 0.0
            for k in a:
                d = y[k][..., None] - a[k][1]
                tot += np.nansum(np.maximum(lev * d, (lev - 1) * d))
                n += np.isfinite(y[k]).sum() * len(lev)  # noqa: B023, E702
            return tot / n

        row = dict(
            task=name,
            windows_used=used,
            windows=task.num_windows,
            horizon=H,
            blocks=B,
            seconds=round(time.time() - t0, 1),
        )
        for a in "OPMAD":
            row["pinball_" + a] = float(np.mean([pin(v, y) for v, y in zip(arms[a], truth)]))  # noqa: B905
            row["cov80_" + a] = float(np.mean([coverage(v, y) for v, y in zip(arms[a], truth)]))  # noqa: B905
            if used == task.num_windows:
                row["sql_" + a] = float(
                    task.evaluation_summary([as_dataset(v) for v in arms[a]], model_name="x")["SQL"]
                )
        with open(OUT / "asissued.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        rel = lambda a: 100 * (row["pinball_" + a] / row["pinball_P"] - 1)  # noqa: B023, E731
        print(
            f"{name} ({used} of {task.num_windows} windows, context {B} blocks): quantile loss against past-only: oracle {rel('O'):+.1f}%, plug-in {rel('M'):+.1f}%, forecast history {rel('A'):+.1f}%, both {rel('D'):+.1f}%",
            flush=True,
        )
        print(
            "   80% coverage oracle/past-only/plug-in/forecast history/both: "
            + "/".join(f"{row['cov80_' + a]:.0f}" for a in "OPMAD")
            + (
                ";  official SQL O/P/M/A/D: " + "/".join(f"{row['sql_' + a]:.4f}" for a in "OPMAD")
                if "sql_O" in row
                else ""
            )
            + f"  ({row['seconds']} s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
