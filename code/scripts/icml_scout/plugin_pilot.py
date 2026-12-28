# ruff: noqa: B023, E731
"""Public pilot: a covariate whose future is not known has to be forecast. What should a frozen model do with that forecast?

Rule fixed before the first run (25 December 2026). Model: Chronos-2, frozen, official fev-bench windows.
Tasks: fev-bench tasks that hand the model realised weather as a known-future covariate.
Arms, all with the true covariate history:
  O  oracle: true future covariate values (what the benchmark does; not available in use)
  P  past only: no future values
  M  plug-in: the model's own median forecast of the covariates, passed as if known
  R  reliability weighted: Q_P + rho(h) (Q_M - Q_P), rho(h) = slope of the realised on the forecast covariate anomaly
     in three back-tests that end before the forecast issue (no target outcome is used); anomaly = minus seasonal naive
  X  mixture of P and M with weight rho(h)
The problem exists if M is no better than P, or loses at least ten points of 80 % coverage against P.
The remedy works if R or X beats both P and M on the official SQL.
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
import datasets  # noqa: E402
import fev  # noqa: E402
from chronos import Chronos2Pipeline  # noqa: E402

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--autogluon--fev_datasets/snapshots/d3e7e720f4158eab03ebcb021f1cce779cd92acc"
)
YAML = Path(os.environ["FEV_TASKS_YAML"])
OUT = Path(__file__).resolve().parents[3] / "results/experiments/icml_scout/trust_screen"
Q = [str(round(x, 1)) for x in np.arange(0.1, 0.91, 0.1)]
LEV = np.array([float(x) for x in Q])
BLOCKS = 4


def to_arrays(fdf, window, targets):
    pred = fev.utils.convert_forecast_df_to_predictions(
        fdf, horizon=window.horizon, quantile_levels=[float(q) for q in Q], target_columns=targets
    )
    out = {}
    for k in pred.keys():  # noqa: SIM118
        d = pred[k].with_format("numpy")
        out[k] = (
            np.stack([np.asarray(v, "f8") for v in d["predictions"]]),
            np.stack([np.stack([np.asarray(v, "f8") for v in d[q]]) for q in Q], -1),
        )
    return out


def as_dataset(a):
    return datasets.DatasetDict(
        {
            k: datasets.Dataset.from_dict(
                {"predictions": list(p), **{q: list(qq[..., j]) for j, q in enumerate(Q)}}
            )
            for k, (p, qq) in a.items()
        }
    )


def blend(aP, aM, rho):
    """rho [h] -> quantile-space blend."""
    return {
        k: (
            aP[k][0] + rho[None, :] * (aM[k][0] - aP[k][0]),
            np.sort(aP[k][1] + rho[None, :, None] * (aM[k][1] - aP[k][1]), -1),
        )
        for k in aP
    }


def mixture(aP, aM, rho):
    out = {}
    for k in aP:
        qp, qm = aP[k][1], aM[k][1]
        res = np.empty_like(qp)
        for i in range(qp.shape[0]):
            for h in range(qp.shape[1]):
                a, b, w = qp[i, h], qm[i, h], float(np.clip(rho[h], 0, 1))
                grid = np.sort(np.concatenate([a, b]))
                cdf = (1 - w) * np.interp(grid, a, LEV, left=0.0, right=1.0) + w * np.interp(
                    grid, b, LEV, left=0.0, right=1.0
                )
                res[i, h] = np.interp(LEV, cdf, grid)
        out[k] = (aP[k][0] + np.clip(rho, 0, 1)[None, :] * (aM[k][0] - aP[k][0]), np.sort(res, -1))
    return out


def coverage(a, y):
    hit = n = 0
    for k in a:
        ok = np.isfinite(y[k])
        hit += ((y[k] >= a[k][1][..., 0]) & (y[k] <= a[k][1][..., -1]) & ok).sum()
        n += ok.sum()  # noqa: E702
    return 100 * hit / max(n, 1)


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
        s = int(cfg.get("seasonality", 1))
        H = task.horizon  # noqa: E702
        arms = {a: [] for a in "OPMRX"}
        truth = []
        rhos = []  # noqa: E702
        for window in task.iter_windows():
            past, future, targets = pipe._fev_window_to_df(window, as_univariate=False)
            idc, tsc = window.id_column, window.timestamp_column
            kw = dict(
                id_column=idc,
                timestamp_column=tsc,
                prediction_length=H,
                quantile_levels=[float(q) for q in Q],
                batch_size=64,
            )
            aO = to_arrays(
                pipe.predict_df(past, future_df=future, target=targets, **kw), window, targets
            )
            aP = to_arrays(pipe.predict_df(past, target=targets, **kw), window, targets)
            # the model's own forecast of the covariates, from their history alone
            cf = pipe.predict_df(past[[idc, tsc] + K], target=K, **kw)
            wide = cf.pivot_table(
                index=[idc, tsc], columns="target_name", values="0.5", aggfunc="first"
            ).reset_index()
            fhat = future[[idc, tsc]].merge(wide, on=[idc, tsc], how="left")
            for c in future.columns:
                if c not in fhat.columns:
                    fhat[c] = future[c].to_numpy()
            aM = to_arrays(
                pipe.predict_df(past, future_df=fhat[future.columns], target=targets, **kw),
                window,
                targets,
            )
            # reliability by lead from three back-tests that end before the issue (covariates only)
            num = np.zeros(H)
            den = np.zeros(H)  # noqa: E702
            g = past.groupby(idc, sort=False)
            for b in (1, 2, 3):
                head = g.head(-b * H)
                tail = g.tail(b * H).groupby(idc, sort=False).head(H)
                if len(head) == 0 or head.groupby(idc).size().min() < max(4 * s, 32):
                    continue
                bf = pipe.predict_df(head[[idc, tsc] + K], target=K, **kw)
                for c in K:
                    f = (
                        bf[bf["target_name"] == c]
                        .sort_values([idc, tsc])
                        .groupby(idc, sort=False)["0.5"]
                        .apply(lambda v: v.to_numpy()[:H])
                    )  # noqa: B023
                    y = (
                        tail.sort_values([idc, tsc])
                        .groupby(idc, sort=False)[c]
                        .apply(lambda v: v.to_numpy("f8")[:H])
                    )  # noqa: B023
                    last = (
                        head.sort_values([idc, tsc])
                        .groupby(idc, sort=False)[c]
                        .apply(lambda v: v.to_numpy("f8")[-s:])
                    )  # noqa: B023
                    for i in f.index:
                        if len(f[i]) < H or len(y[i]) < H:
                            continue
                        ref = np.resize(last[i], H)
                        sd = np.nanstd(last[i]) + 1e-9  # noqa: E702
                        fa, ya = (f[i] - ref) / sd, (y[i] - ref) / sd
                        ok = np.isfinite(fa) & np.isfinite(ya)
                        num[ok] += (fa * ya)[ok]
                        den[ok] += (fa * fa)[ok]  # noqa: E702
            edges = np.linspace(0, H, BLOCKS + 1).astype(int)
            rho = np.ones(H)
            for j in range(BLOCKS):
                sl = slice(edges[j], edges[j + 1])
                rho[sl] = (
                    np.clip(num[sl].sum() / den[sl].sum(), 0.0, 1.0) if den[sl].sum() > 0 else 0.5
                )
            rhos.append(rho[edges[:-1]].tolist())
            gt = window.get_ground_truth().with_format("numpy")
            truth.append({k: np.stack([np.asarray(v, "f8") for v in gt[k]]) for k in aO})
            for a, v in zip("OPMRX", (aO, aP, aM, blend(aP, aM, rho), mixture(aP, aM, rho))):  # noqa: B905
                arms[a].append(v)
        row = dict(
            task=name,
            windows=len(truth),
            horizon=H,
            covariates=K,
            rho_by_block=np.mean(rhos, 0).round(3).tolist(),
            seconds=round(time.time() - t0, 1),
        )
        for a in "OPMRX":
            row["sql_" + a] = float(
                task.evaluation_summary([as_dataset(v) for v in arms[a]], model_name="x")["SQL"]
            )
            row["cov80_" + a] = float(np.mean([coverage(v, y) for v, y in zip(arms[a], truth)]))  # noqa: B905
        with open(OUT / "plugin.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        gain = lambda a: (
            100 * (row["sql_P"] - row["sql_" + a]) / (row["sql_P"] - row["sql_O"])
            if row["sql_P"] != row["sql_O"]
            else float("nan")
        )  # noqa: B023, E731
        print(
            f"{name}: SQL oracle {row['sql_O']:.4f} | past only {row['sql_P']:.4f} | plug-in {row['sql_M']:.4f} | reliability weighted {row['sql_R']:.4f} | mixture {row['sql_X']:.4f}",
            flush=True,
        )
        print(
            f"   share of the oracle gain recovered: plug-in {gain('M'):.0f}%, weighted {gain('R'):.0f}%, mixture {gain('X'):.0f}%;  80% coverage O/P/M/R/X: "
            + "/".join(f"{row['cov80_' + a]:.0f}" for a in "OPMRX")
            + f";  rho by lead block {row['rho_by_block']}  ({row['seconds']} s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
