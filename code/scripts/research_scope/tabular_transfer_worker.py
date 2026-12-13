"""Run one frozen tabular regressor locally on the prepared held-out-trust folds."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

OUT = Path("code/reports/tabular_transfer")
SEED = 20261126
CHUNK = 1024


def kumo_table(x, device):
    import sdm

    frame = pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])])
    return sdm.TableTensor.from_pandas(frame, dict.fromkeys(frame, "numerical"), device=device)


def run(name, device, windows, dest=OUT):
    torch.set_num_threads(2)
    if name == "kumo":
        from sdm.models import KumoTabular

        model = KumoTabular(task="regression", size="small", device=device)

    for weeks in windows:
        path = dest / f"{weeks}w"
        folds = sorted(path.glob("fold_*.npz"))
        if not folds:
            raise FileNotFoundError(f"No prepared folds in {path}")
        for file in folds:
            key = f"{name}_{file.stem}"
            output = path / f"{key}.npy"
            stamp = path / f"{key}.sha256"
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            if name == "causilo":
                digest += "-1.5-light-cached"
            if output.exists() and stamp.exists() and stamp.read_text() == digest:
                continue
            with np.load(file) as data:
                x, y, query = data["x"], data["y"], data["query"]
            torch.manual_seed(SEED)
            if name == "causilo":
                from causilo import CausiloRegressor

                model = CausiloRegressor(
                    model_version="1.5",
                    n_estimators=1,
                    random_state=SEED,
                    use_kv_cache=True,
                    device=device,
                )
                model.fit(x, y)
            else:
                table = kumo_table(np.column_stack([x, y]), device)
                target = f"x{x.shape[1]}"
                model.fit(x=table.drop_columns(target), y=table[:, target], num_estimators=1)
            predictions = []
            for start in range(0, len(query), CHUNK):
                batch = query[start : start + CHUNK]
                if name == "causilo":
                    median = model.predict(batch, output_type="median")
                else:
                    q = model.predict(kumo_table(batch, device))
                    median = q["q500"].to_pandas().to_numpy().ravel()
                predictions.append(median)
            result = np.concatenate(predictions)
            if result.shape != (len(query),) or not np.isfinite(result).all():
                raise ValueError(f"Invalid predictions for {file}")
            tmp = output.with_suffix(".partial.npy")
            np.save(tmp, result)
            tmp.replace(output)
            stamp.write_text(digest)
            if name == "kumo":
                model.clear()
            print(f"{weeks} weeks, {file.stem}, {len(result):,} forecasts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["causilo", "kumo"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weeks", type=int, nargs="+", choices=[2, 6, 12], default=[2, 6, 12])
    parser.add_argument("--thermal", action="store_true")
    args = parser.parse_args()
    run(
        args.model,
        args.device,
        args.weeks,
        OUT.parent / "thermal_weather/tabular_transfer" if args.thermal else OUT,
    )
