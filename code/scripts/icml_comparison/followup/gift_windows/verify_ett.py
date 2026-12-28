"""Verify every retained hourly ETT1 forecast against official GluonTS windows."""

import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import requests
from gluonts.dataset.split import split
from sample import OUT, URL


def verify(file=None):
    rows = pd.read_csv(OUT / "index.csv").query("dataset=='ett1' and freq=='H'")
    path = rows.path.iloc[0]
    if file is None:
        reply = requests.get(URL + path, timeout=30)
        reply.raise_for_status()
        data = reply.content
    else:
        data = Path(file).read_bytes()
    assert rows.sha256.eq(sha256(data).hexdigest()).all()
    tbl = pa.ipc.open_stream(data).read_all()
    raw = np.array(tbl["target"][0].as_py(), dtype="f")
    real = [dict(target=raw, start=pd.Period(tbl["start"][0].as_py(), freq="h"))]
    count = 0
    for task in rows.itertuples():
        h, w = task.horizon, task.windows
        _, test = split(real, offset=-w * h)
        pairs = list(test.generate_instances(prediction_length=h, windows=w, distance=h))
        with np.load(OUT / f"{task.id:03d}.npz") as f:
            for i, col in enumerate(f["column"]):
                a, b = pairs[f["window"][i]]
                np.testing.assert_array_equal(f["x"][i], a["target"][col, -512:])
                np.testing.assert_array_equal(f["y"][i], b["target"][col])
                count += 1
    assert count == 113
    print(count, "real ETT windows checked against GluonTS")


if __name__ == "__main__":
    verify(*sys.argv[1:])
