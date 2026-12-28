"""Export an anonymous review archive with aggregate comparisons and sources."""

import ast
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from dates import DEST

HERE = Path(__file__).resolve().parent


def export():
    d = pd.read_csv(DEST / "dates.csv").query("target=='power' and forecast.str.startswith('timesfm-')")
    o = pd.read_csv(DEST / "opposite.csv")
    keys = ["forecast", "query"]
    a = d[keys + ["changes", "changes_rank", "changes_n", "strict_rank", "residual_changes"]]
    b = o[o.target == "power"][keys + ["all_rank", "phase", "weekday_rank"]]
    c = o[o.target == "speed"][keys + ["all_rank"]].rename(columns={"all_rank": "speed_rank"})
    t = a.merge(b, on=keys, validate="1:1").merge(c, on=keys, validate="1:1")
    t = t.rename(columns={"changes": "correlation", "changes_rank": "rank",
                          "changes_n": "candidates", "all_rank": "opposite_rank"})
    model, variant, hours = t.pop("forecast").str.rsplit("-", n=2, expand=True).values.T
    names = {"timesfm-2.5": "TimesFM 2.5", "timesfm-3": "TimesFM 3"}
    labels = {"r3": "Repeated", "raw": "Direct", "t10": "Original"}
    t.insert(0, "hours", hours.astype(int))
    t.insert(0, "variant", [labels[v] for v in variant])
    t.insert(0, "model", [names[m] for m in model])
    assert len(t) == 2 * 3 * 5 * 21 and not t.isna().any().any()
    t.to_csv(DEST / "queries.csv", index=False, float_format="%.9g")


def functions(path, names):
    source = path.read_text()
    return "\n\n".join(ast.get_source_segment(source, node) for node in ast.parse(source).body
                        if isinstance(node, ast.FunctionDef) and node.name in names)


def source():
    # Extract only the reader and model wrappers needed for public inference.
    observed = HERE.parent / "observed"
    setup = '''import gc
import os
import sys
import time
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from dates import BASE, DATA as SNAPSHOT
DATA = SNAPSHOT / "kdd_cup_2022"
HUB = Path.home() / ".cache/huggingface/hub"
DECILES = np.arange(1,10) / 10
DEST = BASE / "recall"
'''
    fns = functions(observed / "kdd.py", {"aggr", "forecaster", "load"})
    body = (HERE.parent / "recall/wind.py").read_text().split("def pack():", 1)[1]
    body = body.replace(' if model.startswith("timesfm-") else make_model(model)', '')
    # Discard the original progress line. It calculated a provisional
    # correlation before handling missing blocks in the date evaluation.
    body = body.split("                p = q[..., 4]")[0] + '''                print(path.name, round(time.monotonic() - t, 1), flush=True)
        del predict
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run()
'''
    body = body.replace('    run()\n', '''    DEST.mkdir(parents=True, exist_ok=True)
    assert sys.argv[1:] == ["timesfm-2.5", "timesfm-3"]
    run()
''')
    return setup + "\n" + fns + "\n\ndef pack():" + body


def archive():
    export()
    saved = {k: (DEST / k).read_bytes() for k in ["queries.csv", "electricity.csv", "summary.csv",
                                                   "opposite_summary.csv"]}
    saved.update({k: (HERE / k).read_bytes() for k in ["REPORT.md", "review.py"]})
    for name in ["dates.py", "opposite.py"]:
        saved["source/" + name] = (HERE / name).read_bytes()
    saved["source/forecasts.py"] = source().encode()
    saved["source/README.md"] = (HERE / "SOURCE.md").read_bytes()
    dest = DEST / "wind_retrieval.zip"
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, value in saved.items():
            assert not re.search(rb"(/home/|/tmp/|[A-Za-z0-9._]+@[A-Za-z0-9.]+)", value)
            if name.endswith(".py"):
                compile(value, name, "exec")
            z.writestr(name, value)
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(dest) as z:
            z.extractall(tmp)
        subprocess.run([sys.executable, "-I", "-B", "review.py"], cwd=tmp, check=True)
    print(dest.name, dest.stat().st_size, "bytes")


if __name__ == "__main__":
    archive()
