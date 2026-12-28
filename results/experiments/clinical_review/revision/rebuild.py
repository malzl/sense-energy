"""Rebuild without writing to the archived benchmark. Fail on any input drift."""

import tempfile
from pathlib import Path

import build_panel
import numpy as np
import pandas as pd
from common import LEADS, OUT

with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
    target = Path(tmp)
    build_panel.OUT = target
    build_panel.main()
    pd.testing.assert_frame_equal(
        pd.read_csv(OUT / "roster.csv"), pd.read_csv(target / "roster.csv")
    )
    with np.load(OUT / "panel.npz") as prev, np.load(target / "panel.npz") as fresh:
        assert set(prev) == set(fresh)
        for k in prev:
            np.testing.assert_array_equal(prev[k], fresh[k], err_msg=k)
    for lead in LEADS:
        p = f"cases/d{lead:02d}.parquet"
        pd.testing.assert_frame_equal(pd.read_parquet(OUT / p), pd.read_parquet(target / p))
    print("MATCH", LEADS)
    (Path(__file__).parent / "private").mkdir(exist_ok=True)
    (Path(__file__).parent / "private/rebuilt.json").write_bytes(
        (target / "ledger.json").read_bytes()
    )
