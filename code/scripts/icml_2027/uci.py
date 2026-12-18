"""UCI ElectricityLoadDiagrams20112014, doi:10.24432/C58C86, CC BY 4.0."""

import hashlib
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from split import sha


def load(final=False):
    p = Path(os.environ.get("UCI_ZIP", "/tmp/icml-iv-public/uci.zip"))
    with p.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "f6c4d0e0df12ecdb9ea008dd6eef3518adb52c559d04a9bac2e1b81dcfc8d4e1"
        )
    dates = pd.date_range("2012-01-01", "2014-12-31" if final else "2013-12-30")
    with ZipFile(p) as z, z.open("LD2011_2014.txt") as f:
        h = pd.read_csv(
            f,
            sep=";",
            decimal=",",
            skiprows=range(1, 365 * 96 + 1),
            nrows=len(dates) * 96,
            index_col=0,
        )
    assert pd.to_datetime(h.index).equals(
        pd.date_range("2012-01-01 00:15", periods=96 * len(dates), freq="15min")
    )
    assert np.isfinite(h.to_numpy()).all() and h.to_numpy().min() >= 0
    y = h.to_numpy().reshape(len(dates), 48, 2, -1).mean(2).transpose(0, 2, 1)
    local = pd.date_range(dates[0], periods=len(dates) + 1, tz="Europe/Lisbon")
    active = (local[1:] - local[:-1]) == pd.Timedelta(days=1)
    ok = np.flatnonzero(y[:90][active[:90]].sum((0, 2)) > 0)
    order = sorted(ok, key=lambda j: sha(h.columns[j]))
    assert len(order) == 323
    if not final:
        order = order[:64]
    y = y[:, order]
    y[~active] = np.nan
    first = pd.Timestamp("2014-01-01" if final else "2013-01-01")
    return dates, y, np.arange(len(order)), active, first
