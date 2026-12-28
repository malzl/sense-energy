"""One comparison from the table of all comparisons (practice/factors.py): both benefits, the bias and its two factors.

    one("bias", study="domains", src="uci", model="t0", trained="early", setting="selected")
"""

from pathlib import Path

import numpy as np
import pandas as pd

TABLES = Path(__file__).resolve().parent / "practice/tables"
ALL = pd.read_csv(TABLES / "factors.csv")


def pick(d, **keys):
    """Rows with these keys. The two forecasts differ in their origin unless `axis` names a context length."""
    keys = {"axis": "origin"} | keys
    return d[np.logical_and.reduce([d[k] == v for k, v in keys.items()])]


def one(metric, d=ALL, **keys):
    """Value and 95% interval of a metric for the single comparison with these keys."""
    q = pick(d, **keys)
    assert len(q) == 1, (keys, len(q))
    r = q.iloc[0]
    return pd.Series({"value": r[metric], "lo": r[f"{metric}_lo"], "hi": r[f"{metric}_hi"]})


def fixed():
    """The 5,600 settings of the comparison across models with a fixed rate and number of passes, and two adapter ranks."""
    return pd.read_csv(TABLES / "factors_grid.csv.gz")


def shares():
    """Bias by the share of dates trained at 16:30, the other dates at midnight (practice/shares.py)."""
    return pd.concat([pd.read_csv(TABLES / f"shares_{s}.csv") for s in ("sense", "uci")], ignore_index=True)


def compared():
    """The 40 comparisons in the appendix figure of the two factors: every study with one budget, for models trained at the earlier origin."""
    parts = [("domains", "selected"), ("main", None), ("default", None), ("chronos2", None), ("confirm", "all"), ("trees", None), ("library", None)]
    out = []
    for study, setting in parts:
        v = pick(ALL, study=study, trained="early", **({"setting": setting} if setting else {}))
        out.append(v[v.passes == 8] if study == "confirm" else v)
    return pd.concat(out)
