"""Cross-check the additional report against the underlying computations."""

from pathlib import Path

import numpy as np
import pandas as pd
import pypdf

OUT = Path(__file__).resolve().parent
A = OUT.parent
E = A / "electrification"


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=0.0051)


def validate():
    t = pd.read_csv(E / "acute.csv")
    c = pd.read_csv(E / "acute_capacity.csv").query("pf==1")
    s = pd.read_csv(E / "storage.csv")
    for y, inc, lower, upper, saving in [
        (2024, 2.20, 1.71, 2.33, 0.86),
        (2025, 2.03, 1.57, 2.45, 0.88),
    ]:
        u = t[(t.year == y) & (t.scenario == "joint")]
        assert len(u) == 6 and u.cold_day.all() and u.label.nunique() == 6
        assert t.query("year==@y and scenario=='observed'").cold_day.sum() == 3
        close(u[["extra", "lower_extra", "upper_extra"]].median(), [inc, lower, upper])
        close(s[(s.year == y) & (s.hours == 6)].saving.median(), saving)
        assert np.all(
            c.query("year==@y and scenario=='joint'")[["eligible", "new", "even_minimum"]].to_numpy()
            == 4
        )
        assert c.query("year==@y and scenario=='retire only'").even_minimum.item() == 0
        assert c.query("year==@y and scenario=='lower case retain CHP'").new.item() == (
            2 if y == 2024 else 1
        )
    assert (t.lower <= t.peak + 1e-5).all() and (t.upper >= t.peak - 1e-5).all()
    for suffix in ("", "_earlier"):
        rows = pd.read_csv(OUT / f"time_pairs{suffix}.csv")
        p = rows[
            (rows.reference == "calendar")
            & (rows.metric == "time_crps_h")
            & (rows.group == "acute")
        ].set_index("weather")
        assert p.loc["all", "lower"] == 11 and p.loc["all", "joint_hi"] < 0
        assert p.loc["hot afternoon", "trust_max"] < 0 and p.loc["hot afternoon", "block_max"] < 0
        assert p.loc["hot afternoon", "joint_hi"] > 0
    bench = pd.read_csv(OUT / "benchmark.csv")
    assert len(bench) == 8
    assert (bench.lo.iloc[1:] > 0).all()
    assert bench.crps.iloc[4] < bench.crps.iloc[5]
    assert len(pypdf.PdfReader(A / "analysis.pdf").pages) == 4
    log = (A / "analysis.log").read_text()
    assert "Warning" not in log and "Overfull" not in log
    print("Verified energy scenarios, forecast timing, all eight comparisons and four PDF pages.")


if __name__ == "__main__":
    validate()
