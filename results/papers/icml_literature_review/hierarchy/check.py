"""Cross-check the archived pilot dates and the aggregate tables for this note."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
src = HERE.parents[3] / "results/experiments/icml_scout/tomography"
old = pd.read_parquet(
    src / "scores_trust_base_c8192.parquet", columns=["trust", "day"]
).drop_duplicates()
trust = pd.read_parquet(src / "cache/base_c8192_test_trust/cases.parquet").sort_values(
    ["trust", "day"]
)
site = pd.read_parquet(src / "cache/base_c8192_test/cases.parquet", columns=["day", "clock_change"])
# See tomo_trust.py. The last donor is the complete trust-day preceding the target in this table.
trust["previous_end"] = trust.groupby("trust")["first"].shift(1) + 47
trust["unfinished"] = trust.previous_end > trust["last"]
trust["clock"] = trust.day.isin(site[site.clock_change].day)
eligible = trust[~trust.clock].copy()
available = eligible.groupby("trust")["first"].shift(64) + 47 <= eligible["last"]
latest = eligible.groupby("trust")["first"].shift(1) + 47
# Only one calendar day can straddle the issue time. In that case 65 previous dates are needed.
eligible["ok"] = available & (
    (latest <= eligible["last"]) | (eligible.groupby("trust").cumcount() >= 65)
)
assert eligible.ok.sum() == 1491
old = old.merge(trust, on=["trust", "day"], validate="one_to_one").merge(
    eligible[["trust", "day", "ok"]], how="left", validate="one_to_one"
)
print(
    "Archived pilot, with unfinished donors, with corrected eligibility",
    len(old),
    old.unfinished.sum(),
    old.ok.sum(),
)
assert (len(old), old.unfinished.sum(), old.ok.sum()) == (756, 688, 744)

t = pd.read_csv(HERE / "trust_comparisons.csv")
s = pd.read_csv(HERE / "site_comparisons.csv")
d = pd.read_csv(HERE / "description.csv")
m = pd.read_csv(HERE / "meter.csv")
dec = pd.read_csv(HERE / "decomposition.csv")
for df in (t, s):
    keys = ["baseline", "alternative", "metric"]
    assert not df.duplicated(keys + ["size"]).any()
    assert np.isfinite(df.loc[:, ["before", "after", "change", "lo", "hi"]].values).all()
    pct = df[df.change_units.eq("percent")]
    np.testing.assert_allclose(pct.change, 100 * (pct.after / pct.before - 1), atol=0.00006)
    overall = df[df["size"] == "all"].set_index(keys).sort_index()
    strata = df[df["size"] != "all"].groupby(keys)[["cases", "units"]].sum().sort_index()
    pd.testing.assert_frame_equal(overall[["cases", "units"]], strata)
assert d[d["size"] == "all"].cases.item() == len(eligible) == 2269
assert m.query("method=='recent' & subset=='all' & metric=='relative_gap'").sites_better.item() == 5
assert (
    t.query("size=='all' and baseline=='sum_short' and metric=='relative_gap'").negative.item()
    == 12
)
np.testing.assert_allclose(
    dec.query("sample=='all' and measure=='from_sites'")["mean"].item(),
    d[d["size"] == "all"].relative_gap.item(),
    rtol=1e-6,
)
print("All table checks passed")
