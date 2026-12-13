"""Check Table 1 with all issued forecasts, then all refit issues, after screening."""

import json
import os
import sys
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4] / "code/scripts/hospital_forecast_v2"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import DAYS, LEADS, OUT, PRETEST_END, load_cases, load_panel  # noqa: E402
from score import Panel, crps13  # noqa: E402

H, TREE = "large_c32768_none", "lgb_long_refit"
DAY = pd.Timedelta("1d")
START = pd.Timestamp(PRETEST_END) + DAY
assert PRETEST_END == "2025-05-31" and pd.Timestamp(DAYS["test"][0]) == START


def verify(lead, a):
    """Match the case ledger to the archived validation and refit logs."""
    c = load_cases(lead).query("eligible").reset_index(drop=True)
    test = c[c.split.eq("test")].reset_index(drop=True)
    offset = pd.Timedelta("16h30min") - lead * DAY
    assert (test.day + offset == test.issue).all()
    assert (pd.to_datetime(a["wall"][test["last"]]) + pd.Timedelta("30min") == test.issue).all()
    log = json.loads((OUT / f"trees_d{lead:02d}.json").read_text())
    static = log["lgb_long"]
    refit = log[TREE]
    valid = c[c.split.eq("validation") & c.usable]
    assert len(valid) == static["validation_cases"]
    assert valid.observed.sum() == static["validation_rows"]
    assert valid.day.max() + DAY <= test.issue.min()
    assert refit["trees"] == {p: d["best_iteration"] for p, d in static["quantiles"].items()}
    assert len(refit["blocks"]) == 13
    refit_date = []
    for i, block in enumerate(refit["blocks"]):
        day = START + 28 * i * DAY
        issue = day + offset
        assert pd.Timestamp(block["first_target_day"]) == day
        assert pd.Timestamp(block["refit_issue"]) == issue
        tr = c[c.day + DAY <= issue]
        assert tr.day.max() == pd.Timestamp(block["last_closed_target_day"])
        assert len(tr) == block["train_cases"] and tr.observed.sum() == block["train_rows"]
        assert test.day.between(day, day + 27 * DAY).sum() == block["forecast_cases"]
        refit_date.append(issue)
    assert valid.day.max() == pd.Timestamp(refit["blocks"][0]["last_closed_target_day"])
    idx = (test.day - START).dt.days // 28
    test["refit"] = pd.DatetimeIndex(refit_date)[idx]
    assert (test.refit <= test.issue).all()
    return test, valid.day.max().date()


def run():
    a, roster = load_panel()
    original = pd.read_csv(HERE.parents[1] / "analysis/pairs.csv")
    original = original[original.model.eq(H) & original.rival.eq(TREE)].set_index("lead")
    output = []
    for lead in LEADS:
        test, valid_end = verify(lead, a)
        full = Panel(test, a, roster)
        loss = {}
        for model in (H, TREE):
            q = np.load(OUT / f"forecasts/d{lead:02d}/{model}.npy", mmap_mode="r")
            assert q.shape == (*full.mask.shape, 13)
            loss[model] = crps13(full.y, q[full.mask].astype(float))
            assert np.isfinite(loss[model]).all()
        for rule in ("full", "issue", "refit"):
            keep = (test.day if rule == "full" else test[rule]).ge(START)
            cases = test[keep].reset_index(drop=True)
            panel = Panel(cases, a, roster)
            use = keep.to_numpy()[full.case]
            np.testing.assert_array_equal(full.y[use], panel.y)
            assert len(panel.sites) == 77
            h, t = loss[H][use], loss[TREE][use]
            s = panel.paired(h, t)
            if rule == "full":
                for key in ("change", "lo", "hi", "sites_better"):
                    assert abs(s[key] - original.loc[lead, key]) < 1e-7
            output.append(
                dict(
                    lead=lead,
                    rule=rule,
                    validation_and_first_fit_last_target=valid_end,
                    first_target=cases.day.min().date(),
                    first_issue=cases.issue.min().date(),
                    first_refit=cases.refit.min().date(),
                    dates=pd.Series(panel.day).nunique(),
                    sites=s["sites"],
                    site_days=panel.mask.any(axis=1).sum(),
                    slots=len(panel.y),
                    chronos_pct=panel.scaled(h),
                    refit_pct=panel.scaled(t),
                    reduction_pp=-s["change"],
                    lo_pp=-s["hi"],
                    hi_pp=-s["lo"],
                    sites_improved=s["sites_better"],
                    blocks=s["blocks"],
                    draws=s["draws"],
                )
            )
    results = pd.DataFrame(output)
    print(results.round(4).to_string(index=False))
    results.to_csv(HERE / "timing.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    run()
