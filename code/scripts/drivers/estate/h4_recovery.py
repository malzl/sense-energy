"""H4: how long do the forecasts take to absorb a level shift?

Hypothesis (stated before the test): after a structural break in a site's import (H3,
``breaks.csv``), the one-day-ahead errors of Chronos-3 Large (683 days of history) lean
towards the old level for a short while and return to their pre-break size within about a
week; a tree-based model that reads recent load behaves the same way. If errors return
within days, a break-detection layer has little to gain.

Data
* Main test year (1 June 2025 to 8 May 2026, a scheduled test day every 5 days plus holidays
  and heat or cold days): Chronos-3 Large, the tree-based model with calendar inputs
  (``lgb_q_calendar``) and the tree-based model with weather inputs (``lgb_q_weather``), one
  day ahead (``site_factors/site_days.parquet``: reading minus median forecast, % of the day's
  import).
* Second confirmation, daily over the whole record (March 2023 to May 2026, 91 sites): the
  day-ahead Chronos-2 forecast with and without IFS weather (``forecast_record``) and the
  weekly seasonal naive rule (repeats the same day a week earlier, so it must take exactly
  seven days: a check of the method).

Measure. For each break with at least 28 days of forecasts on both sides inside the forecast
window (days limited to the two segments the break joins, at most 8 weeks each way): the error turned in the direction of the break (positive = the forecast still sits
on the old level), minus its own mean over the 8 weeks before, divided by the size of the
break: the share of the break not yet absorbed (1 = forecast at the old level, 0 = absorbed).
And the ratio of the mean absolute error after to before. Days since the break are binned.
95% intervals: 3,999 draws of whole trusts. Breaks of at least 5% only.

Outputs: ``h4_events.parquet`` (break x day), ``h4_bins.csv``, ``h4_summary.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

PRE, POST = 56, 56
MIN_SIDE = 28
MIN_STEP = 5.0
BINS_TEST = [(0, 7), (8, 14), (15, 28), (29, 56)]
BINS_DAILY = [(0, 0), (1, 1), (2, 2), (3, 4), (5, 7), (8, 14), (15, 28), (29, 56)]
TEST = (pd.Timestamp("2025-06-01"), pd.Timestamp("2026-05-08"))
MODELS_TEST = {"Large": "Chronos-3 Large", "Tree": "tree, calendar", "Wtree": "tree, weather"}
MODELS_DAILY = {
    "chronos2_ifs": "Chronos-2 with IFS weather",
    "chronos2": "Chronos-2",
    "seasonal_naive": "weekly seasonal naive",
}


def test_days() -> pd.DataFrame:
    d = pd.read_parquet(c.EXPERIMENTS / "hospital_forecast/main/site_factors/site_days.parquet")
    long = d.melt(
        id_vars=["day", "site"],
        value_vars=[f"e_{k}" for k in MODELS_TEST],
        var_name="model",
        value_name="e",
    )
    long["model"] = long["model"].str[2:]
    return long.rename(columns={"site": "site_code"})


def daily_days() -> pd.DataFrame:
    d = pd.read_parquet(c.EXPERIMENTS / "forecast_record/site_days.parquet")
    d = d[d["model"].isin(MODELS_DAILY)]
    # reading minus forecast in % of the reading (bias_pct is forecast over reading minus one)
    return pd.DataFrame(
        {"day": d["day"], "site_code": d["site_code"], "model": d["model"], "e": -d["bias_pct"]}
    )


def events(br: pd.DataFrame, days: pd.DataFrame, window) -> pd.DataFrame:
    rows = []
    lo, hi = window
    for b in br.itertuples():
        if not (lo + pd.Timedelta(days=MIN_SIDE) <= b.date <= hi - pd.Timedelta(days=MIN_SIDE)):
            continue
        g = days[(days["site_code"] == b.site_code)]
        k = (g["day"] - b.date).dt.days
        # only days inside the two segments that the break joins
        lo_k, hi_k = -min(PRE, b.days_before), min(POST, b.days_after - 1)
        g = g[(k >= lo_k) & (k <= hi_k)].assign(k=k)
        if g.empty:
            continue
        sign = np.sign(b.change_pct)
        rows.append(
            g.assign(
                break_id=f"{b.site_code}|{b.date.date()}",
                kind=b.kind,
                trust_code=b.trust_code,
                step_pct=abs(b.change_pct),
                e_dir=sign * g["e"],
            )
        )
    if not rows:
        return pd.DataFrame()
    ev = pd.concat(rows, ignore_index=True)
    pre = (
        ev[ev["k"] < 0]
        .groupby(["break_id", "model"])
        .agg(
            pre_dir=("e_dir", "mean"),
            pre_abs=("e", lambda v: np.abs(v).mean()),
            pre_n=("e", "size"),
        )
    )
    ev = ev.merge(pre, on=["break_id", "model"])
    ev["unabsorbed"] = (ev["e_dir"] - ev["pre_dir"]) / ev["step_pct"]
    ev["abs_ratio"] = np.abs(ev["e"]) / ev["pre_abs"]
    return ev


def bin_table(ev: pd.DataFrame, bins, models) -> pd.DataFrame:
    rows = []
    for model in models:
        e = ev[(ev["model"] == model) & (ev["k"] >= 0)]
        for a, b in bins:
            part = e[(e["k"] >= a) & (e["k"] <= b)]
            per = part.groupby("break_id").agg(
                u=("unabsorbed", "mean"),
                ae=("e", lambda v: np.abs(v).mean()),
                pre_abs=("pre_abs", "first"),
                trust=("trust_code", "first"),
            )
            if per.empty:
                continue
            u, ae, pa = per["u"].to_numpy(), per["ae"].to_numpy(), per["pre_abs"].to_numpy()

            def stat_u(idx, u=u):
                return float(np.mean(u[idx]))

            def stat_r(idx, ae=ae, pa=pa):
                return float(np.sum(ae[idx]) / np.sum(pa[idx]))

            bu = c.trust_boot(stat_u, per["trust"])
            br_ = c.trust_boot(stat_r, per["trust"])
            rows.append(
                {
                    "model": model,
                    "from_day": a,
                    "to_day": b,
                    "breaks": len(per),
                    "trusts": per["trust"].nunique(),
                    "unabsorbed": stat_u(np.arange(len(per))),
                    "unabsorbed_lo": c.interval(bu)[0],
                    "unabsorbed_hi": c.interval(bu)[1],
                    "abs_ratio": stat_r(np.arange(len(per))),
                    "abs_ratio_lo": c.interval(br_)[0],
                    "abs_ratio_hi": c.interval(br_)[1],
                }
            )
    return pd.DataFrame(rows)


def first_normal(tab: pd.DataFrame, model: str) -> dict:
    """First bin from which every later bin's interval for the unabsorbed share includes 0
    and the interval for the error ratio includes 1."""
    t = tab[tab["model"] == model].sort_values("from_day")
    ok_u = (t["unabsorbed_lo"] <= 0) & (t["unabsorbed_hi"] >= 0)
    ok_r = t["abs_ratio_lo"] <= 1
    ok = (ok_u & ok_r).to_numpy()
    for i in range(len(ok)):
        if ok[i:].all():
            return {"from_day": int(t["from_day"].iloc[i]), "to_day": int(t["to_day"].iloc[i])}
    return {"from_day": None, "to_day": None}


def error_share(ev: pd.DataFrame, days: pd.DataFrame, model: str, horizon: int = 14) -> dict:
    """Share of all absolute error (in % points summed over site-days) that falls in the first
    ``horizon`` days after the breaks, and the excess over the pre-break error level."""
    d = days[days["model"] == model]
    total = np.abs(d["e"]).sum()
    e = ev[(ev["model"] == model) & (ev["k"] >= 0) & (ev["k"] < horizon)]
    e = e.drop_duplicates(["site_code", "day"])
    within = np.abs(e["e"]).sum()
    excess = (np.abs(e["e"]) - e["pre_abs"]).sum()
    return {
        "site_days_after_breaks": int(len(e)),
        "share_site_days_pct": 100 * len(e) / len(d),
        "share_abs_error_pct": 100 * within / total,
        "excess_share_pct": 100 * excess / total,
    }


def run() -> dict:
    br = pd.read_csv(c.OUT / "breaks.csv", parse_dates=["date"])
    br = br[br["abs_change_pct"] >= MIN_STEP]
    td = test_days()
    ev_t = events(br[br["site_code"].isin(td["site_code"].unique())], td, TEST)
    dd = daily_days()
    window = (dd["day"].min(), dd["day"].max())
    ev_d = events(br[br["site_code"].isin(dd["site_code"].unique())], dd, window)
    ev = pd.concat(
        [ev_t.assign(set="test year"), ev_d.assign(set="daily record")], ignore_index=True
    )
    ev.to_parquet(c.OUT / "h4_events.parquet", index=False)
    tab = pd.concat(
        [
            bin_table(ev_t, BINS_TEST, MODELS_TEST).assign(set="test year"),
            bin_table(ev_d, BINS_DAILY, MODELS_DAILY).assign(set="daily record"),
            bin_table(ev_t[ev_t["kind"] == "shift"], BINS_TEST, MODELS_TEST).assign(
                set="test year, persistent shifts"
            ),
            bin_table(ev_d[ev_d["kind"] == "shift"], BINS_DAILY, MODELS_DAILY).assign(
                set="daily record, persistent shifts"
            ),
        ],
        ignore_index=True,
    )
    tab.to_csv(c.OUT / "h4_bins.csv", index=False)
    summary = {
        "min_step_pct": MIN_STEP,
        "test_year_breaks": int(ev_t["break_id"].nunique()) if len(ev_t) else 0,
        "test_year_trusts": int(ev_t["trust_code"].nunique()) if len(ev_t) else 0,
        "daily_breaks": int(ev_d["break_id"].nunique()) if len(ev_d) else 0,
        "daily_trusts": int(ev_d["trust_code"].nunique()) if len(ev_d) else 0,
        "normal_from": {
            m: first_normal(tab[tab["set"] == s], m)
            for s, ms in (("test year", MODELS_TEST), ("daily record", MODELS_DAILY))
            for m in ms
        },
        "test_year_kinds": ev_t.drop_duplicates("break_id")["kind"].value_counts().to_dict(),
        "daily_kinds": ev_d.drop_duplicates("break_id")["kind"].value_counts().to_dict(),
        "test_year_step_median_pct": float(ev_t.drop_duplicates("break_id")["step_pct"].median()),
        "daily_step_median_pct": float(ev_d.drop_duplicates("break_id")["step_pct"].median()),
        "error_share_14d": {m: error_share(ev_d, dd, m) for m in MODELS_DAILY},
        "error_share_14d_test": {m: error_share(ev_t, td, m) for m in MODELS_TEST},
    }
    (c.OUT / "h4_summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(tab.round(3).to_string())
    print(json.dumps(summary, indent=1, default=float))
    return summary


if __name__ == "__main__":
    run()
