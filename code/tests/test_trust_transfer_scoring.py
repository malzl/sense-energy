"""Held-out trust metrics must compare the same sites, periods and physical hardware."""

import numpy as np
import pandas as pd
import pytest

from sense_energy.analysis.trust_transfer import model_confidence_set, score_transfer


def inputs():
    # Clock change includes two distinct 01:00 hours on the second day.
    index = pd.date_range(
        "2025-10-25", "2025-10-27", tz="Europe/London", inclusive="left", freq="30min"
    ).tz_convert("UTC")
    y = pd.DataFrame(1.0, index=index, columns=["a", "b", "c"])
    y["b"] = 10.0
    y["c"] = 2.0
    for offset in [0, 48]:
        y.iloc[offset + 2, 0] = 9.0
        y.iloc[offset + 8, 1] = 20.0
        y.iloc[offset + 10, 1] = 20.0
    site = pd.Series(dict(a="many", b="many", c="one"))
    power = pd.Series(dict(a=0.4, b=2.0, c=0.4))
    return y, site, power


def test_peak_coincidence_ties_dst_common_cells_and_bootstrap():
    y, site, power = inputs()
    # An unseen peak in one member invalidates a whole trust-day even if the
    # other member's load is observed at that slot. Site nMAE can still score.
    y.iloc[3, 0] = np.nan
    forecasts = {"profile_2w": y.fillna(1), "gbm_2w": y.fillna(1) * 1.1}
    peak = pd.DataFrame(
        [
            dict(trust=tr, day=pd.Timestamp(d), method="peak_2w", peak_kw=peak_kw, peak_slot=s)
            for d in ["2025-10-25", "2025-10-26"]
            for tr, peak_kw, s in [("many", 21, 10), ("one", 2, 0)]
        ]
    )
    got = score_transfer(y, forecasts, site, {}, power, split="test", direct_peaks=peak)
    dates = got["coverage"].set_index(["day", "trust"])
    assert not dates.loc["2025-10-25", "many"].scored
    assert dates.loc["2025-10-26", "many"].expected_slots == 50
    assert dates.loc["2025-10-26", "many"].scored
    p = got["trust_days"].query("trust == 'many' and route=='direct'").iloc[0]
    assert p.actual_peak_kw == 21  # 9 + 20 would incorrectly sum the individual maxima
    assert p.actual_first_peak_slot == 8 and p.actual_tied_slots == 2
    assert p.timing_abs_error_hours == 0  # forecast hit the other tied peak
    flat = got["trust_scores"].query("trust=='one'").iloc[0]
    assert flat.timing_days == 0 and np.isnan(flat.timing_mae_hours)
    site_s = got["site_scores"].query("method == 'profile_2w'").set_index("site")
    assert site_s.loc["b", "observed_slots"] == 98
    assert site_s.loc["a", "observed_slots"] == 97
    assert site_s.loc["a", "battery_days"] == 1
    assert np.allclose(site_s.achieved_cut_kw, site_s.perfect_cut_kw, atol=1e-7)
    pair = got["paired"].query("scope == 'all' and metric == 'site_nmae_pct'").iloc[0]
    assert pair.method == "gbm_2w" and pair.reference == "profile_2w"
    assert pair.difference == pytest.approx(10)
    assert np.allclose([pair.lo, pair.hi], [10, 10])
    multi = got["summary"].query("scope=='multi_site_trusts' and metric=='peak_mae_kw'")
    assert (multi.trusts == 1).all() and multi.lo.isna().all()


def test_missing_direct_peak_and_joint_point_mask_preserve_site_scores():
    y, site, power = inputs()
    f = y.copy()
    f.iloc[1, 2] = np.nan
    peak = pd.DataFrame(
        [dict(trust="many", day="2025-10-26", method="peak", peak_kw=21.0, peak_slot=30)]
    )
    got = score_transfer(
        y, {"profile": y, "gbm": f}, site, {}, power, split="test", direct_peaks=peak
    )
    scores = got["site_scores"].set_index(["site", "method"])
    assert scores.loc[("c", "profile"), "observed_slots"] == 97
    assert scores.loc[("b", "gbm"), "observed_slots"] == 98
    assert got["trust_scores"].trust.unique().tolist() == ["many"]
    assert (got["trust_scores"].trust_days == 1).all()
    assert got["trust_days"].query("route=='direct'").timing_abs_error_hours.item() == 10


def test_partial_grid_cannot_score_day_and_site_nmae_is_equal_weighted():
    y, site, power = inputs()
    y = y.iloc[:4].copy()
    f = y.copy()
    f["a"] *= 2
    got = score_transfer(y, {"simple": f}, site, {}, power, split="test")
    s = got["summary"].query("scope=='all' and metric=='site_nmae_pct'").iloc[0]
    assert s.estimate == pytest.approx(100 / 3)
    assert got["trust_days"].empty and got["battery_days"].empty
    assert (got["site_scores"].observed_slots == 4).all()


def test_model_confidence_set_retains_best_and_eliminates_dominated_model():
    rows = []
    for t_idx in range(10):
        tr = f"T{t_idx}"
        rows.append(
            dict(site=f"s{t_idx}", trust=tr, method="good", site_nmae_pct=10.0 + 0.1 * t_idx)
        )
        rows.append(
            dict(site=f"s{t_idx}", trust=tr, method="close", site_nmae_pct=10.05 + 0.1 * t_idx)
        )
        rows.append(
            dict(site=f"s{t_idx}", trust=tr, method="bad", site_nmae_pct=22.0 + 0.1 * t_idx)
        )
    mcs = model_confidence_set(pd.DataFrame(rows), ["good", "close", "bad"]).set_index("method")
    assert mcs.loc["good", "in_mcs_95"]
    assert not mcs.loc["bad", "in_mcs_95"]
