"""Reproduce Supplementary Table 6 and Supplementary Data 1 from aggregate TreeSHAP results."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
S = HERE / "shap"
GROUPS = {
    "Meter history": "Meter history",
    "Clock and weekday": "Time of day and weekday",
    "Holiday indicators": "Bank holiday indicators",
    "Earlier holiday imports": "Earlier bank holiday ratio",
    "Temperature": "Temperature",
}
SUBSETS = ["All", "Ordinary weekday", "Weekend", "Bank holiday", "Cold", "Middle", "Hot"]
PREDICTORS = {
    "lead_halfhours": "Forecast lead in half-hours",
    "last_reading": "Most recent import at issue",
    "mean_last_6h": "Mean import over the preceding six hours",
    "mean_last_day": "Mean import over the preceding 24 hours",
    "log_level": "Logarithm of one plus the mean import over the preceding week",
    "daily_lag_1": "Most recent available import at the target half-hour of the day",
    "daily_lag_2": "Second most recent available import at the target half-hour of the day",
    "clock_sin": "Time of day (sine)",
    "clock_cos": "Time of day (cosine)",
    "weekday_sin": "Day of the week (sine)",
    "weekday_cos": "Day of the week (cosine)",
    "holiday": "Bank holiday",
    "recent_vs_seasonal": "Ratio of mean imports over the preceding four and 52 weeks",
    "year_ago": "Import at the same half-hour 364 days earlier",
    "original_share_week": "Fraction of original meter readings in the preceding week",
    "original_share_day": "Fraction of original meter readings in the preceding 24 hours",
    "day_before_holiday": "Day before a bank holiday",
    "day_after_holiday": "Day after a bank holiday",
    "holiday_profile": "Median ratio of earlier bank holiday imports to ordinary imports in the same six-hour period",
    "temp_target": "Forecast temperature at the target half-hour",
    "temp_day_mean": "Mean forecast temperature on the target day",
    "temp_day_min": "Minimum forecast temperature on the target day",
    "temp_day_max": "Maximum forecast temperature on the target day",
    "temp_past_week_mean": "Mean forecast temperature over the preceding week",
    "temp_day_minus_past": "Mean forecast temperature on the target day minus the mean over the preceding week",
    "heating_degrees": "Degrees below 15.5 degrees Celsius at the target half-hour (zero if warmer)",
    "cooling_degrees": "Degrees above 18 degrees Celsius at the target half-hour (zero if cooler)",
}
for lag in range(1, 5):
    unit = "week" if lag == 1 else "weeks"
    PREDICTORS[f"weekly_lag_{lag}"] = f"Import at the same half-hour {lag} {unit} earlier"
for span in (4, 8, 52):
    for suffix, label in [("median", "Median"), ("iqr", "Interquartile range")]:
        PREDICTORS[f"week_{suffix}_{span}"] = (
            f"{label} of imports at the same half-hour on the same day of the week "
            f"over the preceding {span} weeks"
        )


def check_estimates(groups, features):
    record = json.loads((S / "checks.json").read_text())
    assert record["archive_reproduced"] and record["max_abs_additivity_residual_kwh"] < 1e-8
    totals = pd.read_csv(S / "decomposition.csv").set_index("subset").loc[SUBSETS]
    assert set(features.name) == PREDICTORS.keys()
    assert set(features.group) == set(groups.name) == GROUPS.keys()
    for data, width in [(features, len(PREDICTORS)), (groups, len(GROUPS))]:
        assert len(data) == width * len(SUBSETS)
        assert not data.duplicated(["subset", "name"]).any()
        assert (data.mean_abs_pct + 1e-8 >= data.mean_signed_pct.abs()).all()
        assert (data[["sample_se_abs_pct", "sample_se_signed_pct"]] >= 0).all().all()
        for col in ["sites", "dates", "site_days", "slots", "sample_slots"]:
            assert data[col].eq(data.subset.map(totals[col])).all()
    grouped = groups.set_index(["subset", "name"]).sort_index()
    by_feature = features.groupby(["subset", "group"])
    np.testing.assert_array_equal(grouped.features, by_feature.size())
    np.testing.assert_allclose(grouped.mean_signed_pct, by_feature.mean_signed_pct.sum(), atol=1e-7)
    signed = grouped.mean_signed_pct.unstack().loc[SUBSETS, list(GROUPS)]
    np.testing.assert_allclose(signed, totals[list(GROUPS)], atol=1e-7)
    np.testing.assert_allclose(
        totals.baseline_pct + signed.sum(axis=1), totals.median_model_pct, rtol=0, atol=1e-6
    )


def table(groups):
    t = groups.set_index(["subset", "name"])
    lines = [r"\newcommand{\shaprows}{%"]
    for column, heading in [
        ("mean_abs_pct", "Mean absolute contribution"),
        ("mean_signed_pct", "Mean signed contribution"),
    ]:
        if column == "mean_signed_pct":
            lines.append(r"\addlinespace[3pt]")
        lines.append(r"\multicolumn{8}{@{}l}{\emph{" + heading + r"}}\\")
        for key, label in GROUPS.items():
            n = t.loc[("All", key), "features"]
            values = []
            for subset in SUBSETS:
                v = t.loc[(subset, key), column]
                values.append(f"{v:.2f}" if column == "mean_abs_pct" else f"${v:+.2f}$")
            lines.append(f"{label} ({n}) & " + " & ".join(values) + r"\\")
    return "\n".join(lines + ["}", ""])


def data_file(groups, features):
    # Absolute values of a sum cannot be reconstructed by summing absolute values.
    parts = []
    for subset in SUBSETS:
        for group, label in GROUPS.items():
            total = groups.loc[(groups.subset == subset) & (groups.name == group)].copy()
            total["Predictor"] = "Group total"
            members = features.loc[(features.subset == subset) & (features.group == group)].copy()
            members["Predictor"] = members.name.map(PREDICTORS)
            rows = pd.concat([total, members.sort_values("mean_abs_pct", ascending=False)])
            rows["Predictor group"] = label
            parts.append(rows)
    out = pd.concat(parts, ignore_index=True)
    out["subset"] = out.subset.replace(
        {
            "All": "All half-hours",
            "Cold": "Cold days",
            "Middle": "Days with moderate temperatures",
            "Hot": "Hot days",
        }
    )
    cols = {
        "subset": "Sample",
        "Predictor group": "Predictor group",
        "Predictor": "Predictor",
        "mean_abs_pct": "Mean absolute SHAP contribution (%)",
        "sample_se_abs_pct": "Sampling standard error of mean absolute contribution (percentage points)",
        "mean_signed_pct": "Mean signed SHAP contribution (%)",
        "sample_se_signed_pct": "Sampling standard error of mean signed contribution (percentage points)",
        "sites": "Sites",
        "dates": "Dates",
        "site_days": "Site-days",
        "slots": "Scored half-hours",
        "sample_slots": "Sampled half-hours",
    }
    return out[list(cols)].rename(columns=cols).to_csv(index=False, float_format="%.8f")


def main():
    groups = pd.read_csv(S / "groups.csv")
    features = pd.read_csv(S / "features.csv")
    check_estimates(groups, features)
    tex, csv = table(groups), data_file(groups, features)
    for folder in (HERE.parent, HERE.parent / "focused"):
        (folder / "shap_rows.tex").write_text(tex)
        (folder / "supplementary_data_1.csv").write_text(csv)
    print("Verified 37 predictors and five groups in each of seven samples.")


if __name__ == "__main__":
    main()
