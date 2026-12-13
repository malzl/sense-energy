"""Test whether annual origin overlap improves held-out daily visit estimates."""

import argparse
import json
from datetime import timedelta
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sense_energy.config import REPORTS_DIR
from sense_energy.data.mobility import ATTRIBUTION, load_visits

MODELS = ["own_only", "equal_lag", "overlap_lag", "equal_same_day", "overlap_same_day"]


def visit_lags(series):
    return pd.DataFrame(
        {
            "d2": series.shift(2),
            "d7": series.shift(7),
            "recent_week": series.shift(2).rolling(7).mean(),
        }
    )


def visit_forecasts(visits, profile, predict_window=None):
    visits = visits.pivot(index="date", columns="id", values="visits")
    dates = pd.date_range("2024-01-01", "2024-12-31")
    visits.index = pd.to_datetime(visits.index)
    visits = visits.reindex(dates)
    if not np.isfinite(visits).all().all() or (visits < 0).any().any():
        raise ValueError("Expected a full 2024 daily visit series for every destination")

    weights = pd.DataFrame(np.nan, index=visits.columns, columns=visits.columns)
    for pair in profile["pairwise"]:
        a, b = pair["id_1"], pair["id_2"]
        w = pair["overlap_pct_of_named_distributions"]
        weights.loc[a, b] = weights.loc[b, a] = w
    for dest in visits:
        weights.loc[dest, dest] = 0
    if not np.isfinite(weights).all().all() or (weights.sum(axis=1) <= 0).any():
        raise ValueError("Missing pairwise named-origin overlap")
    weights = weights.div(weights.sum(axis=1), axis="index")
    calendar = pd.DataFrame(
        {f"weekday_{n}": (dates.dayofweek == n).astype(float) for n in range(7)}, index=dates
    )
    phase = 2 * np.pi * (dates.dayofyear - 1) / 365.25
    calendar["annual_sin"], calendar["annual_cos"] = np.sin(phase), np.cos(phase)
    holiday = holidays.UK(subdiv="ENG", years=2024)
    calendar["bank_holiday"] = [float(d.date() in holiday) for d in dates]
    calendar["christmas_period"] = ((dates.month == 12) & (dates.day >= 24)).astype(float)

    blocks = []
    for start in pd.date_range("2024-05-01", "2024-12-01", freq="MS"):
        past = dates <= start - timedelta(days=2)
        test = (dates >= start) & (dates < start + pd.offsets.MonthBegin())
        # Give donors comparable levels using only previously available visits.
        scales = visits.loc[past].mean()
        if (scales <= 0).any():
            raise ValueError("A donor has a zero training-period mean")
        standard = visits.div(scales)
        for dest in visits:
            others = standard.drop(columns=dest)
            own = calendar.join(visit_lags(visits[dest]))
            features = {"own_only": own}
            for scheme, donors in (
                ("equal", others.mean(axis=1)),
                ("overlap", others @ weights.loc[dest, others.columns]),
            ):
                features[f"{scheme}_lag"] = own.join(visit_lags(donors).add_prefix("donor_"))
                features[f"{scheme}_same_day"] = own.assign(donor_today=donors)
            result = pd.DataFrame({"actual": visits.loc[test, dest], "id": dest})
            usable = past & own.notna().all(axis=1)
            for name, x in features.items():
                if predict_window is not None:
                    result[name] = predict_window(visits[dest], x, np.flatnonzero(test))
                else:
                    model = make_pipeline(StandardScaler(), Ridge(alpha=10))
                    model.fit(x.loc[usable], visits.loc[usable, dest])
                    result[name] = model.predict(x.loc[test]).clip(0)
            blocks.append(result)
    return pd.concat(blocks).rename_axis("day").reset_index(), weights


def score(pred):
    """Paired circular two-week blocks of dates, retained together at all venues."""
    actual = pred.pivot(index="day", columns="id", values="actual")
    err = np.stack(
        [(pred.pivot(index="day", columns="id", values=m) - actual).abs() for m in MODELS]
    )
    scores = 100 * err.sum(axis=1) / actual.to_numpy().sum(axis=0)
    ndays = len(actual)
    rng = np.random.default_rng(20261126)
    starts = rng.integers(ndays, size=(2000, (ndays + 13) // 14))
    draws = ((starts[:, :, None] + np.arange(14)) % ndays).reshape(2000, -1)[:, :ndays]
    denominator = actual.to_numpy()[draws].sum(axis=1)
    contrasts = {}
    for method, reference in [
        ("equal_lag", "own_only"),
        ("overlap_lag", "own_only"),
        ("overlap_lag", "equal_lag"),
        ("equal_same_day", "own_only"),
        ("overlap_same_day", "own_only"),
        ("overlap_same_day", "equal_same_day"),
    ]:
        a, b = MODELS.index(method), MODELS.index(reference)
        paired = (100 * (err[a] - err[b])[draws].sum(axis=1) / denominator).mean(axis=1)
        contrasts[f"{method}_minus_{reference}"] = {
            "estimate_pp": float((scores[a] - scores[b]).mean()),
            "ci95_pp": np.quantile(paired, [0.025, 0.975]).tolist(),
        }
    return {
        "test_dates": ndays,
        "destination_days": len(pred),
        "equal_destination_nmae_pct": dict(zip(MODELS, scores.mean(axis=1), strict=True)),
        "per_destination_nmae_pct": {
            name: dict(zip(MODELS, scores[:, i], strict=True))
            for i, name in enumerate(actual.columns)
        },
        "paired_differences": contrasts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profiles", type=Path, default=REPORTS_DIR / "mobility2/origin_profiles.json"
    )
    parser.add_argument(
        "--output", type=Path, default=REPORTS_DIR / "mobility2/overlap_footfall.json"
    )
    args = parser.parse_args()
    profile = json.loads(args.profiles.read_text())
    predictions, weights = visit_forecasts(load_visits(), profile)
    result = {
        "attribution": ATTRIBUTION,
        "method": "Expanding monthly folds May–December 2024, fitted using labels through two days before each first target. Per-venue ridge regression, alpha 10, fold-standardised features. Base: calendar, own D−2, D−7 and mean D−8…D−2 visits. Lag variants add the same three features from other venues. Same-day sensitivity substitutes a single other-venue target-day feature. Donor counts are divided by their training-period means.",
        "weights": "Equal weights, or weights proportional to shared mass of the two annual named-origin distributions, excluding 'other', renormalised over the other three destinations. Origin weights use the full target year. Two delivered hospital origin profiles are identical although their daily count series differ.",
        "normalised_overlap_weights": weights.to_dict(orient="index"),
        "score": "Absolute error divided by total visits per destination, averaged equally across four venues. Uncertainty resamples 14-day circular date blocks, retaining all policies and destinations, in 2,000 draws.",
        **score(predictions),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
