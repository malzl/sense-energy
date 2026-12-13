"""Issue times and meter availability for a fixed hospital target date at different leads."""

import numpy as np
import pandas as pd

LEADS = (1, 2, 3, 7, 14)
TZ = "Europe/London"


def at_lead(k, a, days_ahead):
    """Preserve target-day order and recompute the issue, meter cutoff and pre-issue eligibility."""
    if days_ahead not in LEADS:
        raise ValueError(f"Unsupported lead {days_ahead}")
    frame = k.copy()
    issue = (
        k.day - pd.Timedelta(days=days_ahead) + pd.Timedelta(hours=16, minutes=30)
    ).dt.tz_localize(TZ)
    utc = pd.to_datetime(a["utc"], unit="ns", utc=True)
    cutoff = issue.dt.tz_convert("UTC") - pd.Timedelta(minutes=30)
    last = utc.get_indexer(cutoff)
    if (last < 671).any() or (last >= k["first"].to_numpy()).any():
        raise ValueError("An origin does not have a two-week context before its target")
    # Prefix sums count original readings; imputed values can enter model inputs only.
    counts = np.vstack(
        [
            np.zeros((1, a["y"].shape[1]), dtype=np.int32),
            np.cumsum(np.isfinite(a["y"]), axis=0, dtype=np.int32),
        ]
    )
    j = k.j.to_numpy()
    frame["issue"] = issue
    frame["last"] = last
    frame["eligible"] = (counts[last + 1, j] - counts[last - 335, j] >= 0.8 * 336) & (
        counts[last + 1, j] - counts[last - 47, j] > 0
    )
    return frame


def path_for(out, model, lead, history=False):
    if lead == 1 and model in {
        "chronos2_load",
        "chronos2_calendar",
        "t0gamma_load",
        "timestral_load",
    }:
        folder = "copula_history" if history else "distributions"
        return out / folder / (model + ".npy")
    name = ("history_" if history else "") + model
    return out / "horizons" / f"d{lead:02d}" / (name + ".npy")
