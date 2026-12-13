"""Direct daily coincident trust peaks for transfer to an unseen trust.

Adaptation of Gilbert, Browell & Stephen (2023), doi:10.1016/j.segan.2023.100998,
equation 9 and section 4.3. Point magnitude uses a pooled, ridge-regularised
linear location model on scaled peak lags, previous completed-day spread,
weekend and cyclic annual terms. The D-1 issue precedes that day's peak;
D-2 supplies its complete-day peak and SD. The other lag remains D-7.
Local scale, typical peaks and a smoothed peak-time histogram use only the
allowed W-week history. The timing model is a discrete logistic hazard with
cyclic Fourier hour/season terms and their interactions, weekend and the local
empirical hazard. We report its median elapsed slot. Models are learned on
other trusts only; the original paper fits individual nodes and fuses full
distributions. This experiment supplies two direct point forecasts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

from .features import _holiday_set
from .trust_transfer_data import WINDOWS, TransferOrigin

SLOTS = np.arange(48)
DIST = np.abs(SLOTS[:, None] - SLOTS)
KERNEL = np.exp(-0.5 * (np.minimum(DIST, 48 - DIST) / 2) ** 2)
KERNEL /= KERNEL.sum(axis=1, keepdims=True)


def _calendar(day, wall):
    angle = 2 * np.pi * (day.dayofyear - 1) / 365.25
    year = [np.sin(angle), np.cos(angle)]
    annual = np.array([*year, np.sin(2 * angle), np.cos(2 * angle), float(day.dayofweek >= 5)])
    phase = 2 * np.pi * wall[:, None] * np.arange(1, 5)[None, :] / 48
    hour = np.column_stack([np.sin(phase), np.cos(phase)])
    # Interact the first two hour harmonics with annual seasonality.
    low = hour[:, [0, 1, 4, 5]]
    hazard = np.column_stack([hour, low * year[0], low * year[1], np.tile(annual, (len(wall), 1))])
    return annual, hazard


def _timing_input(calendar, wall, previous_peaks):
    """Empirical clock-time distribution → hazard on this day's elapsed slots.

    Two uniform pseudo-days shrink sparse local samples. The terminal event is
    certain on every day, so its conditional hazard is set after estimation.
    """
    counts = np.bincount(previous_peaks.astype(int), minlength=48)
    mass = (counts @ KERNEL + 2 / 48)[wall]
    remaining = np.cumsum(mass[::-1])[::-1]
    hazard = np.clip(mass / remaining, 1e-6, 1 - 1e-6)
    features = np.column_stack([calendar, np.log(hazard / (1 - hazard))])
    return features, hazard


def _median_slot(hazard):
    hazard = np.asarray(hazard, dtype=float).copy()
    hazard[-1] = 1
    return int(np.flatnonzero(np.cumprod(1 - hazard) <= 0.5)[0])


@dataclass
class _Case:
    day: pd.Timestamp
    trust: str
    scale: float
    typical: float
    size_x: np.ndarray
    timing_x: np.ndarray
    timing_prior: np.ndarray
    y: float = np.nan
    t: int = -1


def _cases(kw, trust_by_site, train_origins, test_origins, eligible, weeks, forecast_weather=None):
    """Construct training labels only on source-period dates. Historical
    completed-day summaries are sliced by both ends of each issue's window."""
    local = kw.index.tz_convert("Europe/London")
    holidays = _holiday_set(range(int(local.year.min()), int(local.year.max()) + 2))
    days = local.tz_localize(None).normalize()
    wall = np.asarray(local.hour * 2 + local.minute // 30)
    unique_days, first = np.unique(days, return_index=True)
    first = np.r_[first, len(kw)]
    day_index = pd.DatetimeIndex(unique_days)
    day_id = {d: i for i, d in enumerate(day_index)}
    trusts = pd.Index(trust_by_site.unique())
    members = [np.flatnonzero(trust_by_site.to_numpy() == trust) for trust in trusts]
    values = kw.loc[:, trust_by_site.index].to_numpy(dtype=float)
    finite = np.isfinite(values)
    x = np.where(finite, values, 0)

    # Per-site moments give a causal fallback when member outages leave the
    # trust without a single fully observed historical day.
    def cumulative(array):
        return np.vstack([np.zeros(values.shape[1]), np.cumsum(array, axis=0)])

    count, total, square = cumulative(finite), cumulative(x), cumulative(x * x)
    summed = np.column_stack([values[:, ids].sum(axis=1) for ids in members])
    shape = (len(day_index), len(trusts))
    peaks, spread, clock, elapsed = [np.full(shape, np.nan) for _ in range(4)]
    for j in range(len(day_index)):
        a, b = first[j : j + 2]
        # Boundary days of the meter extract can be partial; they cannot
        # supply historical full-day peaks either.
        start = day_index[j].tz_localize("Europe/London")
        stop = (day_index[j] + pd.DateOffset(days=1)).tz_localize("Europe/London")
        if b - a != (stop - start).total_seconds() / 1800:
            continue
        matrix = summed[a:b]
        ok = np.isfinite(matrix).all(axis=0)
        good = matrix[:, ok]
        peaks[j, ok] = good.max(axis=0)
        spread[j, ok] = good.std(axis=0)
        best = good.argmax(axis=0)
        elapsed[j, ok] = np.where(good.max(axis=0) > good.min(axis=0), best, np.nan)
        clock[j, ok] = np.where(np.isfinite(elapsed[j, ok]), wall[a + best], np.nan)

    train, test = [], []
    for origins, dest, labelled in ((train_origins, train, True), (test_origins, test, False)):
        for o in origins:
            di = day_id[o.target_day]
            # A day starting before the permitted window or ending after issue
            # cannot supply any retrospective complete-day statistic.
            a, b = o.history_start[weeks], o.history_stop
            ia = np.searchsorted(first[:-1], a, side="left")
            ib = np.searchsorted(first[1:], b, side="right")
            denom = count[b] - count[a]
            means = np.divide(total[b] - total[a], denom, out=np.zeros_like(denom), where=denom > 0)
            second = np.divide(
                square[b] - square[a], denom, out=np.zeros_like(denom), where=denom > 0
            )
            std = np.sqrt(np.maximum(0, second - means * means))
            w = wall[o.target_pos]
            annual, calendar = _calendar(o.target_day, w)
            enabled = eligible.loc[o.target_day, trust_by_site.index].to_numpy(dtype=bool)
            for t, ids in enumerate(members):
                if not enabled[ids].all() or (labelled and not np.isfinite(peaks[di, t])):
                    continue
                scale = means[ids].sum()
                if scale <= 0 or (denom[ids] == 0).any():
                    raise ValueError("Eligible trust has insufficient positive history")
                past = peaks[ia:ib, t]
                typical = (
                    np.median(past[np.isfinite(past)])
                    if np.isfinite(past).any()
                    else scale + std[ids].sum()
                )
                lag2, lag7 = peaks[di - 2, t], peaks[di - 7, t]
                lag2 = lag2 if np.isfinite(lag2) else typical
                lag7 = lag7 if np.isfinite(lag7) else typical
                s = spread[di - 2, t]
                if not np.isfinite(s):
                    past_sd = spread[ia:ib, t]
                    s = (
                        np.median(past_sd[np.isfinite(past_sd)])
                        if np.isfinite(past_sd).any()
                        else std[ids].sum()
                    )
                size_x = np.r_[lag2 / scale, lag7 / scale, s / scale, typical / scale, annual]
                if forecast_weather is not None and o.target_day in forecast_weather["ifs_t2m"]:
                    t_tr = float(np.nanmean(forecast_weather["ifs_t2m"][o.target_day][:, ids]))
                    is_hol = float(np.datetime64(o.target_day.date(), "D") in holidays)
                    size_x = np.r_[
                        size_x,
                        max(0.0, 14.0 - t_tr),
                        max(0.0, t_tr - 20.0),
                        is_hol,
                    ]
                past_time = clock[ia:ib, t]
                same_type = (day_index[ia:ib].dayofweek >= 5) == (o.target_day.dayofweek >= 5)
                matching = past_time[same_type & np.isfinite(past_time)]
                if len(matching) < 2:
                    matching = past_time[np.isfinite(past_time)]
                timing_x, timing_prior = _timing_input(calendar, w, matching)
                case = _Case(
                    o.target_day, trusts[t], scale, typical, size_x, timing_x, timing_prior
                )
                if labelled:
                    case.y = peaks[di, t] / scale
                    case.t = int(elapsed[di, t]) if np.isfinite(elapsed[di, t]) else -1
                dest.append(case)
    return train, test


def _predict_one_fold(train, test):
    size_fit = None
    if train:
        size_fit = Ridge(alpha=1.0).fit(np.stack([r.size_x for r in train]), [r.y for r in train])
    timing_x, events = [], []
    for r in train:
        if r.t < 0:
            continue
        # A row is at risk through and including its event. The final slot has
        # structural hazard one and is excluded from the learned regression.
        n = min(r.t + 1, len(r.timing_x) - 1)
        timing_x.append(r.timing_x[:n])
        events.append(np.arange(n) == r.t)
    hazard_fit = None
    if events:
        outcome = np.concatenate(events)
        if len(np.unique(outcome)) == 2:
            hazard_fit = LogisticRegression(C=1.0, max_iter=250).fit(np.vstack(timing_x), outcome)
    size = (
        np.array([r.typical for r in test])
        if size_fit is None
        else size_fit.predict(np.stack([r.size_x for r in test]))
        * np.array([r.scale for r in test])
    )
    prob = (
        None
        if hazard_fit is None
        else hazard_fit.predict_proba(np.vstack([r.timing_x for r in test]))[:, 1]
    )
    pos = 0
    out = []
    for row, peak in zip(test, size, strict=True):
        n = len(row.timing_x)
        hazard = row.timing_prior if prob is None else prob[pos : pos + n]
        out.append((row.trust, row.day, max(0.0, peak), _median_slot(hazard)))
        pos += n
    return out


def direct_peak_predictions(
    kw: pd.DataFrame,
    trust_by_site: pd.Series,
    train_origins: list[TransferOrigin],
    test_origins: list[TransferOrigin],
    eligible: pd.DataFrame,
    weeks=WINDOWS,
    *,
    forecast_weather: dict | None = None,
) -> pd.DataFrame:
    """Predict magnitude and elapsed slot for every history-eligible fixed trust-day.

    Eligibility is an issue-time boolean DataFrame indexed by naive target date
    with one column per enrolled site. Each target trust's fitted source sample
    excludes that trust at every point in the source period.
    """
    weeks = (weeks,) if isinstance(weeks, (int, np.integer)) else tuple(weeks)
    if not weeks or not set(weeks).issubset(WINDOWS) or len(set(weeks)) != len(weeks):
        raise ValueError(f"Supported history budgets are {WINDOWS}")
    if not len(test_origins):
        return pd.DataFrame(columns=["trust", "day", "method", "peak_kw", "peak_slot"])
    if train_origins and max(o.target_pos[-1] for o in train_origins) >= min(
        o.history_stop for o in test_origins
    ):
        raise ValueError("Source training labels must have ended by the first test issue")
    if trust_by_site.isna().any() or not trust_by_site.index.is_unique:
        raise ValueError("Each enrolled site must belong to exactly one trust")
    if (
        not eligible.index.is_unique
        or not eligible.columns.is_unique
        or eligible.isna().any().any()
    ):
        raise ValueError("Supply one eligibility flag per target day and site")
    rows = []
    with threadpool_limits(limits=1):
        for n in weeks:
            train, test = _cases(
                kw,
                trust_by_site,
                train_origins,
                test_origins,
                eligible,
                n,
                forecast_weather=forecast_weather,
            )
            for trust in sorted({r.trust for r in test}):
                source = [r for r in train if r.trust != trust]
                target = [r for r in test if r.trust == trust]
                rows.extend(
                    (*row, f"direct_peak_{n}w") for row in _predict_one_fold(source, target)
                )
    result = pd.DataFrame(rows, columns=["trust", "day", "peak_kw", "peak_slot", "method"])
    return result[["trust", "day", "method", "peak_kw", "peak_slot"]]
