"""Thermal exposures in Celsius and elapsed hours, including threshold crossings."""

import numpy as np
import pandas as pd

BASES = {"hdd12": (12.0, -1), "hdd15_5": (15.5, -1), "cdd18": (18.0, 1), "cdd22": (22.0, 1)}
LOCAL = "Europe/London"


def positive_integral(y0, y1, hours):
    """Integral of the positive part of a linear segment crossing zero (degree-hours)."""
    p, q = np.maximum(y0, 0), np.maximum(y1, 0)
    span = np.abs(y1 - y0)
    crossing = (np.minimum(y0, y1) < 0) & (np.maximum(y0, y1) > 0)
    triangle = np.divide((p + q) ** 2, span, out=np.zeros_like(span, dtype=float), where=span > 0)
    return hours * 0.5 * np.where(crossing, triangle, p + q)


def degree_days(knots, temp):
    """Integrate piecewise-linear temperature along the last axis, divide by 24 hours."""
    return {
        name: positive_integral(
            sign * (temp[..., :-1] - base), sign * (temp[..., 1:] - base), np.diff(knots)
        ).sum(-1)
        / 24
        for name, (base, sign) in BASES.items()
    }


def geometry(site_csv, sites):
    estate = pd.read_csv(site_csv, encoding="latin1", low_memory=False).set_index("Site Code")

    def numeric(key):
        return pd.to_numeric(estate[key].astype(str).str.replace(",", ""), errors="coerce").reindex(
            sites
        )

    area = numeric("Gross internal floor area (m²)")
    height = numeric("Site heated volume (m³)") / area.where(area > 0)
    return height.where(height.between(1.8, 10))


def free_running(outdoor, height):
    """Half-hour one-zone free-running scenario. Gaps reset the state and its spin-up."""
    # Per floor m². Conduction 1.0 W/K, ventilation 0.5 air changes/hour,
    # volumetric air heat capacity 1200 J/m³/K, thermal mass 165 kJ/K, gains 4 W.
    conductance = 1.0 + 1200 * 0.5 * np.asarray(height) / 3600
    tau = 165000 / (3600 * conductance)
    decay = np.exp(-0.5 / tau)
    output = np.full(outdoor.shape, np.nan, dtype=np.float32)
    state = np.full(len(tau), np.nan)
    elapsed = np.zeros(len(tau))
    for k, temp in enumerate(outdoor):
        target = temp + 4 / conductance
        state = np.where(np.isfinite(state), decay * state + (1 - decay) * target, target)
        elapsed = np.where(np.isfinite(state), elapsed + 0.5, 0)
        output[k] = np.where(elapsed >= 3 * tau, state, np.nan)
    return output


def join_daily(frame, source, day="day", site="site", *, if_available=False):
    """Left-join one thermal product, preserving rows, order, index and missing coverage."""
    from ..config import INTERIM_DIR

    if source not in {"issued", "observed"}:
        raise ValueError("Specify issued or observed thermal features")
    path = INTERIM_DIR / "thermal" / f"{source}_daily.parquet"
    if if_available and not path.exists():
        return frame
    thermal = pd.read_parquet(path)
    if not thermal.index.is_unique:
        raise ValueError("Thermal keys must be unique")
    return frame.drop(columns=frame.columns.intersection(thermal.columns)).join(
        thermal, on=[day, site], validate="many_to_one"
    )
