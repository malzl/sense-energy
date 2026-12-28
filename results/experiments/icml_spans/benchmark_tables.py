"""Assemble fev-bench tables solely from aggregate CSV files."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "summaries"
TASKS = {
    "fev_entsoe_15T": "ENTSO-E, 15 min",
    "fev_solar_with_weather_15T": "Solar, 15 min",
    "fev_solar_with_weather_1H": "Solar, 1 h",
    "fev_redset_15T": "Redset, 15 min",
    "fev_redset_1H": "Redset, 1 h",
    "fev_SZ_TAXI_15T": "Shenzhen, 15 min",
    "shenzhen_source": "Shenzhen, source",
}
DECIMALS = {
    "benchmark": [0, 3, 3, 3, 3, 2, 2, 2, 2, 2],
    "control": [4] + [3, 3, 2] * 3,
    "alternatives": [3, 3, 2] * 3 + [2, 2],
}


def compute():
    result = {key: [] for key in DECIMALS}
    for domain, title in TASKS.items():
        name = f"{domain}_{domain}_100_413-103-1709"
        a = pd.read_csv(OUT / (name + ".csv"))
        b = a[a.ref == "history"].pivot(index="method", columns="metric", values="mean")
        z = pd.read_csv(OUT / (domain + "_timing.csv"))
        t = z[z.ref == "history"].pivot(index="method", columns="metric", values="mean")
        assert np.isclose(t.loc["history", "reduction"], b.loc["history", "nine"])
        keys = ["duration", "gap", "nine"]
        result["alternatives"].append(
            (
                title,
                [
                    *b.loc["alt", keys],
                    *b.loc["nested", keys],
                    *b.loc["nested_mix", keys],
                    b.loc["value_mix", "nine"],
                    t.loc["timing_value_ties", "reduction"],
                ],
            )
        )
        if domain == "shenzhen_source":
            continue
        r = pd.read_csv(OUT / (domain + "_marginals.csv"))
        assert r.sql.dropna().eq(r.sql.dropna().iloc[0]).all()
        assert r.N.eq(r.N[0]).all() and a.N.eq(r.N[0]).all()
        assert len(r[r.method == "permuted"]) == 10
        q = r.groupby("method").mean()
        np.testing.assert_allclose(
            q.loc["history", keys], b.loc["history", keys], atol=1e-10, rtol=0.0
        )
        result["control"].append(
            (
                title,
                [
                    q.loc["history", "sql"],
                    *q.loc["previous", keys],
                    *q.loc["permuted", keys],
                    *q.loc["sorted", keys],
                ],
            )
        )
        if domain == "fev_SZ_TAXI_15T":
            continue
        result["benchmark"].append(
            (
                title,
                [
                    r.N[0],
                    b.loc["history", "duration"],
                    b.loc["nested_mix", "duration"],
                    b.loc["history", "gap"],
                    b.loc["nested_mix", "gap"],
                    q.loc["permuted", "nine"],
                    t.loc["timing", "reduction"],
                    b.loc["history", "nine"],
                    b.loc["value_mix", "nine"],
                    b.loc["nested_mix", "nine"],
                ],
            )
        )
    return result


if __name__ == "__main__":
    for key, rows in compute().items():
        print(key)
        for label, vals in rows:
            print(
                label
                + " &"
                + " &".join(f"{n:.{dp}f}" for n, dp in zip(vals, DECIMALS[key], strict=True))
                + r"\\"
            )
