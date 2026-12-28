"""Reproduce the two tables in the wind date report without model inference."""

import csv
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def review():
    text = (HERE / "REPORT.md").read_text(encoding="utf-8")
    rows = list(read("queries.csv"))

    def collect(model, variant, hours):
        x = [r for r in rows if (r["model"], r["variant"], r["hours"]) ==
             (model, variant, str(hours))]
        assert sorted(int(row["query"]) for row in x) == list(range(1, 22))
        out = {k: np.array([float(r[k]) for r in x]) for k in list(x[0])[3:]}
        assert np.all((out["rank"] >= 1) & (out["rank"] <= out["candidates"]))
        assert np.all((out["candidates"] >= 217) & (out["candidates"] <= 219))
        return out

    print("Model | Input | Hours replaced | Mean correlation | Rank 1 | Median rank")
    for model in ["TimesFM 2.5", "TimesFM 3"]:
        for hours in [0, 48]:
            for variant in ["Direct", "Repeated", "Original"]:
                v = collect(model, variant, hours)
                rank = v["rank"]
                line = (f"| {model} | {variant} | {hours} | {v['correlation'].mean():.3f} | "
                        f"{sum(rank == 1)} | {np.median(rank):.0f} |").replace("-0.", "−0.")
                assert line in text
                print(line)
    print("\nHours | Rank 1 | Ranks 1–5 | Disjoint power rank 1 | Disjoint wind speed rank 1")
    for hours in [0, 12, 48, 96, 192]:
        v = collect("TimesFM 2.5", "Repeated", hours)
        line = (f"| {hours} | {sum(v['rank'] == 1)} | {sum(v['rank'] <= 5)} | "
                f"{sum(v['opposite_rank'] == 1)} | {sum(v['speed_rank'] == 1)} |")
        assert line in text
        print(line)
    for hours in [0, 48]:
        v = collect("TimesFM 2.5", "Repeated", hours)
        print(f"\nTimesFM 2.5 Repeated, {hours} h replacement")
        print("Rank 1, early / late:", sum(v["rank"][:11] == 1), sum(v["rank"][11:] == 1))
        print("Complete triples:", sum(v["strict_rank"] == 1))
        print("Residual correlation:", round(v["residual_changes"].mean(), 3))
        print("Disjoint turbines, weekday / zero shift:", sum(v["weekday_rank"] == 1),
              sum(v["phase"] == 1))
    print("\nElectricity matches over 52 alternative weeks plus the true week")
    data = list(read("electricity.csv"))
    for key in ["timesfm-2.5-r3-0", "timesfm-3-r3-0", "timesfm-2.5-r3-48", "timesfm-3-r3-48", "lag14"]:
        x = [r for r in data if r["name"] == key and r["sample"] == "series"
             and r["transform"] == "adjusted"]
        assert len(x) == 5 and sum(int(row["n"]) for row in x) == 570
        print(key, sum(int(row["top53"]) for row in x), "/ 570")


if __name__ == "__main__":
    review()
