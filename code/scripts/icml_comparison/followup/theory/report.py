"""Summarise random training assignments and the two evaluation periods."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "results/experiments/icml_comparison/followup/theory"


def load(s):
    return pd.concat([pd.read_csv(OUT / f"{p}{s}.csv") for p in ["", "rolling_"]])


def summary():
    m = load("matrix")
    p = load("pilot")
    assert len(m) == 24 * 2 * 3 * 2 * 4 * 4 and len(p) == len(m) // 4
    cell = (
        m.query("mix=='balanced'")
        .groupby(["data", "alignment", "assigned", "evaluated"])
        .agg(
            advantage=("advantage", "mean"),
            sd=("advantage", "std"),
            reused=("reused", "mean"),
            omitted=("omitted", "mean"),
        )
    )
    cell.to_csv(OUT / "means.csv")
    print(cell.query("assigned=='16:30'")[["advantage", "sd"]].round(4).to_string())
    mats = []
    for (src, model, seed), batch in m.query("mix=='balanced'").groupby(
        ["data", "alignment", "seed"]
    ):
        lev = batch.advantage.to_numpy().reshape(4, 4)
        own = np.diag(lev).mean()
        alt = (lev.sum() - 4 * own) / 12
        mats.append((src, model, seed, own, alt, own - alt))
    mm = pd.DataFrame(mats, columns=["data", "alignment", "seed", "own", "other", "contrast"])
    print(mm.groupby(["data", "alignment"])[["own", "other", "contrast"]].mean().round(4))
    print(mm.groupby(["data", "alignment"]).contrast.agg(["min", "max"]))
    rows = []
    for (src, al, mix), part in p.groupby(["data", "alignment", "mix"]):
        cols = ["predicted", "reused", "omitted", "later"]
        values = part.groupby("evaluated")[cols].mean()
        winners = values.idxmin().to_numpy()
        later = values.later.mean()
        mae = abs(part.predicted - part.reused).mean()
        by_seed = part.pivot(index="seed", columns="evaluated", values="reused").idxmin(axis=1)
        pred = part.pivot(index="seed", columns="evaluated", values="predicted").idxmin(axis=1)
        rows.append((src, al, mix, *winners, mae, (pred == by_seed).sum(), later))
    z = pd.DataFrame(
        rows,
        columns=[
            "data",
            "alignment",
            "mix",
            "predicted",
            "reused",
            "omitted",
            "later",
            "mae",
            "wins",
            "average_later_score",
        ],
    )
    print(z.to_string(index=False))
    z.to_csv(OUT / "rankings.csv", index=False)
    mm.groupby(["data", "alignment"])[["own", "other", "contrast"]].mean().to_csv(
        OUT / "diagonal.csv"
    )


if __name__ == "__main__":
    summary()
