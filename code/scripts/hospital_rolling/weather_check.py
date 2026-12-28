"""Verify every issued lead in the historical forecasts without moving hospital data."""

import numpy as np
import pandas as pd
from features import design, prepare_inputs
from grid import DEST, H, load
from stream import DAYS, PREFIX, RAM, STEP
from summarise import publish
from week import attach


def main():
    report = []
    for label in ["main", "visit"]:
        a = prepare_inputs(load(label), label == "visit")
        attach(a, label == "visit")
        assert np.array_equal(pd.to_datetime(a["wall"][::48]), DAYS)
        for subset, (s, t) in zip(
            ["estimation", "validation", "test"], a["split"].reshape(-1, 2), strict=True
        ):
            origins = np.arange(s, t)
            if subset == "test":
                origins = (a["anchors"][:, None] + np.arange(48)).ravel()
            age = a["utcslot"][origins] - 48 * a["run"][origins]
            assert age.min() >= 16 and age.max() <= 63
            max_step = int(np.ceil((age.max() + H - 1) / 12) * 6)
            assert max_step <= 228
            runs = np.unique(a["run"][origins])
            for key, field in a["ifs"].items():
                forecast = field[runs, :, : max_step // 6 + 1]
                finite = np.isfinite(forecast[:, :, 1:]).all(2)
                report.append(
                    dict(
                        cohort=label,
                        split=subset,
                        variable=key,
                        issuances=len(origins),
                        run_dates=len(runs),
                        sites=len(a["scale"]),
                        required_h=max_step,
                        run_site_pairs=finite.size,
                        complete=int(finite.sum()),
                        missing=int((~finite).sum()),
                    )
                )
            print(label, subset, len(origins), len(runs), max_step, flush=True)
        for b in a["anchors"][::15]:
            u = np.repeat(np.arange(b, b + 48), H)
            t = np.minimum(u + np.tile(np.arange(H), 48), a["split"][-1] - 1)
            j = np.arange(len(t)) % len(a["scale"])
            x = design(a, u, j, t, "ifs")
            assert np.isfinite(x["temperature"]).all(), b
            assert np.isfinite(x["sun"]).all(), b
    publish(pd.DataFrame(report), DEST / "weather_support.csv")
    print("Maximum missing pairs", max(r["missing"] for r in report), flush=True)
    dates = []
    for i, day in enumerate(DAYS):
        path = PREFIX / f"{i:04d}.npz"
        original = RAM / "source" / path.name
        with np.load(original if original.exists() else path) as f:
            assert f["init"] == day.value
            v = f["values"]
            assert v.shape == (6, 85, 51, 40)
            avail = np.isfinite(v[:, (STEP > 0) & (STEP <= 228)])
            ok = avail.all((1, 2, 3))
            dates.append(
                dict(
                    init_utc=str(day.date()),
                    snapshot=str(f["snapshot"]),
                    complete_fields=ok.sum(),
                    total=6,
                    missing_flux_or_state_values=int((~avail).sum()),
                    minimum_members=int(avail.sum(2).min()),
                )
            )
    publish(pd.DataFrame(dates), DEST / "weather_dates.csv")
    print("Incomplete dates", sum(d["complete_fields"] != 6 for d in dates), flush=True)


if __name__ == "__main__":
    main()
