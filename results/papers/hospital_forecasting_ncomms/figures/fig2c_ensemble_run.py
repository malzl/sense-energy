"""Figure 2c: one ECMWF ensemble forecast of 2-m temperature at one site.

The 51 members (one control, 50 perturbed) of the 00 UTC run of 10 June 2025 at the example site
of the forecast-task figure, steps 0 to 48 h in 6-hour steps (IFS open data, nearest grid point;
straight lines join the steps), with the hourly ERA5 value at the same site in black and a point
at each forecast step. Steps 24 to 48 h cover the target day (11 June 2025) of a demand forecast
issued at 16:30 local time on the day of the run. The site is not named.
"""

import json

import _fig2 as F
import _paper as P
import numpy as np
import pandas as pd


def main():
    example = np.load(P.WEATHER_CAL / "example.npz")
    protocol = json.loads((P.WEATHER_CAL / "protocol.json").read_text())
    assert protocol["example_day"] == "2025-06-11" and example["raw"].shape == (9, 51)
    steps, raw = example["steps"], example["raw"]
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    for member in range(raw.shape[1]):
        ax.plot(
            steps,
            raw[:, member],
            color=F.RAW_COLOR,
            linewidth=0.5,
            alpha=0.7,
            label="51 ensemble members" if member == 0 else None,
        )
    # ERA5 is hourly; a point marks its value at each forecast step.
    ax.plot(
        example["hours"],
        example["era5"],
        color=P.ROLE_COLORS["observed"],
        linewidth=P.st.LINEWIDTH["primary"],
        marker="o",
        markersize=P.st.MARKER_SIZE,
        markevery=6,
        label="ERA5 reanalysis",
    )
    ax.set(
        xlim=(-1, 49),
        xticks=range(0, 49, 6),
        xlabel="Forecast step (hours after 00:00 UTC)",
        ylabel="2-m temperature (°C)",
    )
    P.st.style_axis(ax, grid="y")
    F.finish(fig, ax, lowercase=False)
    members = pd.DataFrame(raw, columns=[f"member_{m:02d}_c" for m in range(raw.shape[1])])
    members.insert(0, "step_h", steps)
    era5 = pd.DataFrame({"step_h": example["hours"], "era5_c": example["era5"]})
    data = era5.merge(members, on="step_h", how="left")
    at_steps = data.dropna(subset="member_00_c")
    spread = at_steps.filter(like="member_").std(axis=1, ddof=1)
    error = at_steps.era5_c - at_steps.filter(like="member_").mean(axis=1)
    print(
        pd.DataFrame(
            {
                "step_h": at_steps.step_h,
                "spread_c": spread.round(2),
                "era5_minus_mean_c": error.round(2),
            }
        ).to_string(index=False)
    )
    P.save(fig, "fig2c_ensemble_run", data=data.round(3))


if __name__ == "__main__":
    main()
