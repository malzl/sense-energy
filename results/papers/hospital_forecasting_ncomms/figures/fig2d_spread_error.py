"""Figure 2d: spread of the ensemble members against the error of their mean, by forecast step,
before and after calibration.

ECMWF 51-member ensemble (IFS open data), 00 UTC runs for the test target days 1 June 2025 to
8 May 2026, 2-m temperature at the 77 sites against ERA5. Spread: standard deviation of the 51
members, mean over the cases of a site, then over sites. Error: root mean square error of the
member mean, by site, then the mean over sites.

Raw: steps 0 to 48 h (``spread_by_step.csv``). Calibrated: steps 24 to 48 h, EMOS fitted on the
previous 30 runs (newest run two days old) and ensemble copula coupling (``scores.csv``, lag 2).
The calibrated members are the quantiles at levels r/52 of the EMOS normal distribution, so their
standard deviation is the EMOS standard deviation times a constant (0.943); the member mean is the
EMOS mean. At step 48 h the calibrated rows hold 24,332 cases and the raw row 25,102 (raw on the
calibrated cases: spread 0.75, error 1.00 deg C; in the data file).
"""

import _fig2 as F
import _paper as P
import pandas as pd


def main():
    raw = pd.read_csv(P.WEATHER_CAL / "spread_by_step.csv")
    scores = pd.read_csv(P.WEATHER_CAL / "scores.csv")
    scores = scores.loc[scores.lag_days.eq(2) & scores.step.ne("all")].copy()
    scores["step"] = scores.step.astype(int)
    assert scores.sites.eq(77).all()
    cal = scores.loc[scores.method.eq("ecc")].sort_values("step")
    same = scores.loc[scores.method.eq("raw")].sort_values("step")
    factor = F.ecc_spread_factor(51)
    series = [
        ("raw", "error of the mean", raw.step, raw.rmse_c, raw.cases),
        ("raw", "member spread", raw.step, raw.spread_c, raw.cases),
        ("calibrated", "error of the mean", cal.step, cal.rmse_c, cal.cases),
        ("calibrated", "member spread", cal.step, factor * cal.spread_c, cal.cases),
        ("raw on the calibrated cases", "error of the mean", same.step, same.rmse_c, same.cases),
        ("raw on the calibrated cases", "member spread", same.step, same.spread_c, same.cases),
    ]
    data = pd.concat(
        [
            pd.DataFrame(
                {
                    "ensemble": e,
                    "quantity": q,
                    "step_h": s.to_numpy(),
                    "value_c": v.to_numpy(),
                    "cases": n.to_numpy(),
                }
            )
            for e, q, s, v, n in series
        ],
        ignore_index=True,
    )
    data["drawn"] = ~data.ensemble.eq("raw on the calibrated cases")
    print(
        data.pivot(index="step_h", columns=["ensemble", "quantity"], values="value_c")
        .round(3)
        .to_string()
    )
    print(f"spread factor of the calibrated members: {factor:.4f}")

    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    colors = {"raw": F.RAW_COLOR, "calibrated": F.CALIBRATED_COLOR}
    styles = {"error of the mean": ("-", "o", True), "member spread": ((0, (3, 1.5)), "s", False)}
    for ensemble, quantity, steps, values, _ in series[:4]:
        line, marker, filled = styles[quantity]
        ax.plot(
            steps,
            values,
            color=colors[ensemble],
            linestyle=line,
            marker=marker,
            markersize=P.st.MARKER_SIZE,
            markeredgewidth=P.st.LINEWIDTH["secondary"],
            markerfacecolor=colors[ensemble] if filled else "white",
            linewidth=P.st.LINEWIDTH["primary"],
            label=f"{ensemble}: {quantity}",
        )
    ax.set(
        xlim=(-1, 49),
        xticks=range(0, 49, 6),
        ylim=(0, 1.2),
        xlabel="Forecast step (hours after 00:00 UTC)",
        ylabel="Spread or error of 2-m temperature (°C)",
    )
    P.st.style_axis(ax, grid="y")
    F.finish(fig, ax, ncol=2)
    P.save(fig, "fig2d_spread_error", data=data.round(4))


if __name__ == "__main__":
    main()
