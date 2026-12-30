"""Reliability of the issued temperature by lead: slope of truth anomaly on forecast anomaly.
Truth = analysis / shortest-lead value of the run valid at that time (same archive).
A slope below one means that a forecaster who learned its response on near-true temperatures should discount the input."""

from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / "results/experiments/clinical_review/profiles/rolling/private"
z = np.load(ROOT / "main_weather.npz")
ctrl, mean = z["temp"].astype("f8"), z["temp_mean"].astype("f8")  # [run, site, step(6 h)]
R, S, K = ctrl.shape
truth = np.full((R, S, K), np.nan)
for k in range(K):
    rr = np.arange(R) + k // 4
    ok = rr < R
    truth[ok, :, k] = ctrl[rr[ok], :, k % 4]  # step 0..3 of the run valid on that day (0-18 h lead)
ana = ctrl[:, :, :4]  # [run, site, 4 times of day], near-truth
# reference 1: recent level known at issue = mean of the 7 days before the run, same time of day
ref7 = np.full((R, S, 4), np.nan)
for r in range(7, R):
    ref7[r] = ana[r - 7 : r].mean(0)
# reference 2: seasonal mean, two annual harmonics per site and time of day (fitted on all runs)
t = np.arange(R) / 365.25 * 2 * np.pi
X = np.stack([np.ones(R), np.sin(t), np.cos(t), np.sin(2 * t), np.cos(2 * t)], 1)
coef = np.linalg.lstsq(X, ana.reshape(R, -1), rcond=None)[0]


def seas(day_index):
    tt = day_index / 365.25 * 2 * np.pi
    XX = np.stack([np.ones_like(tt), np.sin(tt), np.cos(tt), np.sin(2 * tt), np.cos(2 * tt)], 1)
    return (XX @ coef).reshape(len(tt), S, 4)


test = np.arange(R) >= R - 403  # runs of the test period (1 Apr 2025 to 8 May 2026)
print(
    "lead_h  slope_control(7d ref)  slope_mean(7d ref)  slope_control(seasonal)  slope_mean(seasonal)  corr_control  rmse_control  rmse_mean"
)
out = []
for k in range(1, K):
    y = truth[:, :, k]
    a7 = ref7[:, :, k % 4]
    sv = seas(np.arange(R) + k // 4.0)[:, :, k % 4]
    row = [6 * k]
    for ref in (a7, sv):
        for f in (ctrl[:, :, k], mean[:, :, k]):
            ok = test[:, None] & np.isfinite(y) & np.isfinite(ref) & np.isfinite(f)
            ya, fa = (y - ref)[ok], (f - ref)[ok]
            row.append(float((ya * fa).sum() / (fa * fa).sum()))
    ok = test[:, None] & np.isfinite(y) & np.isfinite(sv)
    row.append(float(np.corrcoef((y - sv)[ok], (ctrl[:, :, k] - sv)[ok])[0, 1]))
    row.append(float(np.sqrt(np.mean((y - ctrl[:, :, k])[ok] ** 2))))
    row.append(float(np.sqrt(np.mean((y - mean[:, :, k])[ok] ** 2))))  # noqa: E702
    out.append(row)
    if k % 2 == 0:
        print("%5d   %6.3f   %6.3f   %6.3f   %6.3f   %6.3f   %5.2f  %5.2f" % tuple(row))  # noqa: UP031
out = np.array(out)
leads = np.array([31.5, 55.5, 79.5, 103.5, 127.5, 151.5, 175.5])
print("\nAt the weather leads that match demand lead days 1..7 (mean over the four issue times):")
for j, name in (
    (1, "control, recent-level reference"),
    (2, "ensemble mean, recent-level reference"),
    (3, "control, seasonal reference"),
    (4, "ensemble mean, seasonal reference"),
):
    print("  %-40s" % name, np.round(np.interp(leads, out[:, 0], out[:, j]), 3))  # noqa: UP031
