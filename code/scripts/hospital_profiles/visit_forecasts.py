"""Verify the paired visit comparison and audit target-day subgroups. Run on scoring host.
No training or model access. Writes aggregates only. The host cache holds normalised CRPS.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/src"))
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
from common import ACUTE, DATA, INPATIENT  # noqa: E402
from common import OUT as MAIN  # noqa: E402

from sense_energy.data.mobility import ATTRIBUTION  # noqa: E402

PROFILE = ROOT / "results/experiments/clinical_review/profiles"
DEST = PROFILE / "visitation"
PRIV = PROFILE / "rolling/private"
HOST = Path("/dev/shm") / f"sense-rolling-{os.getuid()}-20261221" / "cadence_scores"
RUNS = ["visit", "visits", "stale", "cpu_visit", "cpu_visits", "cpu_stale"]
MODELS = ["Chronos-3 Large", "LightGBM"]
DAYS = [f"day_{i}" for i in range(1, 8)] + ["week"]


def score_arrays(a, offsets):
    origins = (a["anchors"][:, None] + offsets).ravel()
    target = origins[:, None] + np.arange(336)
    t0, t1 = a["split"][-2:]
    valid = (
        (target >= t0) & (target < t1) & (a["clock"][target] == a["clock"][origins[:, None] - 1])
    )
    assert np.all(
        ((a["utc"][target] - a["utc"][origins, None]) == 1800000000000 * np.arange(336))[valid]
    )
    obs = np.isfinite(a["y"][target]) & valid[..., None] & a["ok"][origins, None]
    loss = {}
    for key in RUNS if len(offsets) == 1 else RUNS[3:]:
        data = []
        for b in a["anchors"]:
            for u in offsets:
                with np.load(HOST / key / str(b) / f"{u:02d}.npz") as c:
                    assert int(c["origin"]) == b + u
                    np.testing.assert_array_equal(a["split"], c["split"])
                    data.append(c["crps"].T)
        x = np.stack(data)
        np.testing.assert_array_equal(np.isfinite(x), obs)
        with np.load(PRIV / "cadence_scores" / f"{key}_{1440 // len(offsets)}.npz") as f:
            assert len(f["p"]) == 103
            np.testing.assert_array_equal(obs.sum(0), f["n"].T)
            np.testing.assert_allclose(np.nanmean(x.astype(float), axis=0), f["crps"].T, rtol=1e-6)
        loss[key] = 100 * np.nan_to_num(x.astype(float))
    return origins, target, obs, loss


def daily_masks(a, roster):
    days = pd.to_datetime(a["wall"][::48])
    met = pd.read_parquet(
        DATA / "interim/weather_daily.parquet",
        columns=["site_code", "date", "precip_mm", "snow_mm_we", "t_mean", "t_min"],
    )

    def v(k):
        return (
            met.pivot(index="date", columns="site_code", values=k)
            .reindex(index=days, columns=roster.site)
            .to_numpy()
        )

    temp, rain, snow, low = [v(k) for k in ["t_mean", "precip_mm", "snow_mm_we", "t_min"]]
    rain = (rain - snow).clip(min=0)
    idx = (days >= pd.Timestamp("2024-11-01")) & (days <= pd.Timestamp("2024-12-31"))
    assert np.isfinite(np.stack([temp, rain, snow, low])[:, idx]).all()
    # Realised values enter only the retrospective scoring masks. Reference quartiles
    # compare the same weekdays at each individual site in the preceding six months.
    visits = a["visits"]
    before = (days >= pd.Timestamp("2024-04-01")) & (days < pd.Timestamp("2024-10-01"))
    assert np.isfinite(visits[idx]).all() and (~np.isfinite(visits[before])).sum() == 2
    q = np.stack(
        [
            np.nanquantile(visits[before & (days.weekday == i)], [0.25, 0.75], axis=0)
            for i in range(7)
        ]
    )
    high = visits > q[days.weekday, 1]
    quiet = visits < q[days.weekday, 0]
    weekend = np.broadcast_to((days.weekday >= 5)[:, None], temp.shape)
    holidays = np.broadcast_to(a["holiday"][::48, None].astype(bool), temp.shape)
    return dict(
        cold=temp <= 5,
        minimum_below_zero=low < 0,
        rain_10mm=rain >= 10,
        snow_1mm=snow >= 1,
        dry=rain + snow < 1,
        high_visits=high,
        low_visits=quiet,
        usual_visits=~(high | quiet),
        weekend=weekend,
        ordinary_weekday=~(weekend | holidays),
        bank_holiday=holidays,
    )


def main():
    DEST.mkdir(exist_ok=True)
    with np.load(PRIV / "visit.npz") as data:
        a = dict(data)
    r = pd.read_csv(MAIN.parent / "hospital_forecast/mobility/roster.csv")
    assert len(r) == 31 and r.site.is_unique
    np.testing.assert_array_equal(
        pd.factorize(r.organisation_name.str.strip(), sort=True)[0], a["trust"]
    )
    # Visit grid did not distinguish acute hospitals. Reconstruct services from SENSE.
    acute = r.site_use_type.isin(ACUTE)
    inpatient = r.site_use_type.isin(INPATIENT)
    np.testing.assert_array_equal(inpatient, r.inpatient)
    cohort = r.site.isin(pd.read_csv(MAIN / "roster.csv").site)
    assert cohort.sum() == 23
    service = {
        "all": np.ones(len(r), bool),
        "matched_23": cohort,
        "acute": acute,
        "other_inpatient": inpatient & ~acute,
        "other_clinical": ~inpatient,
        "mental_health": r.site_use_type.str.startswith("Mental Health"),
    }
    masks = daily_masks(a, r)
    ref = pd.read_csv(PROFILE / "revision/supplementary_data_3.csv")
    main_temp = ref.query("change=='Temperature' and service=='All' and lead_window in @DAYS")
    assert len(main_temp) == 40 and main_temp.groupby("lead_window").model.nunique().eq(5).all()
    assert main_temp.forecasts[main_temp.lead_window == "week"].eq(9584082).all()
    for model in main_temp.model.unique():
        x = main_temp[main_temp.model == model].set_index("lead_window").loc["week"]
        tab = (PROFILE / "revision/main.tex").read_text()
        assert f"{model} & {x.reference_crps_pct:.2f} & {x.crps_pct:.2f} &" in tab
    main_temp.to_csv(DEST / "temperature_audit.csv", index=False)
    rows = []
    for minutes in (1440, 720, 360):
        offsets = np.arange(0, 48, minutes // 30)
        origins, targets, valid, z = score_arrays(a, offsets)
        assert minutes != 1440 or valid.sum() == 582157
        group = (origins - a["anchors"][0]) // 672
        assert group.max() == 4

        def add(
            category, label, obs, sel=None, *, targets=targets, z=z, group=group, minutes=minutes
        ):
            if sel is None:
                sel = service["all"]
            sel = np.asarray(sel)
            # Count support by target date and issue fortnight, preserving overlapping forecasts.
            used = np.nonzero(obs[:, :, sel].any(2))
            dates = np.unique(targets[used] // 48)
            block = np.zeros((5, len(r), 1 + len(z)))
            for j, data in enumerate([None, *z.values()]):
                np.add.at(block[:, :, j], group, obs.sum(1) if j == 0 else (obs * data).sum(1))
            ix = sel & (block[:, :, 0].sum(0) > 0)
            n = block[:, ix, 0].sum(0)
            if len(n) < 4:
                return
            site_means = block[:, ix, 1:].sum(0) / n[:, None]
            trusts = a["trust"][ix]
            k = list(z.keys())
            support = block[:, ix, 0].sum(1) > 0
            for mod, keys in zip(MODELS, [RUNS[:3], RUNS[3:]], strict=True):
                if keys[0] not in k:
                    continue
                for run in keys[1:]:
                    b, c = k.index(keys[0]), k.index(run)
                    d = site_means[:, c] - site_means[:, b]
                    # Omit whole fortnights including all their origins. No inferential
                    # interval from five blocks. Keep exactly the same sites per omission.
                    left = block[:, ix, :].sum(0)[None] - block[:, ix, :]
                    keep = support & (left[:, :, 0] > 0).all(1)
                    omit = ((left[keep, :, c + 1] - left[keep, :, b + 1]) / left[keep, :, 0]).mean(
                        1
                    )
                    out = dict(
                        refresh_minutes=minutes,
                        category=category,
                        selection=label,
                        model=mod,
                        run=run,
                        sites=len(n),
                        trusts=len(np.unique(trusts)),
                        dates=len(dates),
                        forecasts=int(n.sum()),
                        issue_blocks=int(support.sum()),
                        reference=site_means[:, b].mean(),
                        with_visits=site_means[:, c].mean(),
                        difference_pp=d.mean(),
                        relative_pct=100 * d.mean() / site_means[:, b].mean(),
                        improved=int((d < 0).sum()),
                        median_delta_pp=np.median(d),
                        q25=np.quantile(d, 0.25),
                        q75=np.quantile(d, 0.75),
                        omitted_blocks=len(omit),
                        omit_min=omit.min() if omit.size else np.nan,
                        omit_max=omit.max() if omit.size else np.nan,
                    )
                    if minutes == 1440 and category == "all" and run != "stale":
                        row = ref.query("run==@run and lead_window==@label").squeeze()
                        assert (
                            row.sites_improved == out["improved"]
                            and row.forecasts == out["forecasts"]
                        )
                        np.testing.assert_allclose(
                            [row.reference_crps_pct, row.crps_pct, row.difference_pp],
                            [out["reference"], out["with_visits"], d.mean()],
                            atol=1e-6,
                        )
                    rows.append(out)

        for label, sel in service.items():
            for i, day in enumerate(DAYS):
                obs = valid.copy()
                if i < 7:
                    obs[:, np.arange(336) // 48 != i] = False
                add(label, day, obs, sel)
        if minutes == 1440:
            for label, mask in masks.items():
                add("target", label, valid & mask[targets // 48])
                if label in ["rain_10mm", "high_visits", "low_visits", "minimum_below_zero"]:
                    for name in ["acute", "other_inpatient", "other_clinical", "mental_health"]:
                        add(name + "_target", label, valid & mask[targets // 48], service[name])
            for month in (11, 12):
                add("month", str(month), valid & (a["month"][targets, None] == month))
        print(minutes, valid.sum(), len(rows), flush=True)
    frame = pd.DataFrame(rows)
    frame["attribution"] = ATTRIBUTION
    frame.to_csv(DEST / "forecast_comparisons.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    main()
