"""Issue-time ensemble temperature, thermal history and selection of nearby forecast locations."""

import argparse
from datetime import timedelta

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from design import DATES, load, positions
from engineered_scores import SitePanel
from horizon_baselines import features, fit_quantiles, manifest
from horizon_design import path_for
from horizon_weather import temperature
from sklearn.metrics.pairwise import haversine_distances
from windows import save_predictions

from sense_energy.config import DATA_DIR

K_VALUES = (1, 3, 5)
HOUR = 3_600_000_000_000


def member_archive():
    directory = DATA_DIR / "external/weather/tigge_ens/perturbed_forecast_sites"
    parcels = sorted(directory.glob("*.parquet"))
    geo = pd.read_parquet(DATA_DIR / "geo/sites_geo.parquet").set_index("site_code")
    geo = geo[geo.latitude.between(50, 55) & geo.longitude.between(-5, 2)]
    sites = geo.index.sort_values().intersection(
        ds.dataset(parcels[0]).to_table(columns=["site_code"]).column(0).unique().to_pylist()
    )
    start = pd.Timestamp(parcels[0].stem, tz="UTC")
    end = pd.Timestamp(parcels[-1].stem, tz="UTC") + pd.offsets.MonthEnd()
    days = pd.date_range(start, end, freq="D")
    raw = np.full((len(days), len(sites), 9, 10), np.nan, dtype="float32")
    condition = (
        (pc.hour(ds.field("run_time")) == 0)
        & ds.field("member").isin(range(1, 11))
        & (ds.field("step_hours") <= 48)
        & ds.field("site_code").isin(sites)
    )
    for parcel in parcels:
        frame = (
            ds.dataset(parcel)
            .to_table(
                columns=["site_code", "run_time", "valid_time", "step_hours", "member", "t2m"],
                filter=condition,
            )
            .to_pandas()
        )
        assert (
            (frame.valid_time - frame.run_time)
            .dt.total_seconds()
            .eq(frame.step_hours.astype(int) * 3600)
            .all()
        )
        assert not frame.duplicated(["site_code", "run_time", "step_hours", "member"]).any()
        raw[
            days.get_indexer(frame.run_time),
            sites.get_indexer(frame.site_code),
            frame.step_hours // 6,
            frame.member - 1,
        ] = frame.t2m.astype("float32") - 273.15
    return days, sites, geo.loc[sites], raw


def pools(roster, geo, raw):
    loc = geo.index.get_indexer(roster)
    if (loc < 0).any():
        raise ValueError("An evaluation site lacks mapped weather")
    rad = np.deg2rad(geo[["latitude", "longitude"]].to_numpy())
    distance = 6371 * haversine_distances(rad[loc], rad)
    order = np.argsort(distance, axis=1, kind="stable")
    # Ensure the hospital's own attached forecast is first, including identical coordinates.
    for j, c in enumerate(loc):
        order[j] = np.r_[c, order[j][order[j] != c]]
    curves = np.full((len(raw), len(loc), len(K_VALUES), 9, 10), np.nan, dtype="float32")
    radius = np.full(curves.shape[:3], np.nan, dtype="float32")
    for d, grid in enumerate(raw):
        usable = np.isfinite(grid).all(axis=(1, 2))
        if usable.sum() < 5:
            continue
        _, cells = np.unique(grid.reshape(len(grid), -1), axis=0, return_inverse=True)
        for j, c in enumerate(loc):
            if not usable[c]:
                continue
            nearby = order[j][usable[order[j]]]
            # Multiple hospitals can be snapped to the same numerical weather prediction grid cell.
            _, first = np.unique(cells[nearby], return_index=True)
            selected = nearby[np.sort(first)[: max(K_VALUES)]]
            for i, k in enumerate(K_VALUES):
                if len(selected) < k:
                    continue
                ids = selected[:k]
                weights = 1 / np.maximum(distance[j, ids], 10)
                curves[d, j, i] = np.average(grid[ids], axis=0, weights=weights)
                radius[d, j, i] = distance[j, ids].max()
    return curves, radius


def interpolation(curves, day, site, pool, hrs):
    left = np.floor(hrs / 6).astype(int)
    right = np.ceil(hrs / 6).astype(int)
    if left.min() < 0 or right.max() > 8:
        raise ValueError("Target outside the issued member forecast")
    fraction = (hrs / 6 - left).astype("float32")[:, :, None]
    idx = (day[:, None], site[:, None], pool[:, None])
    v = curves[*idx, left]
    return v + fraction * (curves[*idx, right] - v)


def weather_inputs(frame, a, curves, radius, archive_days, roster):
    # One calendar day ahead. These are elapsed hours from the issue date's UTC 00 run.
    ix, valid = positions(frame)
    run = pd.DatetimeIndex(frame.day - timedelta(days=1)).tz_localize("UTC")
    day = archive_days.get_indexer(run)
    if np.any(day < 0) or not np.all(
        (frame.issue.dt.tz_convert("UTC") - run) >= timedelta(hours=8)
    ):
        raise ValueError("Forecast vintage absent or not yet available")
    site = frame.j.to_numpy()
    hrs = (a["utc"][ix] - run.as_unit("ns").asi8[:, None]) / HOUR
    obs = pd.concat(
        [
            pd.read_parquet(f, columns=list(roster))
            for f in sorted((DATA_DIR / "interim/thermal").glob("observed_temp_*.parquet"))
        ]
    )
    actual = obs.reindex(pd.to_datetime(a["utc"], unit="ns", utc=True)).to_numpy()[
        ix, site[:, None]
    ]
    errors = np.zeros((len(frame), len(K_VALUES)))
    ns = np.zeros(len(frame))
    common_weather = (
        valid & np.isfinite(actual) & np.isfinite(curves[day, site]).all(axis=(1, 2, 3))[:, None]
    )
    ns[:] = common_weather.sum(axis=1)
    for i in range(len(K_VALUES)):
        members = interpolation(curves, day, site, np.full(len(frame), i), hrs)
        errors[:, i] = np.where(common_weather, abs(members.mean(axis=-1) - actual), 0).sum(axis=1)
    by_day = np.zeros((*curves.shape[:2], len(K_VALUES)))
    count = np.zeros(curves.shape[:2])
    np.add.at(by_day, (day, site), errors)
    np.add.at(count, (day, site), ns)
    # A 14-day availability buffer, frozen before the first validation issue. One day
    # indexes an issue and its observed target ends two local midnights afterwards.
    first_val = day[frame.split.eq("validation")].min()
    until = np.minimum(day, first_val) - 16
    ix_cut = np.maximum(0, until + 1)
    cum = np.pad(by_day.cumsum(0), ((1, 0), (0, 0), (0, 0)))
    counts = np.pad(count.cumsum(0), ((1, 0), (0, 0)))
    past = counts[ix_cut, site]
    choice = np.where(past >= 28 * 48, cum[ix_cut, site].argmin(axis=1), 0)
    typ = frame.split.to_numpy()
    aud = pd.DataFrame(
        dict(
            day=frame.day,
            site=frame.site,
            split=typ,
            chosen_cells=np.asarray(K_VALUES)[choice],
            prior_verified_halfhours=past,
            observed=ns,
            radius_km=radius[day, site, choice],
            nearest_sum_abs_deg=errors[:, 0],
            selected_sum_abs_deg=errors[np.arange(len(frame)), choice],
        )
    )
    for i, k in enumerate(K_VALUES):
        aud[f"sum_abs_deg_{k}cells"] = errors[:, i]

    # The half-hour temperature path, including past steps within the same issued
    # trajectory, is available in full before the electricity forecast origin.
    def transformed(pool):
        vals = interpolation(curves, day, site, pool, hrs)
        lag6 = interpolation(curves, day, site, pool, hrs - 6)
        lag12 = interpolation(curves, day, site, pool, hrs - 12)
        avg = vals.mean(axis=-1)
        return {
            "ens_mean": avg,
            "ens_sd": vals.std(axis=-1),
            "expected_heating": np.maximum(15.5 - vals, 0).mean(axis=-1),
            "expected_cooling": np.maximum(vals - 18.0, 0).mean(axis=-1),
            "fraction_above_18": (vals > 18).mean(axis=-1),
            "change_6h": avg - lag6.mean(axis=-1),
            "thermal_mean_12h": (avg + 2 * lag6.mean(axis=-1) + lag12.mean(axis=-1)) / 4,
        }

    local = transformed(np.zeros(len(frame), dtype=int))
    chosen = transformed(choice)
    if not all(np.isfinite(v[valid]).all() for d in [local, chosen] for v in d.values()):
        raise ValueError("Missing perturbed ensemble inputs on valid target slots")
    return local, chosen, aud


def placement_summary(audit, test):
    verified = audit[audit.split.eq("test")].merge(
        test.loc[test.scheduled, ["day", "site"]], on=["day", "site"], validate="one_to_one"
    )
    rows = []
    for site, site_days in verified.groupby("site"):
        counts = site_days.observed.sum()
        if not site_days.chosen_cells.eq(site_days.chosen_cells.iloc[0]).all():
            raise ValueError("Held-out location choice changed during the test")
        rows.append(
            dict(
                site=site,
                selected_cells=int(site_days.chosen_cells.iloc[0]),
                weather_halfhours=counts,
                dates=len(site_days),
                mean_radius_km=site_days.radius_km.mean(),
                mae_nearest_c=site_days.nearest_sum_abs_deg.sum() / counts if counts else np.nan,
                mae_selected_c=site_days.selected_sum_abs_deg.sum() / counts if counts else np.nan,
            )
        )
    weekly = (verified.day - verified.day.min()).dt.days // 14
    agg = verified.groupby(weekly)[
        ["observed", "nearest_sum_abs_deg", "selected_sum_abs_deg"]
    ].sum()
    nb = len(agg)
    draws = np.random.default_rng(413).multinomial(nb, np.full(nb, 1 / nb), size=999)
    den, nearest, located = agg.to_numpy().T
    sampled_n = draws @ den
    ok = sampled_n > 0
    diff = (draws[ok] @ (located - nearest)) / sampled_n[ok]
    lo, hi = np.quantile(diff, [0.025, 0.975]) if nb >= 4 else (np.nan, np.nan)
    paired = dict(
        weather_halfhours=int(den.sum()),
        sites=verified.site.nunique(),
        dates=verified.day.nunique(),
        blocks=nb,
        nearest_mae_c=nearest.sum() / den.sum(),
        selected_mae_c=located.sum() / den.sum(),
        change_c=(located.sum() - nearest.sum()) / den.sum(),
        lo=lo,
        hi=hi,
    )
    return pd.DataFrame(rows), pd.DataFrame([paired])


def run(studies, threads):
    archive_days, _, geo, raw = member_archive()
    for study in studies:
        out, k, a = load(study)
        lead = 1
        frame = manifest(study, k, a, lead, out)
        roster = pd.read_csv(out / "roster.csv").site
        curves, radius = pools(roster, geo, raw)
        local, chosen, audit = weather_inputs(frame, a, curves, radius, archive_days, roster)
        test = k[k.split.eq("test")]
        panel = SitePanel(test, a)
        dest = out / "engineering"
        (dest / "d01").mkdir(parents=True, exist_ok=True)
        audit.to_csv(dest / "wx_locations.csv", index=False)
        loc, loc_paired = placement_summary(audit, test)
        loc.to_csv(dest / "wx_placement.csv", index=False)
        loc_paired.to_csv(dest / "wx_placement_paired.csv", index=False)
        x, _, scale, y, valid = features(frame, a)
        temp = temperature(frame, a, lead).ravel()
        x["issued_temperature"] = temp
        x["heating_degree"] = np.maximum(15.5 - temp, 0)
        x["cooling_degree"] = np.maximum(temp - 18, 0)
        scores, paired, stored = [], [], {}
        for arm in ["control", "members", "transformed", "located"]:
            if arm == "control":
                q = np.load(path_for(out, "lgb_q_weather", lead), mmap_mode="r")
            else:
                extra = local if arm != "located" else chosen
                fields = ("ens_mean", "ens_sd") if arm == "members" else extra.keys()
                inputs = x.assign(**{c: extra[c].ravel() for c in fields})
                q, _ = fit_quantiles(inputs, scale, y, valid, frame, threads)
                save_predictions(dest / "d01", "wx_" + arm, q)
            result, blocks = panel.evaluate(q)
            scores.append(dict(lead=lead, model=arm, **result))
            for ref in dict.fromkeys(
                [
                    "control",
                    {"located": "transformed", "transformed": "members"}.get(arm, "control"),
                ]
            ):
                if arm != ref:
                    paired.extend(
                        dict(lead=lead, model=arm, reference=ref, **r)
                        for r in panel.compare(blocks, stored[ref])
                    )
            stored[arm] = blocks
            print(study, arm, result["site_ncrps"], flush=True)
        pd.DataFrame(scores).to_csv(dest / "wx_scores.csv", index=False)
        pd.DataFrame(paired).to_csv(dest / "wx_paired.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies", choices=list(DATES), nargs="+", default=list(DATES))
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    run(args.studies, args.threads)
