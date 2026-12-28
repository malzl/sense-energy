"""Matched ablations using archived surface pollutant forecasts and the frozen model."""

import numpy as np
from air import DEST, FIELDS
from lag_forecast import corrections, dataset, get_losses, report


def feature_columns(c, d, values, extra, unique):
    # All hourly data are from a preceding 00 UTC forecast for the date in question.
    t = d.get_indexer(c.day)
    j = c.j.to_numpy()
    names = list(FIELDS.values())
    assert t.min() >= 7 and len(np.unique(unique)) == len(unique)
    local, shared, peak = {}, {}, {}
    for key in names:
        z = values[key]
        spatial = z[:, unique].mean(axis=1)
        local[key], shared[key] = [], []
        for start, end in [(0, 0), (1, 3), (4, 7)]:
            k = t[:, None] - np.arange(start, end + 1)
            local[key].append(np.log1p(z[k, j[:, None]].mean(axis=1)))
            shared[key].append(np.log1p(spatial[k].mean(axis=1)))
        peak[key] = np.log1p(extra[key][t, j])
    for key in ["no2_rush", "o3_8h"]:
        peak[key] = np.log1p(extra[key][t, j])
    return local, shared, peak


def run(d, r, fields, extra, unique, *, partial=False):
    c, n, yi, arms, _, forecasts, levels, q, scale = dataset()
    tt = d.get_indexer(c.day)
    assert (tt >= 7).all()
    # Optional partial support for offline tests while downloading. No saving of incomplete fits.
    valid = np.isfinite(fields["pm25"]).all(1)
    keep = valid[tt[:, None] - np.arange(8)].all(1)
    if not partial:
        assert keep.all() and n == 27282 and np.isfinite(yi[n:]).sum() == 1199016
    m = keep[:n].sum()
    assert m > 0 and keep[n:].any()
    use = c.loc[keep].reset_index(drop=True)
    local, shared, peaks = feature_columns(use, d, fields, extra, unique)
    x = arms["transformed"][keep]
    names = list(local)

    def cols(source=local, keys=None, windows=2):
        return [v for k in (keys or names) for v in source[k][:windows]]

    deviations = [a - b for a, b in zip(cols(), cols(shared), strict=True)]
    designs = dict(
        weather=x,
        current=np.column_stack([x, *cols(windows=1)]),
        current_prior=np.column_stack([x, *cols()]),
        extended=np.column_stack([x, *cols(windows=3), *peaks.values()]),
        shared=np.column_stack([x, *cols(shared)]),
        shared_plus_local=np.column_stack([x, *cols(shared), *deviations]),
        particles=np.column_stack([x, *cols(keys=["pm25", "pm10"])]),
        gases=np.column_stack([x, *cols(keys=["no2", "o3", "so2", "co"])]),
        primary=np.column_stack([x, *cols(keys=["pm25", "pm10", "no2", "o3", "so2"])]),
        **{k: np.column_stack([x, *cols(keys=[k])]) for k in names},
    )
    refs = {arm: "weather" for arm in designs}
    refs.update(
        frozen="frozen",
        weather="frozen",
        local_vs_shared="shared",
        add_prior="current",
        add_extended="current_prior",
        shared_plus_local="shared",
    )
    te = use.iloc[m:].reset_index(drop=True)
    j = te.j.to_numpy()
    idx = d.get_indexer(te.day)
    checks = dict(
        all=np.ones(len(te), dtype=bool),
        acute=r.acute.to_numpy()[j],
        other_inpatient=(~r.acute & r.inpatient).to_numpy()[j],
        other_clinical=(~r.acute & ~r.inpatient).to_numpy()[j],
    )
    train = (d >= "2024-06-01") & (d < "2025-05-31") & valid
    for key in names:
        cutoff = np.quantile(fields[key][train], 0.90, axis=0)
        checks[f"high_{key}"] = fields[key][idx, j] > cutoff[j]
    assert np.all(
        checks["acute"].astype(int) + checks["other_inpatient"] + checks["other_clinical"] == 1
    )
    test = keep[n:]
    y = yi[n:][test]
    out = {}
    for mode in ["location", "location_scale"]:
        models = corrections(designs, q[keep], yi[keep], m, mode == "location_scale")
        losses = get_losses(y, scale[test], forecasts[test], levels, models)
        for tag, k in [
            ("local_vs_shared", "current_prior"),
            ("add_prior", "current_prior"),
            ("add_extended", "extended"),
        ]:
            losses[tag] = losses[k]
        scores = report(te, checks, losses, np.isfinite(y), refs)
        scores["fit_site_days"] = m
        if not partial:
            scores.to_csv(DEST / f"forecast_{mode}.csv", index=False, float_format="%.9g")
            np.testing.assert_allclose(scores.crps.iloc[0], 7.92726817, rtol=1e-7)
        out[mode] = scores
        show = scores.loc[
            scores.group.eq("all"),
            ["arm", "crps", "mae", "coverage", "delta", "lower", "upper", "sites_improved"],
        ]
        print(mode, "fit", m, "test", len(te), "dates", te.day.nunique(), flush=True)
        print(show.round(5).to_string(index=False), flush=True)
    if not partial:
        paired_summer(d, r, c, n, yi, q, forecasts, levels, scale, designs)
    return out


def paired_summer(d, r, c, n, yi, q, forecasts, levels, scale, designs):
    """Control for pollution when testing grass, and vice versa, on equal support."""
    from pollen import WINDOWS, read

    fields, _ = read(d, r)
    take = c.day.dt.month.between(6, 8).to_numpy()
    m = take[:n].sum()
    test = take[n:]
    te = c.iloc[n:][test].reset_index(drop=True)
    idx = d.get_indexer(c.day[take])
    j = c.j.to_numpy()[take]
    grass = np.column_stack(
        [
            np.log2(1 + np.mean([fields["grass"][idx - k, j] for k in range(a, b + 1)], axis=0))
            for a, b in WINDOWS
        ]
    )
    x = designs["weather"][take]
    air = designs["current_prior"][take]
    summer = dict(
        weather=x,
        grass=np.column_stack([x, grass]),
        pollution=air,
        both=np.column_stack([air, grass]),
    )
    y = yi[n:][test]
    assert m == 6912 and np.isfinite(y).sum() == 323780
    checks = dict(all=np.ones(len(te), bool), acute=r.acute.to_numpy()[te.j])
    refs = dict(
        frozen="frozen",
        weather="frozen",
        grass="weather",
        pollution="weather",
        both="weather",
        grass_after_pollution="pollution",
        pollution_after_grass="grass",
    )
    models = corrections(summer, q[take], yi[take], m, False)
    losses = get_losses(y, scale[test], forecasts[test], levels, models)
    losses["grass_after_pollution"] = losses["both"]
    losses["pollution_after_grass"] = losses["both"]
    scores = report(te, checks, losses, np.isfinite(y), refs)
    np.testing.assert_allclose(scores.crps.iloc[2], 7.7075176, atol=1e-6)
    scores.to_csv(DEST / "summer.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    from air import read
    from cohort import cohort
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        d, r, *_ = cohort()
        fields, extra, unique = read(d, r)
        run(d, r, fields, extra, unique)
