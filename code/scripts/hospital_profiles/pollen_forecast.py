"""Exploratory June–August 2025 pollen ablation on the same issued weather and import cases."""

import numpy as np
from cohort import cohort
from lag_forecast import corrections, dataset, get_losses, report
from pollen import DEST, WINDOWS, read
from threadpoolctl import threadpool_limits


def run():
    dates, r, *_ = cohort()
    fields, n_cells, unique = read(dates, r, return_indices=True)
    assert n_cells == len(unique) == 52
    # One vote per grid cell on the concentration scale, prior to the lag and log transform.
    # The roster stays fixed even when a site has missing import readings.
    local = fields["grass"]
    shared = local[:, unique].mean(axis=1, keepdims=True)
    fields["shared"] = np.broadcast_to(shared, local.shape)
    c, n, yi, arms, groups, forecasts, levels, q, scale = dataset()
    summer = c.day.dt.month.between(6, 8).to_numpy()
    training = summer[:n]
    test = summer[n:]
    assert c.day.iloc[:n][training].dt.year.eq(2024).all()
    assert c.day.iloc[n:][test].dt.year.eq(2025).all()
    m = training.sum()
    te = c.iloc[n:][test].reset_index(drop=True)
    j = c.j.to_numpy()[summer]
    idx = dates.get_indexer(c.day[summer])
    use = {}
    for species, field in fields.items():
        window = [
            np.log2(1 + np.mean([field[idx - k, j] for k in range(a, b + 1)], axis=0))
            for a, b in WINDOWS
        ]
        use[species] = np.column_stack(window)
        assert np.isfinite(use[species]).all()
    # Birch has little summer variation. Report its support instead of treating
    # the summer exercise as an informative test of spring birch pollen.
    grass = use["grass"]
    x = arms["transformed"][summer]
    designs = dict(
        weather=x,
        grass_today=np.column_stack([x, grass[:, 0]]),
        grass_lags=np.column_stack([x, grass]),
        grass_shared=np.column_stack([x, use["shared"]]),
        grass_45=np.column_stack([x, grass[:, 2]]),
        both_species=np.column_stack([x, grass, use["birch"]]),
    )
    checks = dict(
        all=groups["all"][n:][test],
        acute=groups["acute"][n:][test],
        high_grass=grass[m:, 0] >= np.quantile(grass[:m, 0], 0.9),
    )
    y = yi[n:][test]
    assert np.isfinite(y).sum() == 323780
    refs = dict(
        frozen="frozen",
        weather="frozen",
        grass_today="weather",
        grass_lags="grass_today",
        grass_shared="weather",
        local_vs_shared="grass_shared",
        grass_45="weather",
        both_species="weather",
    )
    for mode in ["location", "location_scale"]:
        models = corrections(designs, q[summer], yi[summer], m, mode == "location_scale")
        losses = get_losses(y, scale[test], forecasts[test], levels, models)
        # Reuse the identical local fit for a second paired comparison.
        losses["local_vs_shared"] = losses["grass_lags"]
        scores = report(te, checks, losses, np.isfinite(y), refs)
        scores["p90_grass_cutoff"] = np.exp2(np.quantile(grass[:m, 0], 0.90)) - 1
        scores["fit_site_days"] = m
        scores.to_csv(DEST / f"forecast_{mode}.csv", index=False, float_format="%.8g")
        print(scores[scores.group == "all"].round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
