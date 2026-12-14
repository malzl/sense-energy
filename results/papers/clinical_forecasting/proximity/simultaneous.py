"""Simultaneous upper-tail errors at sites selected using earlier forecasts only.

The outcome at the target site is used for a retrospective joint event, never
as a predictor at the forecast origin. Event rates are descriptive diagnostics.
"""

from compute import DRAWS, HERE, OUT, SEED, geography, load_panel, np, pd, target_index, test_cases


def series(a, r, model, training):
    if training:
        c = pd.read_parquet(OUT / "inputs/confirm.parquet")
        path = "confirm_d01"
    else:
        c = test_cases(1)
        path = "d01"
    d = (c.day - c.day.min()).dt.days.to_numpy()
    j = c.j.to_numpy()
    q = np.load(OUT / f"forecasts/{path}/large_c32768_{model}.npy", mmap_mode="r")
    y = a["y"][target_index(c), j[:, None]]
    use = ~c.clock_change.to_numpy()
    if training:
        use &= c.day.le("2025-05-30").to_numpy()
    z = np.full((d.max() + 1, len(r), 48), np.nan)
    if training:
        width = np.maximum(q[:, :, 11] - q[:, :, 1], 0.01 * r.scale_kwh.to_numpy()[j, None])
        z[d[use], j[use]] = np.clip((y[use] - q[use, :, 6]) / width[use], -2, 2)
    else:
        z[d[use], j[use]] = np.where(np.isfinite(y[use]), y[use] > q[use, :, 11], np.nan)
        assert np.isfinite(z).sum() == 1199016
    return z


def main():
    a, r = load_panel()
    r = r.sort_values("j")
    dist, same = geography(r)
    outputs = []
    for model in ["temp", "flag"]:
        past = series(a, r, model, True)
        event = series(a, r, model, False)
        corr = (
            pd.DataFrame(past.transpose(0, 2, 1).reshape(-1, len(r)))
            .corr(min_periods=28 * 48)
            .to_numpy()
        )
        num = len(event)
        blocks = (num + 13) // 14
        w = np.random.default_rng(SEED).exponential(size=(DRAWS, blocks))
        w = np.vstack([np.ones(blocks), w])
        for setting, can_use in [("distinct", dist > 0), ("other_trust", (dist > 0) & ~same)]:
            use = can_use & np.isfinite(corr)
            assert np.min(use.sum(1)) >= 8 and not use.diagonal().any()
            for k in (4, 8):
                similar = np.argsort(np.where(use, -corr, np.inf), axis=1, kind="stable")[:, :k]
                nearest = np.argsort(np.where(use, dist, np.inf), axis=1, kind="stable")[:, :k]
                focal = event[:, :, None, :]
                together = event[:, similar, :]
                near = event[:, nearest, :]
                # Match on site, slot and rank. A comparison is possible only if
                # all three series have original observations at that time.
                valid = np.isfinite(focal) & np.isfinite(together) & np.isfinite(near)
                high = valid & (focal == 1)

                def total(mask, w=w, num=num):
                    return w @ np.add.reduceat(mask.sum((2, 3)), np.arange(0, num, 14), axis=0)

                den = total(high)
                obs = total(valid)
                assert np.all(den > 0)
                vals = {}
                for name, other in (("near", near), ("learned", together)):
                    cross = total(high & (other == 1))
                    alone = total(valid & (other == 1))
                    vals[name] = 100 * cross / den
                    vals[name + "_base"] = 100 * alone / obs
                    vals[name + "_excess"] = vals[name] - vals[name + "_base"]
                vals["difference"] = vals["learned"] - vals["near"]
                vals["excess_difference"] = vals["learned_excess"] - vals["near_excess"]
                for key, val in vals.items():
                    means = val.mean(axis=1)
                    low, high_ci = np.quantile(means[1:], [0.025, 0.975])
                    outputs.append(
                        dict(
                            inputs=model,
                            selection=setting,
                            k=k,
                            metric=key,
                            value=means[0],
                            lo=low,
                            hi=high_ci,
                            matched_slots=int(obs[0].sum()),
                            anchor_exceedances=int(den[0].sum()),
                            sites=len(r),
                        )
                    )
    result = pd.DataFrame(outputs)
    print(result.loc[result.k == 4].round(4).to_string(index=False))
    result.to_csv(HERE / "simultaneous.csv", index=False)


if __name__ == "__main__":
    main()
