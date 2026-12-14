"""Simultaneous errors by distance and trust. Summaries contain no site identifiers."""

from compute import DRAWS, HERE, OUT, SEED, geography, load_panel, np, pd, target_index, test_cases


def correlation(x, y, weights):
    # Missing dates are the same in x and y for a given pair. Construct sufficient
    # statistics for each 14-day block, then pool them with paired bootstrap counts.
    valid = np.isfinite(x) & np.isfinite(y)
    x = np.where(valid, x, 0)
    y = np.where(valid, y, 0)

    def pool(a):
        return weights @ np.add.reduceat(a.astype(float), np.arange(0, len(x), 14), axis=0)

    n = pool(valid)
    sx, sy = pool(x), pool(y)
    varx = n * pool(x * x) - sx * sx
    vary = n * pool(y * y) - sy * sy
    assert (varx > 0).all() and (vary > 0).all()
    return (n * pool(x * y) - sx * sy) / np.sqrt(varx * vary)


def stats(err, dist, same):
    n = (len(err) + 13) // 14
    w = np.random.default_rng(SEED).exponential(size=(DRAWS, n))
    w = np.vstack([np.ones(n), w])
    i, j = np.triu_indices(err.shape[1], 1)
    d, tr = dist[i, j], same[i, j]
    together = (np.isfinite(err[:, i]) & np.isfinite(err[:, j])).sum(axis=0)
    print("Pairs, common dates min/median/max", len(i), np.percentile(together, [0, 50, 100]))
    print("Median distance in km within and across trusts", np.median(d[tr]), np.median(d[~tr]))
    use = together >= 28
    i, j, d, tr = i[use], j[use], d[use], tr[use]
    print("Pairs with at least 28 common dates", len(i))
    rows = {
        "all": d >= 0,
        "under_10": d < 10,
        "10_to_50": (d >= 10) & (d < 50),
        "50_or_more": d >= 50,
        "under_10_distinct": (d > 0) & (d < 10),
        "within_trust": tr,
        "across_trusts": ~tr,
        "within_under_10": (d < 10) & tr,
        "across_under_10": (d < 10) & ~tr,
        "within_10_to_50": (d >= 10) & (d < 50) & tr,
        "across_10_to_50": (d >= 10) & (d < 50) & ~tr,
        "within_50_or_more": (d >= 50) & tr,
        "across_50_or_more": (d >= 50) & ~tr,
    }
    out = {k: np.zeros(len(w)) for k in rows}
    for st in range(0, len(i), 128):
        b = slice(st, st + 128)
        value = correlation(err[:, i[b]], err[:, j[b]], w)
        for k, mask in rows.items():
            out[k] += value[:, mask[b]].sum(axis=1) / mask.sum()
    out["near_minus_far"] = out["under_10"] - out["50_or_more"]
    out["within_minus_across"] = out["within_trust"] - out["across_trusts"]
    out["near_minus_far_distinct"] = out["under_10_distinct"] - out["50_or_more"]
    return out, {k: int(v.sum()) for k, v in rows.items()}


def main():
    a, r = load_panel()
    r = r.sort_values("j")
    dist, same = geography(r)
    c = test_cases(1)
    idx = target_index(c)
    j = c.j.to_numpy()
    d = (c.day - c.day.min()).dt.days.to_numpy()
    y = a["y"][idx, j[:, None]].astype(float)
    y[c.clock_change.to_numpy()] = np.nan
    summary = {}
    for model in ["flag", "temp"]:
        q = np.load(OUT / "forecasts/d01" / f"large_c32768_{model}.npy", mmap_mode="r")
        field = np.full((d.max() + 1, len(r)), np.nan)
        field[d, j] = (y - q[:, :, 6]).mean(axis=1)
        print(model, "complete days", np.isfinite(field).sum())
        summary[model], counts = stats(field, dist, same)
    summary["temp_minus_flag"] = {k: v - summary["flag"][k] for k, v in summary["temp"].items()}
    output = []
    for model, fields in summary.items():
        for label, est in fields.items():
            lo, hi = np.quantile(est[1:], [0.025, 0.975])
            output.append(
                dict(inputs=model, group=label, pairs=counts.get(label), mean=est[0], lo=lo, hi=hi)
            )
    frame = pd.DataFrame(output)
    print(frame.round(4).to_string(index=False))
    frame.to_csv(HERE / "dependence.csv", index=False)


if __name__ == "__main__":
    main()
