"""Re-fit the primary paired comparison and stress-test sensitivity to dates."""

from concurrent.futures import ThreadPoolExecutor

from visit_transfer import HERE, fit, np, panel, pd


def stress(pred):
    base = pred[pred.arm.eq("base")].sort_index()
    alt = pred[pred.arm.eq("visits")].sort_index()
    assert base.index.equals(alt.index)
    assert base[["day", "trust", "j", "y", "norm"]].equals(alt[["day", "trust", "j", "y", "norm"]])
    b = base[["j", "trust", "day"]].copy()
    weights = b[["trust", "j"]].drop_duplicates().sort_values("j")
    assert len(weights) == 31
    wt = 1.0 / weights.groupby("trust").j.transform("count").to_numpy() / weights.trust.nunique()
    n = b.groupby(["day", "j"]).size().unstack(fill_value=0)
    assert n.shape == (61, 31) and len(pd.date_range(n.index.min(), n.index.max())) == 61
    assert list(n.columns) == list(weights.j)
    rows = []
    for block in (7, 14):
        n_days = len(n)
        starts = np.random.default_rng(413).integers(
            n_days, size=(3999, (n_days + block - 1) // block)
        )
        # Circular moving blocks, jointly across trusts and both models.
        ids = (starts[:, :, None] + np.arange(block)).reshape(len(starts), -1)[:, :n_days] % n_days
        draws = np.array([np.bincount(x, minlength=n_days) for x in ids])
        leave = 1 - (
            (np.arange(n_days)[None, :] - np.arange(n_days - block + 1)[:, None] >= 0)
            & (np.arange(n_days)[None, :] - np.arange(n_days - block + 1)[:, None] < block)
        ).astype(int)
        for metric in ("wis", "mae", "p90", "covered"):
            diff = (alt[metric].astype(float) - base[metric].astype(float)) * 100
            if metric != "covered":
                diff = diff / base.norm
            daily = (
                b.assign(diff=diff)
                .groupby(["day", "j"])["diff"]
                .sum()
                .unstack(fill_value=0)
                .to_numpy()
            )
            point = daily.sum(0) / n.to_numpy().sum(0) @ wt

            def values(counts, daily=daily):
                totals = counts @ n.to_numpy()
                keep = (totals > 0).all(1)
                return ((counts[keep] @ daily) / totals[keep]) @ wt

            boots = values(draws)
            lo, hi = np.quantile(boots, [0.025, 0.975])
            delete = values(leave)
            rows.append(
                dict(
                    metric=metric,
                    block=block,
                    delta=point,
                    lo=lo,
                    hi=hi,
                    draws_kept=len(boots),
                    delete_kept=len(delete),
                    delete_min=delete.min(),
                    delete_max=delete.max(),
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    meta, xs = panel()
    with ThreadPoolExecutor(max_workers=10) as pool:
        jobs = [
            pool.submit(fit, meta, xs, h, a)
            for h in sorted(meta.trust.unique())
            for a in ("base", "visits")
        ]
        pred = pd.concat([j.result() for j in jobs])
    result = stress(pred)
    reference = (
        pd.read_csv(HERE / "visit_transfer.csv")
        .query('period=="both" and arm=="visits"')
        .set_index("metric")
    )
    np.testing.assert_allclose(
        result.delta, reference.loc[result.metric, "delta_trust"], rtol=1e-5, atol=1e-6
    )
    result.to_csv(HERE / "visit_uncertainty.csv", index=False)
    print(result.round(5).to_string(index=False))
