"""Match all methods to complete five-issue days available at the hard GPU cutoff."""

from compare import *


def matched():
    meta, f = dataset("nhs", "test")
    n = len(meta) * 5
    folder = CACHE / "large_test_32768"
    arr = np.full((n, 3, 25), np.nan, dtype="float32")
    for i in range(0, n, 256):
        fn = folder / f"{i:06d}.npy"
        if fn.exists():
            q = np.load(fn)
            assert q.shape == arr[i : i + 256].shape and np.isfinite(q).all()
            arr[i : i + 256] = q
    done = np.isfinite(arr[:, 0, 0])
    full = done.reshape(-1, 5).all(1)
    sub = meta.loc[full]
    print(
        "Long history",
        done.sum(),
        "of",
        len(done),
        "complete profiles",
        len(sub),
        "of",
        len(meta),
        "sites",
        sub.j.nunique(),
        flush=True,
    )
    assert np.all(done[full.repeat(5)])
    # Retain exactly the same completed days for every comparator.
    outcomes = f["target"][full]
    store = {key: stats(pr[full], outcomes) for key, pr in models("nhs", meta, f, [1344])}
    store["new_32768"] = stats(arr.reshape(-1, 15, 25)[full], outcomes)
    for code in ("history_only", "calendar_only", "diverse"):
        q = np.mean(trained(f, "nhs_" + code, "transport"), 0)
        store[code] = stats(q[full], outcomes)
    refs = ["issued", "tree_x", "residual", "transport", "new_1344", "new_32768", "history_only"]
    df = summarize("nhs", sub, store, "scores/nhs_long.csv", refs)
    for label, idx in [("acute", sub.acute), ("nonacute", ~sub.acute)]:
        if idx.sum() > 0:
            sample = {
                name: {k: v[idx.to_numpy()] for k, v in vals.items()}
                for name, vals in store.items()
            }
            summarize("nhs", sub[idx], sample, f"scores/nhs_long_{label}.csv", refs)
    counts = sub.groupby("j").size()
    orig = meta.groupby("j").size()
    share = counts.reindex(orig.index, fill_value=0) / orig
    row = dict(
        original_dates=meta.day.nunique(),
        original_days=len(meta),
        original_issues=n,
        computed=int(done.sum()),
        matched_dates=sub.day.nunique(),
        matched_days=len(sub),
        matched_issues=len(sub) * 5,
        matched_series=sub.j.nunique(),
        matched_trusts=sub.cluster.nunique(),
        missing_days=int((~full).sum()),
        site_share_mean=share.mean(),
        site_share_min=share.min(),
        site_share_max=share.max(),
    )
    pd.DataFrame([row]).to_csv(ROOT / "scores/long_coverage.csv", index=False)
    print(row)
    print(
        df.query('ref=="new_32768" and metric=="crps"')[
            ["method", "mean", "diff", "low", "high", "negative"]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    configure()
    matched()
