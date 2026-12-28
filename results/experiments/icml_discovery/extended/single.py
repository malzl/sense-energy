"""Select one protected repair on the last 11 weekly origins before testing."""

from controls import HERE, cc, np, panels, pd, repair, scores


def choose(task, pipe):
    train = panels(task, pipe, with_levels=True, training_only=True)
    meta = train[0]
    starts = np.unique(meta.day)
    valid = meta.day.to_numpy() >= starts[4 * len(starts) // 5]
    assert len(starts) == 52 and meta[valid].day.nunique() == 11 and meta.day.max() == -7
    m = repair.mass(meta)
    validations = []
    weights = pd.read_csv(HERE / f"{task}_chronos_weights.csv")
    for cap in repair.CAPS:
        _, Q = scores(train, cap, True)
        values = 100 * repair.mass(meta[valid]) @ Q[valid, 2].diagonal(axis1=1, axis2=2)
        idx = int(values.argmin())
        choice = repair.KEY[idx]
        scale = np.einsum("i,ihjk->hjk", m, Q)[:, 0, 0]
        G = Q / scale[None, :, None, None]
        w = repair.solve(np.einsum("i,ijk->jk", m, G[:, 1:].mean(1)))
        ref = (
            weights[(weights.power == cap) & (weights.method == "joint_fit")][list(repair.KEY)]
            .to_numpy()
            .ravel()
        )
        drift = np.max(np.abs(w - ref))
        print(task, cap, choice, "max weight difference from original", drift, flush=True)
        for k, r in zip(repair.KEY, values, strict=True):
            validations.append(
                dict(
                    task=task,
                    power=cap,
                    candidate=k,
                    validation_crps=r,
                    selected=k == choice,
                    first=meta[valid].date.min(),
                    last_origin=meta[valid].date.max(),
                    max_weight_drift=drift,
                )
            )
    return pd.DataFrame(validations)


def compare(task, val):
    test = pd.read_csv(HERE / f"{task}_chronos_scores.csv")
    rows = []
    for row in val[val.selected].itertuples():
        method = "history" if row.candidate == "original" else row.candidate
        subset = test[
            (test.ref == "joint_fit")
            & (test.method == method)
            & (test.power == row.power)
            & (test.metric == "ramp")
        ]
        assert len(subset) == (3 if task == "neso" else 1)
        for s in subset.itertuples():
            rows.append(
                dict(
                    task=task,
                    period=s.period,
                    power=row.power,
                    method="joint_fit",
                    selected=row.candidate,
                    mean=s.ref_mean,
                    ref_mean=s.mean,
                    skill=100 * (1 - s.ref_mean / s.mean),
                    diff=-s.diff,
                    low=-s.high,
                    high=-s.low,
                    won=s.positive,
                    lost=s.negative,
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    repair.configure()
    p = cc.pipeline()
    results = []
    for task in ("neso", "europe"):
        val = choose(task, p)
        val.to_csv(HERE / f"{task}_single_validation.csv", index=False)
        out = compare(task, val)
        print(out.round(4).to_string(index=False), flush=True)
        results.append(out)
    pd.concat(results, ignore_index=True).to_csv(HERE / "single.csv", index=False)
