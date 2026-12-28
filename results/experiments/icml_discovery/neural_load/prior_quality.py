"""Independent univariate checks of both priors against recent empirical profiles."""

from prior import HERE, LOCAL, TASKS, fill, frame, np, panels, pd, torch

# isort: split
from chronos_control import pipeline, predict
from joint_pool import comparisons, crps


def evaluate(task, p):
    y, ts, d, gap, start, first, stop = frame(task)
    _, test = panels(task)
    meta, h, old, z = test
    j, day = meta.j.to_numpy(), meta.day.to_numpy()
    a = fill(y)
    if task == "electricity":
        scale = np.nanmean(y[:, : first - 1], axis=(1, 2))[j]
        reference = np.load(LOCAL / "electricity/test/daily.npy", mmap_mode="r")
    else:
        scale = a[j[:, None], day[:, None] + np.arange(-28, 0)].mean((1, 2))
        reference = old
    recent = day[:, None, None] - 7 * np.arange(1, 5)[None, :, None] + np.arange(d)
    assert np.all(recent.max((1, 2)) < day - gap)
    recent_y = a[j[:, None, None], recent].reshape(len(j), 4, -1) / scale[:, None, None]
    forecasts = {"history": reference, "fixed": recent_y, "direct": h}
    if task != "electricity":
        context = a[j[:, None], day[:, None] + np.arange(-28, 0)].reshape(len(j), 672)
        q = np.concatenate([predict(p, context[i : i + 64]) for i in range(0, len(j), 64)])
        forecasts["nested"] = q.transpose(0, 2, 1) / scale[:, None, None]
    scores = {}
    for name, v in forecasts.items():
        median = np.median(v, axis=1)
        scores[name] = dict(
            marginal=100 * crps(v.transpose(0, 2, 1), z).mean(1),
            mae=100 * np.abs(median - z).mean(1),
            ramp_mae=100
            * np.abs(np.abs(np.diff(median, axis=1)).max(1) - np.abs(np.diff(z, axis=1)).max(1)),
        )
    labels = {
        "history": "empirical_prior",
        "direct": "local",
        "nested": "chronos",
        "fixed": "last_four",
    }
    out = comparisons(task, meta, scores, 14).replace({"method": labels, "ref": labels})
    out["skill"] = 100 * (1 - out["mean"] / out["ref_mean"])
    check = pd.read_csv(HERE / (task + "_paired.csv")).query(
        'method=="history" and ref=="empirical_prior" and metric=="marginal"'
    )
    score = out.query('method=="local" and ref=="empirical_prior" and metric=="marginal"')
    np.testing.assert_allclose(check["skill"], score["skill"], atol=1.0e-6, rtol=0.0)
    print(
        task,
        out.query('ref=="last_four" and metric=="marginal"')[
            ["method", "mean", "ref_mean", "skill"]
        ]
        .round(3)
        .to_string(index=False),
        flush=True,
    )
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    p = pipeline()
    records = []
    for name in TASKS:
        records.append(evaluate(name, p))
    pd.concat(records, ignore_index=True).to_csv(HERE / "marginal_quality.csv", index=False)
