"""Loss of an illustrative ramp provision decision. The fixed schedule experiment remains separate."""

from repair import *


def weighted_quantiles(x, w, levels):
    n, k, m = x.shape
    v = x.reshape(n, -1)
    j = v.argsort(1)
    cum = np.cumsum(np.repeat(w / m, m)[j], axis=1)
    assert np.allclose(cum[:, -1], 1.0)
    a = np.stack([(cum < t - 1.0e-12).sum(1) for t in levels], axis=1)
    return np.take_along_axis(v, np.take_along_axis(j, a, axis=1), axis=1)


def score(v, y, levels):
    out = {}
    for j, t in enumerate(levels):
        tag = str(round(100 * t))
        u = y - v[:, j]
        out["short_" + tag] = 100.0 * (u > 0)
        out["pinball_" + tag] = 100.0 * np.maximum(t * u, (t - 1) * u)
        out["provision_" + tag] = 100.0 * v[:, j]
    out["average"] = np.stack([v for k, v in out.items() if k.startswith("pinball")]).mean(0)
    return out


def evaluate(task, source):
    if source == "extended":
        f = np.load(CACHE / f"extended_{task}.npz")
        meta = pd.read_csv(CACHE / f"extended_{task}.csv")
        h, y = f["h"], f["y"]
        wt = pd.read_csv(ROOT.parent / "extended" / f"{task}_cost.csv").query('period=="full"')
        v = wt.loc[wt.method == "free_joint_fit", list(KEY)].to_numpy().ravel()
        w = wt.loc[wt.method == "protected20_joint_fit", list(KEY)].to_numpy().ravel()
    else:
        _, (meta, h, y) = cached(task, source)
        wt = pd.read_csv(ROOT / f"{task}_{source}_controls_weights.csv").query(
            'method=="joint_fit"'
        )
        v = wt.loc[wt.power < 0, list(KEY)].to_numpy().ravel()
        w = wt.loc[wt.power == 0.2, list(KEY)].to_numpy().ravel()
    assert abs(w.sum() - 1.0) < 1.0e-7 and abs(v.sum() - 1.0) < 1.0e-7
    levels = [0.50, 0.75, 0.9, 0.95]
    seen = targets(y)[:, 2]
    base = np.abs(np.diff(h, axis=-1)).max(-1)
    forecasts = {
        "history": (np.sort(base, axis=1)[:, [int(np.ceil(t * h.shape[1])) - 1 for t in levels]])
    }
    for name, c, wt in [("direct", 0.2, w), ("nested", -np.inf, v)]:
        chunks = []
        for i in range(0, len(y), 96):
            s = h[i : i + 96]
            choices = [(j, a) for j, a in enumerate(laws(s, c, i + 1709)) if wt[j] > 1.0e-12]
            data = np.stack([np.abs(np.diff(a, axis=-1)).max(-1) for j, a in choices], 1)
            prob = np.array([wt[j] for j, a in choices])
            prob /= prob.sum()
            chunks.append(weighted_quantiles(data, prob, levels))
        forecasts[name] = np.concatenate(chunks)
    results = {name: score(v, seen, levels) for name, v in forecasts.items()}
    keys = {"direct": "protected", "nested": "free"}
    tab = comparisons(task, meta, results, 14).replace({"method": keys, "ref": keys})
    tab["source"] = source
    tab["skill"] = 100 * (1 - tab["mean"] / tab["ref_mean"].replace({0: np.nan}))
    tab.to_csv(ROOT / f"{task}_{source}_provision.csv", index=False)
    print(
        task,
        source,
        tab.query('ref=="history" and metric in ("average","pinball_90","short_90","provision_90")')
        .pivot(index="method", columns="metric", values="mean")
        .round(3)
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    configure()
    for task in sys.argv[2:]:
        evaluate(task, sys.argv[1])
