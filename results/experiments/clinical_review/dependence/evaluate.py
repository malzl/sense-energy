"""Equal-site estimates and paired uncertainty at common forecast origins."""

from simulate import HERE, PAPER, SEED, TAU, crps13, np, pd

METRICS = ("crps", "coverage", "width", "bias", "below_p10", "above_p90", "above_p95", "width90")
REF = "historical_flat"


def scores(q, y, scale):
    if q.ndim == 2:
        q = q[:, None, :]
    assert q.shape[-1] == 13 and np.all(np.diff(q, axis=-1) >= 0)
    y = np.broadcast_to(y[:, None], q.shape[:2])
    s = scale[:, None]
    crps = crps13(y.ravel(), q.reshape(-1, 13), TAU).reshape(y.shape)
    low = y < q[..., 1]
    high = y > q[..., -2]
    all_stats = np.stack(
        [
            100 * crps / s,
            100 * (~(low | high)),
            100 * (q[..., -2] - q[..., 1]) / s,
            100 * (q[..., 6] - y) / s,
            100 * low,
            100 * high,
            100 * (y > q[..., -1]),
            100 * (q[..., -1] - q[..., 0]) / s,
        ],
        axis=2,
    )
    return all_stats.mean(axis=1), all_stats[..., 0]


def pairset(models):
    # A positive change equals a higher score/coverage under the first method.
    pairs = [(m, REF) for m in models if m != REF]
    for name in models:
        if name.endswith("_normal") or name.endswith("_exponential"):
            orig = name.rsplit("_", 1)[0] + "_flat"
            pairs.append((name, orig))
        if "_280_" in name:
            pairs.append((name, name.replace("_280_", "_")))
        if name.startswith("gaussian"):
            suffix = name.split("_", 2)[-1]
            pairs.append((name, "historical_" + suffix))
        if name.startswith("blocks_") or name.startswith("sixhour_"):
            suffix = "flat" if name.startswith("sixhour_") else name.split("_")[-1]
            pairs.append((name, "blocks_1_" + suffix))
            pairs.append(("historical_" + suffix, name))
    return list(dict.fromkeys((m, r) for m, r in pairs if m != r and r in models and m in models))


def replicate(weights, sums, counts):
    den = weights @ counts
    valid = (den > 0).all(axis=1)
    w = (weights[valid, :, None] / den[valid, None, :] / 77).reshape(valid.sum(), -1)
    return (w @ sums.reshape(w.shape[1], -1)).reshape((len(w), *sums.shape[2:]))


def equal(site, values):
    return np.mean(np.bincount(site, weights=values) / np.bincount(site))


def summarise(period, block=14):
    main = period == "test"
    f = np.load(HERE / f"{period}_peak_forecasts.npz")
    site, day, truth, scale = (f[k] for k in ("site", "day", "peak", "scale"))
    assert np.array_equal(f["levels"], TAU)
    assert np.array_equal(np.unique(site), np.arange(77))
    info = dict(
        period=period,
        block=block,
        site_days=len(day),
        sites=site.max() + 1,
        dates=len(np.unique(day)),
    )
    n = int(np.ceil((342 if main else 364) / block))
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), 3999)
    code = (day // block) * 77 + site
    bins = np.bincount(code, minlength=n * 77).reshape(n, 77)
    assert (bins.sum(axis=0) > 0).all()

    def summed(vals):
        tmp = np.zeros((n * 77, *vals.shape[1:]))
        np.add.at(tmp, code, vals)
        return tmp.reshape(n, 77, *vals.shape[1:])

    models = [k[2:] for k in f.files if k.startswith("q_")]
    model_stats = []
    rep_stats = {}
    for m in models:
        vals, reps = scores(f["q_" + m], truth, scale)
        runs = np.array([equal(site, rep) for rep in reps.T])
        rep_stats[m] = (
            len(runs),
            runs.std(ddof=1) / np.sqrt(len(runs)) if len(runs) > 1 else np.nan,
        )
        model_stats.append(summed(vals))
    totals = np.stack(model_stats, axis=2)
    site_means = totals.sum(0) / bins.sum(0)[:, None, None]
    means = site_means.mean(0)
    sampled = replicate(draws, totals, bins)
    info["draws"] = len(sampled)
    intervals = np.quantile(sampled, [0.025, 0.975], axis=0)
    rows = []
    for i, m in enumerate(models):
        reps, mc = rep_stats[m]
        row = dict(**info, model=m, paths=(280 if "_280_" in m else 28), repetitions=reps, mc_se=mc)
        for j, k in enumerate(METRICS):
            row[k] = means[i, j]
            row[k + "_lo"], row[k + "_hi"] = intervals[:, i, j]
        rows.append(row)
    summary = pd.DataFrame(rows)
    diagnostics = []
    for key in f.files:
        if key.startswith("diag_"):
            v = f[key]
            lo, hi = np.quantile(replicate(draws, summed(v), bins), [0.025, 0.975])
            diagnostics.append(dict(**info, stat=key[5:], mean=equal(site, v), lo=lo, hi=hi))
    pairs = []
    for m, r in pairset(models):
        i, j = models.index(m), models.index(r)
        z = sampled[:, i, :] - sampled[:, j, :]
        lo, hi = np.quantile(z, [0.025, 0.975], axis=0)
        hold = site_means[:, i, :] - site_means[:, j, :]
        row = dict(**info, model=m, reference=r, sites_lower=(hold[:, 0] < 0).sum())
        for k, metric in enumerate(METRICS):
            row[metric] = means[i, k] - means[j, k]
            row[metric + "_lo"], row[metric + "_hi"] = lo[k], hi[k]
        row["crps_relative_pct"] = 100 * (means[i, 0] / means[j, 0] - 1)
        row["rel_lo"], row["rel_hi"] = np.quantile(100 * z[:, 0] / sampled[:, j, 0], [0.025, 0.975])
        pairs.append(row)
    ratios = []
    for m in models:
        if not (m.startswith("blocks_") or m.startswith("sixhour_")):
            continue
        tag = "flat" if m.startswith("sixhour_") else m.split("_")[-1]
        z = models.index("blocks_1_" + tag)
        i = models.index(m)
        j = models.index("historical_" + tag)
        den = sampled[:, z, 0] - sampled[:, j, 0]
        if i == z or (den <= 0).any():
            continue
        lo, hi = np.quantile(100 * (sampled[:, z, 0] - sampled[:, i, 0]) / den, [0.025, 0.975])
        pct = 100 * (means[z, 0] - means[i, 0]) / (means[z, 0] - means[j, 0])
        ratios.append(dict(**info, model=m, percent_gain_recovered=pct, lo=lo, hi=hi))
    if main and block == 14:
        archived = pd.read_csv(PAPER / "robustness/dependence/scores.csv").set_index("method")
        check = summary.set_index("model")
        for a, b in [
            ("historical", "historical_flat"),
            ("common28", "common_flat"),
            ("shuffle_slots", "blocks_1_flat"),
            ("shuffle_six_hours", "blocks_12_flat"),
        ]:
            for key in ["crps", "coverage", "width", "bias"]:
                for s in ["", "_lo", "_hi"]:
                    assert abs(archived.loc[a, key + s] - check.loc[b, key + s]) < 1e-7, (
                        a,
                        key + s,
                    )
        print(
            "All 48 estimates and limits for the four archived controls agree to 1e-7.", flush=True
        )
    if block == 14:
        print(
            period,
            summary[
                ["model", "crps", "coverage", "width", "bias", "below_p10", "above_p90", "mc_se"]
            ]
            .round(3)
            .to_string(index=False),
            flush=True,
        )
    return dict(
        scores=summary,
        pairs=pd.DataFrame(pairs),
        recovery=pd.DataFrame(ratios),
        diagnostics=pd.DataFrame(diagnostics),
    )


def main():
    out = []
    for period, block in [("test", 14), ("earlier", 14), ("test", 7), ("test", 28)]:
        out.append(summarise(period, block))
        for key in out[0]:
            pd.concat([tab[key] for tab in out], ignore_index=True).to_csv(
                HERE / (key + ".csv"), index=False, float_format="%.8f"
            )


if __name__ == "__main__":
    main()
