"""Estimate pooled and local peak calibration by CRPS on the year before testing."""

from calibration import optimise
from peak_calibration import DRAWS, HERE, SEED, crps13, extract, load_panel, np, pd


def estimate(y, q, h, s, x, ix, offset=None):
    n = np.bincount(ix, minlength=s.size)
    w = 1 / (n[ix] * s[ix] * np.sum(n > 0))
    return optimise(x, (y[:, None], q[:, None, :], h[:, None], w), offset=offset)


def compare(kind, arm, a, r):
    tr, scale, features = extract(True, kind, arm, a, r, features=True)
    te, other, xt = extract(False, kind, arm, a, r, features=True)
    np.testing.assert_array_equal(scale, other)
    fit = np.isfinite(tr[..., 0])
    score = np.isfinite(te[..., 0])
    i, j = np.nonzero(fit)[1], np.nonzero(score)[1]
    y, q = tr[..., 0][fit], tr[..., 1:][fit]
    yt, qt = te[..., 0][score], te[..., 1:][score]
    h = np.maximum(0.01 * scale[i], q[:, 11] - q[:, 1])
    ht = np.maximum(0.01 * scale[j], qt[:, 11] - qt[:, 1])
    mu, sd = features[fit].mean(0), features[fit].std(0)
    x = np.column_stack([np.ones(len(i)), np.clip((features[fit] - mu) / sd, -5, 5)])
    te_features = xt
    xt = np.column_stack([np.ones(len(j)), np.clip((xt[score] - mu) / sd, -5, 5)])
    assert np.isfinite(x).all() and np.isfinite(xt).all()
    predictions = {"original": qt}
    for model, k in (("constant", 1), ("profile", x.shape[1])):
        u = x[:, :k]
        v = xt[:, :k]
        pooled = estimate(y, q, h, scale, u, i)
        shared = v @ pooled.T
        local = np.full_like(shared, np.nan)
        for group in range(len(scale)):
            idx = i == group
            b = estimate(y[idx], q[idx], h[idx], scale, u[idx], i[idx])
            local[j == group] = v[j == group] @ b.T
        for key, p in [("pooled", shared), ("local", local)]:
            pred = (
                qt[:, 6, None]
                + ht[:, None] * p[:, 0, None]
                + np.clip(1 + p[:, 1, None], 0.2, 3) * (qt - qt[:, 6, None])
            )
            predictions[model + "_" + key] = np.maximum(0, pred)
    # Confirm that transfer to a trust remains possible with its calibration
    # period completely withheld. Original meter histories and forecast
    # denominators are retained at the target. Refit standardisation each time.
    owner = r.trust.to_numpy() if kind == "site" else np.arange(len(scale))
    x0 = features[fit]
    held = np.full_like(qt, np.nan)
    transfer = held.copy()
    for trust in np.unique(owner):
        src = owner[i] != trust
        dst = owner[j] == trust
        assert not set(i[src]).intersection(j[dst])
        mu0, sd0 = x0[src].mean(0), x0[src].std(0)

        def standardise(values, mu0=mu0, sd0=sd0):
            return np.column_stack([np.ones(len(values)), np.clip((values - mu0) / sd0, -5, 5)])

        b = estimate(y[src], q[src], h[src], scale, standardise(x0[src]), i[src])
        u = standardise(te_features[score][dst]) @ b.T
        held[dst] = (
            qt[dst, 6, None]
            + ht[dst, None] * u[:, 0, None]
            + np.clip(1 + u[:, 1, None], 0.2, 3) * (qt[dst] - qt[dst, 6, None])
        )
        # Fit slopes using other trusts only. At the target trust, fit
        # only local offsets to the earlier year with these slopes frozen.
        train_ids, keys = np.unique(i[src], return_inverse=True)
        eye = np.eye(len(train_ids)) * np.sqrt(len(train_ids))
        reg = np.column_stack([eye[keys], standardise(x0[src])[:, 1:]])
        b = estimate(y[src], q[src], h[src], scale, reg, i[src])
        slopes = b[:, len(train_ids) :]
        for target in np.flatnonzero(owner == trust):
            init = i == target
            eval_rows = j == target
            fixed = standardise(x0[init])[:, 1:] @ slopes.T
            offsets = estimate(
                y[init], q[init], h[init], scale, np.ones((init.sum(), 1)), i[init], offset=fixed
            )
            u = standardise(te_features[score][eval_rows])[:, 1:] @ slopes.T + offsets.T
            v = qt[eval_rows, 6, None]
            transfer[eval_rows] = (
                v
                + ht[eval_rows, None] * u[:, 0, None]
                + np.clip(1 + u[:, 1, None], 0.2, 3) * (qt[eval_rows] - v)
            )
    predictions["other_slopes"] = np.maximum(0, transfer)
    predictions["held_out"] = np.maximum(0, held)
    # Estimate unit-specific offsets and common slopes. Multiply each indicator
    # by sqrt(N) so ridge penalises the average squared offset, not their sum.
    eye = np.eye(len(scale)) * np.sqrt(len(scale))
    design = np.column_stack([eye[i], x[:, 1:]])
    b = estimate(y, q, h, scale, design, i)
    u = np.column_stack([eye[j], xt[:, 1:]]) @ b.T
    predictions["shared_slopes"] = np.maximum(
        0,
        qt[:, 6, None]
        + ht[:, None] * u[:, 0, None]
        + np.clip(1 + u[:, 1, None], 0.2, 3) * (qt - qt[:, 6, None]),
    )
    fields = {}
    for name, p in predictions.items():
        assert (np.diff(p, axis=1) >= 0).all()

        def restore(v):
            out = np.zeros(score.shape)
            out[score] = v
            return out

        fields[name] = {
            "crps": restore(100 * crps13(yt, p) / scale[j]),
            "coverage": restore(100 * ((yt >= p[:, 1]) & (yt <= p[:, 11]))),
            "width": restore(100 * (p[:, 11] - p[:, 1]) / scale[j]),
        }
    ctrl = pd.read_csv(HERE / "peak_calibration.csv")
    sample = ctrl[
        (ctrl.target == kind)
        & (ctrl.inputs == arm)
        & (ctrl.block == 14)
        & (ctrl.reference == "original")
    ]
    output = []
    for block in (7, 14, 28):
        n = (len(score) + block - 1) // block
        w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), DRAWS)[
            :, np.arange(len(score)) // block
        ]
        den = w @ score
        ok = (den > 0).all(1)
        comparisons = [(k, "original") for k in fields if k != "original"] + [
            ("constant_pooled", "constant_local"),
            ("profile_pooled", "profile_local"),
            ("profile_pooled", "constant_pooled"),
            ("shared_slopes", "constant_local"),
            ("shared_slopes", "profile_local"),
            ("shared_slopes", "profile_pooled"),
            ("held_out", "profile_pooled"),
            ("other_slopes", "constant_local"),
            ("other_slopes", "shared_slopes"),
        ]
        for name, ref in comparisons:
            for metric, vals in fields[name].items():
                base = fields[ref][metric]
                points = vals.sum(0) / score.sum(0)
                reference = base.sum(0) / score.sum(0)
                if ref == "original":
                    np.testing.assert_allclose(
                        reference.mean(),
                        sample.loc[sample.metric == metric, "base"].iloc[0],
                        atol=1.0e-7,
                    )
                dist = ((w[ok] @ (vals - base)) / den[ok]).mean(axis=1)
                lo, hi = np.quantile(dist, [0.025, 0.975])
                delta = points - reference
                omitted = np.array([delta[owner != trust].mean() for trust in np.unique(owner)])
                output.append(
                    dict(
                        omit_min=omitted.min(),
                        omit_max=omitted.max(),
                        target=kind,
                        inputs=arm,
                        metric=metric,
                        block=block,
                        model=name,
                        reference=ref,
                        estimate=points.mean(),
                        base=reference.mean(),
                        change=(points - reference).mean(),
                        lo=lo,
                        hi=hi,
                        lower=np.sum(points < reference),
                        units=len(scale),
                        training_days=len(y),
                        test_days=len(yt),
                        dates=score.any(1).sum(),
                        draws=ok.sum(),
                    )
                )
    out = pd.DataFrame(output)
    print(out.query("block==14 and metric!='width'").round(4).to_string(index=False), flush=True)
    return out


if __name__ == "__main__":
    a, r = load_panel()
    rows = [
        compare(kind, arm, a, r.sort_values("j"))
        for arm in ("temp", "flag")
        for kind in ("site", "trust")
    ]
    pd.concat(rows, ignore_index=True).to_csv(HERE / "conditional_peaks.csv", index=False)
