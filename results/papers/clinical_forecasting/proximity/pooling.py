"""Partial pooling of identical site-level regressions, with pretest selection.

Use pooled covariate scales within each estimation period. The held out test
forecasts are never used to set the pooling weight. No predicted values exported.
"""

from calibration import HERE, OUT, Panel, build, crps13, load_panel, np, optimise, pd


def predict(x, fit, sites, xt, j):
    y, q, h, w = fit
    n = np.bincount(sites, minlength=77)
    assert (n > 0).all()
    global_model = optimise(x, fit)
    shared = xt @ global_model.T
    separate = np.full_like(shared, np.nan)
    for site in range(len(n)):
        ids = sites == site
        subset = (y[ids], q[ids], h[ids], w[ids] * len(n))
        local_model = optimise(x[ids], subset)
        separate[j == site] = xt[j == site] @ local_model.T
    assert np.isfinite(separate).all()
    return separate, shared


def losses(panel, q, h, parameters):
    shift = parameters[:, 0, None, None]
    spread = np.clip(1 + parameters[:, 1, None, None], 0.2, 3.0)
    pred = np.maximum(0, q[:, :, 6, None] + shift * h[:, :, None] + spread * (q - q[:, :, 6, None]))
    return crps13(panel.y, pred[panel.mask])


def main():
    a, r = load_panel()
    fit, xx, train, test, panel, q, h = build("temp")
    y, q0, h0, w = fit
    earlier = pd.read_parquet(OUT / "inputs/confirm.parquet")
    c = earlier.loc[train[: len(earlier)]].reset_index(drop=True)
    s = c.j.to_numpy()
    x = xx["local"][train].copy()
    # Restrict feature scaling to the earlier training sample for validation.
    early = c.day.le("2025-03-30").to_numpy()
    val = c.day.ge("2025-04-01").to_numpy()
    assert c.loc[early, "first"].max() + 47 < c.loc[val, "last"].min()
    info = np.column_stack(
        [
            np.ones(len(c)),
            c.day.dt.weekday >= 5,
            c.holiday.to_numpy(),
            np.log(np.maximum(0.01, h0.mean(1) / r.scale_kwh.to_numpy()[s])),
        ]
    )
    raw = xx["unscaled_local"][train].copy()
    assert np.allclose(raw[:, :4], info)
    mu, sd = raw[early].mean(0), raw[early].std(0)
    mu[0], sd[0] = 0, 1
    z = np.clip((raw - mu) / np.maximum(sd, 1e-5), -5, 5)
    counts = np.bincount(s[early], weights=np.isfinite(y[early]).sum(1))
    w0 = 1 / (77 * r.scale_kwh.to_numpy()[s[early]] * counts[s[early]])
    local, shared = predict(
        z[early], (y[early], q0[early], h0[early], w0), s[early], z[val], s[val]
    )
    pv = Panel(c[val].reset_index(drop=True), a, r)
    scores = {}
    for weight in [0, 0.25, 0.5, 0.75, 1]:
        score = pv.scaled(losses(pv, q0[val], h0[val], (1 - weight) * local + weight * shared))
        scores[weight] = score
    best = min(scores, key=scores.get)
    print("Pretest weight on pooled fit", best, scores, flush=True)
    pd.DataFrame(dict(weight=list(scores), crps=list(scores.values()), slots=len(pv.y))).to_csv(
        HERE / "pooling_validation.csv", index=False
    )
    from compute import test_cases

    local, shared = predict(x, fit, s, xx["local"][test], test_cases(1).j.to_numpy())
    loss = {
        "original": crps13(panel.y, q[panel.mask]),
        "separate": losses(panel, q, h, local),
        "shared": losses(panel, q, h, shared),
        "selected": losses(panel, q, h, (1 - best) * local + best * shared),
    }
    prev = pd.read_csv(HERE / "calibration_temp.csv")
    np.testing.assert_allclose(
        panel.scaled(loss["shared"]), prev.loc[prev.model == "local", "crps"].iloc[0], atol=1.0e-7
    )
    rows = []
    for name in ("separate", "shared", "selected"):
        for ref in ("original", "separate", "shared"):
            if name == ref:
                continue
            u, v = loss[name], loss[ref]
            rows.append(
                dict(
                    model=name,
                    reference=ref,
                    crps=panel.scaled(u),
                    reference_crps=panel.scaled(v),
                    **panel.paired(u, v),
                    slots=len(panel.y),
                )
            )
    result = pd.DataFrame(rows)
    print(result.round(5).to_string(index=False))
    result.to_csv(HERE / "pooling.csv", index=False)


if __name__ == "__main__":
    main()
