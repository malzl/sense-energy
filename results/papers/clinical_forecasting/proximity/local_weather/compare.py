"""One-day ridge forecasts with local or common issued temperatures on identical dates."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PEERS = Path("results/papers/clinical_forecasting/proximity/peers").resolve()
sys.path.insert(0, str(PEERS))
import transfer as ridge  # noqa: E402

np, pd = ridge.np, ridge.pd


def main():
    a, roster = ridge.load_panel()
    roster = roster.sort_values("j")
    assert np.array_equal(roster.j, np.arange(77)) and roster.site.is_unique
    day, y, h, temp, clock, hol, week, eligible = ridge.arrays(a, roster)
    with np.load(ridge.OUT / "inputs/temperature_cases_d01.npz") as f:
        assert f["complete"].all()
        np.testing.assert_array_equal(temp[day.get_indexer(f["day"]), f["j"]], f["future"])
    ref, z = ridge.anomaly(y, h, clock)
    ix = np.flatnonzero(day >= ridge.TRAIN)
    ntrain = int(np.sum(day[ix] < ridge.TEST))
    assert day[ix[ntrain - 2]] == pd.Timestamp("2025-05-30")
    cases = ridge.test_cases(1)
    panel = ridge.Panel(cases, a, roster, block_days=14)
    d = day[ix].get_indexer(cases.day)
    j = cases.j.to_numpy()
    assert d.min() == ntrain and eligible[ix[d], j].all()
    np.testing.assert_array_equal(ix[d] * 48 - 16, cases["last"])
    assert len(panel.y) == 1199016
    distance, allowed = ridge.locations(roster)
    own = ridge.signals(z, ix, ntrain, distance, allowed)["own"]
    raw = y[ix]
    usable = eligible[ix] & np.isfinite(raw).all(2) & ~clock[ix, None]
    count = int(usable[: ntrain - 1].sum())
    assert count == 52678
    # Draw once without inspecting outcomes. Bypass coincident centroids.
    rng = np.random.default_rng(413)
    while True:
        permutation = rng.permutation(len(roster))
        if (distance[np.arange(len(roster)), permutation] > 0).all():
            break
    specs = {
        "local": temp,
        "mean": np.broadcast_to(temp.mean(1, keepdims=True), temp.shape),
        "none": np.zeros_like(temp),
        "permuted": temp[:, permutation],
    }
    # Aggregate and permute the forecast field before constructing nonlinear terms.
    np.testing.assert_allclose(specs["mean"].mean(1), temp.mean(1))
    np.testing.assert_allclose(specs["permuted"].mean(1), temp.mean(1))
    losses, scores = {}, {}
    for model, t in specs.items():
        x, scale, base = ridge.design(ix, h, t, ref, hol, week, day, own)
        # Last 12 columns are the four temperature bands and eight derived features.
        # The penultimate column is a meter contrast common to all arms.
        if model == "local":
            shared, contrast = x[..., :-12].copy(), x[..., -2].copy()
            base_scale = scale.copy()
            base_profile = base.copy()
        else:
            np.testing.assert_array_equal(x[..., :-12], shared)
            np.testing.assert_array_equal(x[..., -2], contrast)
            np.testing.assert_array_equal(scale, base_scale)
            np.testing.assert_array_equal(base, base_profile)
        target = np.clip(raw / scale[..., None], 0, 4) - base
        pred = ridge.forecast(x, target, usable, ntrain)
        loss, n_fallback = ridge.evaluate(pred, scale, raw, base, usable, panel, d, j, ntrain)
        assert n_fallback == 134
        losses[model] = loss
        scores[model] = panel.scaled(loss)
        if model == "local":
            original = pd.read_csv(PEERS / "comparison.csv").query("reference == 'local'")
            np.testing.assert_allclose(original.reference_crps, scores[model], rtol=0, atol=1e-10)
        print(model, scores[model], flush=True)
        del x
    rows = []
    for days in (14, 7, 28):
        sample = panel if days == 14 else ridge.Panel(cases, a, roster, block_days=days)
        for model, reference in [
            ("local", "mean"),
            ("local", "none"),
            ("mean", "none"),
            ("local", "permuted"),
            ("permuted", "mean"),
        ]:
            ci = sample.paired(losses[model], losses[reference], draws=3999, seed=413)
            np.testing.assert_allclose(ci["change"], scores[model] - scores[reference], atol=1e-10)
            rows.append(
                dict(
                    model=model,
                    reference=reference,
                    crps=scores[model],
                    reference_crps=scores[reference],
                    block_days=days,
                    train_site_days=count,
                    test_days=len(np.unique(sample.day)),
                    slots=len(sample.y),
                    **ci,
                )
            )
    result = pd.DataFrame(rows)
    print(result.round(5).to_string(index=False), flush=True)
    result.to_csv(HERE / "comparison.csv", index=False)


if __name__ == "__main__":
    main()
