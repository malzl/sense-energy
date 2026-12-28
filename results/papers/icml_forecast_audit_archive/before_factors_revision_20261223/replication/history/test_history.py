"""CPU checks with no downloaded weights and no real data."""

import history as h
import numpy as np
import pandas as pd
import torch


def test_trace_matches_stock_draws():
    data = np.arange(4 * 2500, dtype="f").reshape(4, 1, -1)
    data[:, :, 200:225] = np.nan
    ds = h.Chronos2Dataset(data, 2048, 63, 32, 16, min_past=1, mode=h.DatasetMode.TRAIN)
    np.random.seed(42)
    stock = next(iter(ds))
    next_draw = np.random.randint(10000)
    np.random.seed(42)
    draws = []
    with h.observe(draws):
        seen = next(iter(ds))
    assert np.random.randint(10000) == next_draw
    for key in ["context", "future_target", "group_ids", "future_covariates"]:
        torch.testing.assert_close(stock[key], seen[key], equal_nan=True)
    for i, (s, o) in enumerate(draws):
        n = min(o, 2048)
        np.testing.assert_array_equal(stock["context"][i, -n:].numpy(), data[s, 0, o - n : o])
        np.testing.assert_array_equal(stock["future_target"][i].numpy(), data[s, 0, o : o + 63])


def test_inference_retry(monkeypatch):
    tried = []

    def fake_score(pipe, d, rows, batch):
        tried.append(batch)
        if batch > 16:
            raise torch.cuda.OutOfMemoryError()
        return "ok"

    monkeypatch.setattr(h, "score", fake_score)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    assert h.bounded_score(None, None, None, 64) == "ok"
    assert tried == [64, 32, 16]


def test_exposure_and_later_calendar():
    cut = 600
    d = dict(
        x=np.ones((2, 1000 * 48), "f"),
        g=np.arange(2),
        j=np.arange(2),
        origin=np.repeat(cut * 48 - 15, 2),
        ends=[cut * 48 - 15],
    )
    _, begin, end = h.period(d)
    assert end < d["origin"].min() - 336
    o = 320 * 48 - h.GAP
    # Two identical origins, one offset by 20 slots and one missing all labels.
    d["x"][0, begin + 5 : begin + 68] = np.nan
    schedule = np.array([[0, o - begin], [0, o - begin], [1, o - begin + 20], [0, 5]])
    rows, counts = h.cases(d, schedule)
    on_day = rows.query("period == 'training' and day == 320").sort_values("site")
    assert on_day.covered.tolist() == [48, 43]
    assert on_day.exact.tolist() == [True, False]
    assert counts["missing_all"] == 1 and counts["repeated_origins"] == 1
    sample = rows[rows.period == "sampled"]
    matched = rows[rows.period == "matched"]
    assert sample.origin.tolist() == [o, o + 20]
    np.testing.assert_array_equal(matched.origin.to_numpy(), sample.origin.to_numpy() + h.YEAR)
    values = np.ones((len(rows), 2, 3))
    values[rows.period == "training", 1, 2] = 0.9
    estimates, gaps = h.summary(rows, values, reps=48)
    subset = estimates.query("period == 'training' and short == 336").iloc[0]
    np.testing.assert_allclose(subset.after_gain, 10)
    np.testing.assert_allclose(gaps.query("base == 'training' and short == 336").change, -10)


def test_discrete_crps():
    rng = np.random.default_rng(42)
    q = rng.normal(size=(4, 48, 9))
    y = rng.normal(size=(4, 48))
    scale = np.arange(1, 5)
    w = np.array([0.15] + [0.1] * 7 + [0.15])
    p = np.sort(q, axis=2)
    spread = np.abs(p[..., :, None] - p[..., None, :])
    loss = np.abs(y[..., None] - p) @ w - (spread @ w @ w) / 2
    np.testing.assert_allclose(h.crps(q, y, scale), 100 * loss.mean(1) / scale)


def test_tiny_fit_and_horizon(tmp_path):
    h.set_seed(42)
    config = h.Chronos2Model.config_class(
        d_model=32,
        d_ff=48,
        num_layers=1,
        num_heads=2,
        d_kv=16,
        chronos_config=dict(
            context_length=2048,
            output_patch_size=16,
            input_patch_size=16,
            input_patch_stride=16,
            max_output_patches=4,
            use_reg_token=True,
            quantiles=[0.01] + [i / 20 for i in range(1, 20)] + [0.99],
        ),
    )
    pipe = h.Chronos2Pipeline(model=h.Chronos2Model(config))
    x = np.random.default_rng(42).standard_normal((4, 3100)).astype("f")
    params = [p.detach().clone() for p in pipe.model.parameters()]
    model, trace = h.fit(pipe, x, 2, 42, tmp_path, expected=False)
    assert trace.shape == (64, 2)
    for p, q in zip(params, pipe.model.parameters(), strict=True):
        torch.testing.assert_close(p, q)
    rows = pd.DataFrame(dict(site=[0, 1], origin=[2400, 2400]))
    out = h.score(model, dict(x=x, scale=np.ones(4)), rows, 2)
    for col, n in enumerate(h.LENGTHS):
        pred, _ = model.predict_quantiles(x[:2, None, 2400 - n : 2400], prediction_length=63)
        q = torch.cat(pred).numpy()[:, 15:63]
        np.testing.assert_allclose(out[:, col], h.crps(q, x[:2, 2415:2463], np.ones(2)), rtol=1e-5)
