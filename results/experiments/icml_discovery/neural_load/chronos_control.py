"""Chronos-2 sensitivity on native fev hourly load windows (offline, CPU)."""

from prior import (
    GRID,
    HERE,
    Path,
    fill,
    frame,
    gather,
    hashlib,
    np,
    os,
    pairs,
    pd,
    ranks,
    sys,
    torch,
)

# isort: split
from ablations import fit, summarize

os.environ["CUDA_VISIBLE_DEVICES"] = ""
REV = "29ec3766d36d6f73f0696f85560a422f50e8498c"
DIGEST = "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42"


def pipeline():
    from chronos import Chronos2Pipeline

    path = Path(
        os.environ.get(
            "CHRONOS_CACHE",
            Path.home() / ".cache/huggingface/hub/models--amazon--chronos-2/snapshots" / REV,
        )
    )
    with (path / "model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == DIGEST
    p = Chronos2Pipeline.from_pretrained(str(path), device_map="cpu", local_files_only=True)
    p.model.eval()
    return p


def predict(p, h):
    with torch.inference_mode():
        out, _ = p.predict_quantiles(
            torch.tensor(h[:, None], dtype=torch.float32),
            prediction_length=168,
            quantile_levels=GRID.tolist(),
            batch_size=64,
            cross_learning=False,
        )
    return np.maximum(np.sort(torch.cat(out).numpy().astype(float), axis=-1), 0.0)


def panels(task, p):
    y, ts, d, gap, start, first, _ = frame(task)
    assert d == 7 and gap == 0
    # Hold the official forecast origin and step fixed backwards. No fitting row
    # overlaps the label dates of any other fitting or test row for a series.
    n_fit = (start - first) // 7
    first = start - 7 * n_fit
    earliest = first - 28 * 7
    days = np.arange(earliest, len(ts) - d + 1, d)
    assert days.min() >= 28 and days[-1] + 7 == len(ts)
    j, q = pairs(y, days, d)
    assert np.all((q - start) % 7 == 0)
    context = q[:, None] + np.arange(-28, 0)
    assert (context.max(1) == q - 1).all()
    h = fill(y)[j[:, None], context].reshape(len(q), -1)
    assert h.shape[1] == 672 and np.isfinite(h).all()
    norm = h.mean(1)
    assert (norm > 0).all()
    truth = y[j[:, None], q[:, None] + np.arange(7)].reshape(len(q), 168)
    assert np.isfinite(truth).all()
    # Test that including other forecast origins in the same prediction batch
    # does not change this forecast (up to floating point noise).
    torch.set_num_threads(4)
    forecasts = []
    for i in range(0, len(q), 64):
        v = predict(p, h[i : i + 64])
        if i == 0:
            standalone = predict(p, h[:1])
            delta = np.max(np.abs(v[:1] - standalone)) / norm[0]
            assert delta < 1.0e-4, delta
        forecasts.append(v)
    forecasts = np.concatenate(forecasts)
    torch.set_num_threads(1)
    err = (truth - np.median(forecasts, axis=-1)) / np.maximum(
        forecasts[:, :, 24] - forecasts[:, :, 3], 0.01 * norm[:, None]
    )
    result = []
    audits = []
    for train in (True, False):
        idx = np.flatnonzero((q >= first) & (q + d <= start) if train else (q >= start))
        series, dates = j[idx], q[idx]
        donors = []
        for r in idx:
            prior = np.flatnonzero((j == j[r]) & (q + d <= q[r]))[-28:]
            assert 20 <= len(prior) <= 28
            donors.append(prior[np.floor(GRID * len(prior)).astype(int)])
        donors = np.stack(donors)
        assert np.all(j[donors] == series[:, None]) and np.all(q[donors] + 7 <= dates[:, None])
        scale = norm[idx]
        raw = truth[donors] / scale[:, None, None]
        y0 = truth[idx] / scale[:, None]
        margins = forecasts[idx].transpose(0, 2, 1) / scale[:, None, None]
        daily = gather(margins, ranks(err[donors]))
        np.testing.assert_array_equal(np.sort(daily, axis=1), margins)
        meta = pd.DataFrame(
            dict(
                j=series,
                cluster=series,
                day=dates,
                week=ts[dates].dayofweek,
                b=(dates - start) // 14,
            )
        )
        if not train:
            np.testing.assert_allclose(
                (y0 * scale[:, None]).reshape(len(y), -1), y[:, start:].reshape(len(y), -1)
            )
        result.append((meta, daily, raw, y0))
        audits.append(
            dict(
                task=task,
                period="train" if train else "test",
                cases=len(idx),
                first=ts[dates.min()],
                last=ts[dates.max() + 6],
                slots=168,
                context=672,
                latest_context_days=int(np.min(dates - context[idx].max(1))),
                latest_error_days=int(np.min(dates - q[donors].max(1) - 6)),
                max_relative_delta_first_batched=delta,
                series=len(y),
            )
        )
    assert result[0][0].day.max() + 7 <= result[1][0].day.min()
    pd.DataFrame(audits).to_csv(HERE / (task + "_chronos_chronology.csv"), index=False)
    return result


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    torch.set_num_threads(4)
    p = pipeline()
    for task in sys.argv[1:] or (
        "proenfo_gfc14",
        "proenfo_gfc17",
        "entsoe_1H",
        "ercot_1H",
        "proenfo_gfc12",
    ):
        print(task, "start CPU", flush=True)
        train, test = panels(task, p)
        print(task, "forecasted", len(train[0]), len(test[0]), flush=True)
        fit(task, train, test, prior="chronos")
    if len(sys.argv) == 1:
        summarize("chronos")
