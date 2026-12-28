"""Generate weekly demand forecasts on a CPU from official IESO or ONS reports. No scoring."""

import argparse
import hashlib
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
CHECKPOINT = "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42"
CONFIG = "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031"
CONTEXT, DONORS, FIT = 4, 28, 52
START = CONTEXT + DONORS + FIT
GRID = (np.arange(DONORS) + 0.5) / DONORS
ZONES = [
    "Northwest",
    "Northeast",
    "Ottawa",
    "East",
    "Toronto",
    "Essa",
    "Bruce",
    "Southwest",
    "Niagara",
    "West",
]


def ontario(root):
    frames = []
    for line in (HERE / "ontario_sources.sha256").read_text().splitlines():
        sha, filename = line.split()
        path = root / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"{filename} does not match the IESO archive used in this study")
        d = pd.read_csv(path, skiprows=3)
        assert list(d.columns[3:13]) == ZONES and d.Hour.between(1, 24).all()
        d.index = pd.to_datetime(d.Date) + pd.to_timedelta(d.Hour - 1, unit="h")
        assert d.index.year.min() == d.index.year.max() == int(path.stem[-4:])
        frames.append(d[ZONES])
    raw = pd.concat(frames)
    full = pd.date_range("2019-01-01", "2025-12-31 23:00", freq="h")
    missing = pd.DatetimeIndex(["2025-05-01 00:00"])
    assert full.difference(raw.index).equals(missing)
    assert raw.index.equals(full.difference(missing)) and raw.notna().all().all()
    # Restrict to nonnegative zones on the estimation period only.
    valid = raw.loc[:"2020-08-16"].ge(0).all()
    assert valid.index[~valid].tolist() == ["Bruce"]
    d = raw.loc[:, valid].reindex(full).loc["2019-01-07":"2025-12-28"]
    assert d.shape == (364 * 168, 9) and (d.dropna() >= 0).all().all()
    return d


def brazil(root):
    frames = []
    for line in (HERE / "brazil_sources.sha256").read_text().splitlines():
        sha, filename = line.split()
        path = root / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"{filename} does not match the ONS archive used in this study")
        d = pd.read_csv(path, sep=";", parse_dates=["din_instante"])
        assert d.din_instante.dt.year.eq(int(path.stem[-4:])).all()
        f = d.pivot(index="din_instante", columns="id_subsistema", values="val_cargaenergiahomwmed")
        assert list(f.columns) == ["N", "NE", "S", "SE"]
        frames.append(f)
    raw = pd.concat(frames)
    assert raw.index.equals(pd.date_range("2020-01-01", "2025-12-31 23:00", freq="h"))
    assert np.isfinite(raw).all().all() and (raw > 0).all().all()
    d = raw.loc["2020-01-06":"2025-12-28"]
    assert d.shape == (312 * 168, 4)
    return d


def read(root, task):
    d = {"ontario": ontario, "brazil": brazil}[task](root)
    starts = d.index[::168]
    assert (starts.weekday == 0).all() and (starts.hour == 0).all()
    assert starts[START] == pd.Timestamp("2020-08-17" if task == "ontario" else "2021-08-16")
    # Filled readings are visible to the forecaster only in a past context.
    loads = d.to_numpy(float).T.reshape(-1, 168)
    filled = d.fillna(d.shift(168)).to_numpy(float).T.reshape(-1, 168)
    assert np.isfinite(filled).all()
    series = np.repeat(np.arange(d.shape[1]), len(starts))
    week = np.tile(np.arange(len(starts)), d.shape[1])
    complete = np.isfinite(loads).all(1)
    assert (~complete).sum() == (9 if task == "ontario" else 0)
    idx = np.flatnonzero((week >= CONTEXT) & complete)
    past = idx[:, None] + np.arange(-CONTEXT, 0)
    assert (series[idx, None] == series[past]).all()
    X = filled[past].reshape(len(idx), -1)
    assert X.shape == (3231 if task == "ontario" else 1232, 672) and (X.mean(1) > 0).all()
    dates = starts[week[idx]]
    return X, loads[idx], dates, series[idx], week[idx]


def split(dates, series, week, task):
    for name in ("train", "test"):
        part = (week >= START - FIT) & (week < START) if name == "train" else week >= START
        pos = np.flatnonzero(part)
        nseries, cases, blocks = (9, 279, 140) if task == "ontario" else (4, 228, 114)
        assert len(pos) == nseries * (52 if name == "train" else cases)
        ids = series[pos]
        day = (week[pos] - START) * 7
        meta = pd.DataFrame(
            dict(
                j=ids, cluster=ids, day=day, b=day // 14, week=dates[pos].dayofweek, date=dates[pos]
            )
        )
        assert not meta.duplicated(["j", "date"]).any()
        assert meta.week.eq(0).all() and meta.b.nunique() == (26 if name == "train" else blocks)
        # Within each zone the omitted week is removed before indexing past errors.
        donors = pos[:, None] + np.arange(-DONORS, 0)
        assert donors.min() >= 0 and (series[donors] == ids[:, None]).all()
        assert (week[donors] < week[pos, None]).all()
        assert np.all((dates[pos] - dates[donors[:, -1]]).days >= 7)
        yield name, pos, meta, donors


def save_npz(file, **kwargs):
    temporary = file.with_suffix(".partial.npz")
    np.savez(temporary, **kwargs)
    temporary.replace(file)


def prepare(raw, output, task):
    output.mkdir(parents=True, exist_ok=True)
    X, y, dates, series, week = data = read(raw, task)
    for name, pos, meta, _donors in split(dates, series, week, task):
        save_npz(
            output / f"{task}_{name}_contexts.npz",
            context=X[pos],
            series=meta.j.to_numpy(),
            block=meta.b.to_numpy(),
        )
        meta.to_csv(output / f"chronos_{task}_{name}_meta.csv", index=False)
        print(name, len(meta), meta.date.min(), meta.date.max(), meta.b.nunique(), flush=True)
    return data


def predict(X, model_path, threads):
    import torch
    from chronos import Chronos2Pipeline

    with (model_path / "model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == CHECKPOINT
    assert hashlib.sha256((model_path / "config.json").read_bytes()).hexdigest() == CONFIG
    torch.set_num_threads(threads)
    model = Chronos2Pipeline.from_pretrained(
        str(model_path), device_map="cpu", local_files_only=True
    )
    model.model.eval()
    assert model.model.device.type == "cpu"

    def batch(x):
        with torch.inference_mode():
            result, _ = model.predict_quantiles(
                torch.tensor(x[:, None], dtype=torch.float32),
                prediction_length=168,
                quantile_levels=GRID.tolist(),
                batch_size=64,
                cross_learning=False,
            )
        return np.maximum(0.0, np.sort(torch.cat(result).numpy().astype(float), axis=-1))

    q = []
    for i in range(0, len(X), 64):
        v = batch(X[i : i + 64])
        if i == 0:
            drift = np.max(np.abs(batch(X[:1]) - v[:1])) / X[0].mean()
            assert drift < 1.0e-4
        q.append(v)
        if i % 512 == 0:
            print("Forecasts prepared", i + len(v), "/", len(X), flush=True)
    q = np.concatenate(q)
    assert q.shape == (len(X), 168, 28)
    assert np.isfinite(q).all() and (q >= 0).all() and (np.diff(q, axis=2) >= 0).all()
    return q


def rank_paths(data, q, output, task):
    X, y, dates, series, week = data
    scale = X.mean(1)
    # Calculate errors only for records used as donors at a later origin.
    # Donors are complete previous weeks of the same zone. No scores are computed.
    for name, pos, _meta, donors in split(dates, series, week, task):
        centre = np.median(q, axis=-1)
        spread = np.maximum(q[:, :, 24] - q[:, :, 3], 0.01 * scale[:, None])
        errors = (y[donors] - centre[donors]) / spread[donors]
        ranks = errors.argsort(axis=1, kind="stable").argsort(axis=1)
        marginals = q[pos].transpose(0, 2, 1) / scale[pos, None, None]
        h = np.take_along_axis(marginals, ranks, axis=1)
        np.testing.assert_array_equal(np.sort(h, axis=1), marginals)
        target = y[pos] / scale[pos, None]
        levels = y[donors] / scale[pos, None, None]
        save_npz(output / f"chronos_{task}_{name}_x.npz", h=h, y=target)
        np.save(output / f"chronos_{task}_{name}_other.npy", levels)
        print(name, h.shape, target.shape, "saved", flush=True)


def main(task):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="directory with the annual CSVs")
    parser.add_argument("model", type=Path, help=f"Chronos-2 checkpoint {REVISION}")
    parser.add_argument("output", type=Path, help="private forecast directory")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--contexts-only", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for data and date checks")
    os.umask(0o077)
    data = prepare(args.raw, args.output, task)
    if not args.contexts_only:
        q = predict(data[0], args.model, args.threads)
        rank_paths(data, q, args.output, task)
