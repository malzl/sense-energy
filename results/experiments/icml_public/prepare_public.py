"""Build the ICML public panels. No observations from any clinical site are required."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REVISION = "d3e7e720f4158eab03ebcb021f1cce779cd92acc"
REDFILE = "redset/15T/train-00000-of-00001.parquet"
REDURL = f"https://huggingface.co/datasets/autogluon/fev_datasets/resolve/{REVISION}/{REDFILE}"
REDHASH = "fd4ba158f90f8c8669565efe1a67672b7e5b127cb0da39e674045c2e4e2613fe"
UCIURL = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
NUM = 64


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source(root, url, subpath=None, expected=None):
    f = root / url.split("/")[-1]
    if subpath is not None:
        f = root / subpath
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        if expected is not None and sha(tmp) != expected:
            raise ValueError(f"Incorrect source digest for {f.name}")
        tmp.replace(f)
    digest = sha(f)
    if expected is not None and digest != expected:
        raise ValueError(f"Incorrect source digest for {f.name}")
    return f, digest


def store(name, dates, values, ids, history, metadata, out, excluded=()):
    """Select a sample using only identifiers and the initial history."""
    dates = pd.DatetimeIndex(dates)
    assert np.all(np.diff(dates.to_numpy("datetime64[D]")).astype(int) == 1)
    ids = np.asarray(ids, dtype=str)
    assert len(set(ids)) == len(ids)
    assert values.shape == (len(dates), len(ids), 48)
    assert not np.isinf(values).any() and np.nanmin(values) >= 0
    history_mask = (np.arange(len(dates)) < history) & ~dates.isin(excluded)
    valid = np.isfinite(values[history_mask]).all((0, 2)) & (values[history_mask].sum((0, 2)) > 0)
    # SHA-256 of the UTF-8 benchmark identifier, no salt.
    ix = sorted(np.flatnonzero(valid), key=lambda j: hashlib.sha256(ids[j].encode()).digest())[:NUM]
    assert len(ix) == NUM
    y = values[:, ix].astype(np.float64)
    ids = ids[ix]
    complete = np.isfinite(y).all(2)
    out.mkdir(exist_ok=True, parents=True)
    target = out / f"{name}.npz"
    np.savez_compressed(target, y=y, dates=dates.to_numpy("datetime64[D]"), ids=ids, groups=ids)
    with np.load(target, allow_pickle=False) as a:
        np.testing.assert_equal(a["y"], y)
        np.testing.assert_array_equal(a["ids"], ids)
        np.testing.assert_array_equal(a["groups"], ids)
        np.testing.assert_array_equal(a["dates"], dates.to_numpy("datetime64[D]"))
    metadata.update(
        name=name,
        first=str(dates[0].date()),
        last=str(dates[-1].date()),
        shape=list(y.shape),
        candidate_series=len(valid),
        eligible_series=int(valid.sum()),
        initial_days=history,
        eligibility="Complete observations and positive mean over the initial days excluding flagged dates",
        sample="First 64 eligible IDs in ascending order of SHA-256(UTF-8 ID). No future outcomes used.",
        grouped_by="series ID",
        ids=ids.tolist(),
        flagged_dates=[str(pd.Timestamp(d).date()) for d in excluded],
        complete_days_total=int(complete.sum()),
        all_slots_finite=int(np.isfinite(y).sum()),
        scaling="none",
        y_sha256=hashlib.sha256(y.astype("<f8").tobytes()).hexdigest(),
    )
    (out / f"{name}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        name,
        y.shape,
        metadata["first"],
        metadata["last"],
        "complete days",
        int(complete.sum()),
        "candidates",
        len(valid),
        "eligible",
        int(valid.sum()),
        flush=True,
    )


def redset(root, out):
    path, digest = source(root, REDURL, REDFILE, REDHASH)
    df = pd.read_parquet(path)
    dates = pd.date_range("2024-03-01", periods=90, freq="D")
    grid = pd.date_range(dates[0], periods=90 * 96, freq="15min")
    values = []
    for row in df.itertuples():
        t = pd.DatetimeIndex(row.timestamp)
        assert t.is_unique and t.tz is None and (t.minute % 15 == 0).all()
        source_series = pd.Series(row.target.astype(float), index=t)
        assert (source_series >= 0).all() and (source_series % 1 == 0).all()
        counts = source_series.reindex(grid).to_numpy().reshape(len(dates), 48, 2)
        values.append(counts.sum(-1))
    metadata = dict(
        original="Amazon Redset (2024)",
        url="https://github.com/amazon-science/redset",
        licence="CC BY-NC 4.0",
        benchmark="fev-bench redset_15T",
        benchmark_paper="https://arxiv.org/abs/2509.26468",
        file_url=REDURL,
        source_sha256=digest,
        unit="queries per half-hour",
        transform="Sum 00:00 and 00:15 for 00:00-00:30, and so forth. No imputation, no time-zone conversion. Time labels from FEV.",
        limitation="FEV-selected, nonrepresentative fleet sample. Database instances are not customers. Timestamps are used as supplied, not asserted to refer to customer local time.",
    )
    store("redset", dates, np.stack(values, axis=1), df.id.to_list(), 28, metadata, out)


def electricity(root, out):
    path, digest = source(
        root, UCIURL, expected="f6c4d0e0df12ecdb9ea008dd6eef3518adb52c559d04a9bac2e1b81dcfc8d4e1"
    )
    with ZipFile(path) as z, z.open("LD2011_2014.txt") as f:
        # Keep the header and omit calendar 2011. UCI labels are interval end times.
        df = pd.read_csv(f, sep=";", decimal=",", skiprows=range(1, 365 * 96 + 1), index_col=0)
    dates = pd.date_range("2012-01-01", "2014-12-31", freq="D")
    grid = pd.date_range(dates[0], periods=96 * len(dates), freq="15min")
    end_times = pd.to_datetime(df.index, format="%Y-%m-%d %H:%M:%S").to_numpy("datetime64[s]")
    np.testing.assert_array_equal(
        end_times, grid.to_numpy("datetime64[s]") + np.timedelta64(15, "m")
    )
    assert np.isfinite(df.to_numpy()).all() and (df.to_numpy() >= 0).all()
    values = df.to_numpy().reshape(len(dates), 48, 2, len(df.columns)).mean(2).transpose(0, 2, 1)
    local = pd.date_range(dates[0], periods=len(dates) + 1, tz="Europe/Lisbon", freq="D")
    shifted = dates[np.diff(local.asi8) != np.median(np.diff(local.asi8))]
    assert len(shifted) == 6
    values[dates.isin(shifted)] = np.nan
    metadata = dict(
        original="Trindade, A. (2015). ElectricityLoadDiagrams20112014. UCI Machine Learning Repository.",
        url="https://doi.org/10.24432/C58C86",
        licence="CC BY 4.0",
        file_url=UCIURL,
        source_sha256=digest,
        unit="mean kW per half-hour",
        transform="Portuguese local dates. Average end-labelled 00:15 and 00:30 for the first half-hour and similarly through 24:00. Exclude six clock change days without collapsing the calendar. No imputation.",
        limitation="UCI uses zeros before customers enter the panel. Customer type and physical proximity are unavailable.",
    )
    store("electricity", dates, values, list(df.columns), 90, metadata, out, excluded=shifted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/icml-public")
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("names", nargs="*", default=["redset", "electricity"])
    args = parser.parse_args()
    for name in args.names:
        {"redset": redset, "electricity": electricity}[name](args.cache, args.out)


if __name__ == "__main__":
    main()
