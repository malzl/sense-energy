"""Reconstruct every alternative path in the eight original experiments from prior records."""

from prior import HERE, LOCAL, PUBLIC, SPANS, gather, json, np, os, pd, ranks, sys

# isort: split
from pathlib import Path

import fev_peaks
from joint_pool import TASKS, load

ROOT = BASE = SPANS.parents[2]
os.chdir(ROOT)
cache = Path.home() / ".cache/huggingface/hub/datasets--autogluon--fev_datasets/snapshots"
os.environ.setdefault(
    "FEV_CACHE", str(cache / json.loads((PUBLIC / "fev_tasks.json").read_text())["revision"])
)


def clinical():
    original = sys.path.copy()
    old = sys.modules.pop("score", None)
    try:
        import nhs_source

        return nhs_source
    finally:
        sys.path[:] = original
        sys.modules.pop("score", None)
        if old is not None:
            sys.modules["score"] = old


def check(task):
    if task == "nhs":
        src = clinical()
    elif task.startswith("fev_"):
        items, first, _ = fev_peaks.read(task.removeprefix("fev_"))
    else:
        source = np.load(PUBLIC / (task + ".npz"))
    for phase in ("train", "test"):
        m = pd.read_csv(LOCAL / task / phase / "index.csv")
        alt = load(task, phase, "alt")
        daily = load(task, phase, "daily")
        forecast_scale = None
        if task == "nhs":
            origin = pd.Timestamp(2024 if phase == "train" else 2025, 6, 1)
            case = src.setup(phase == "train")[0]
        n = 0
        lead = []
        minimum = 28
        for j, g in m.groupby("j"):
            if task == "nhs":
                dates = src.date
                y = src.y[:, j]
                targets = dates.get_loc(origin) + g.day.to_numpy()
                valid = np.sort(
                    case.loc[
                        (case.j == j) & ~case.clock_change & case.observed.eq(48), "d"
                    ].to_numpy()
                )
                forecast_scale = y[src.valid[:, j] & (dates < origin)].mean()
                lag = 2
            elif task.startswith("fev_"):
                y, dates = items[j]
                targets = (dates - first).days.get_indexer(g.day)
                valid = np.flatnonzero((np.isfinite(y) & (y >= 0)).all(axis=1))
                forecast_scale = None
                lag = 1
            else:
                y = source["y"][:, j]
                dates = pd.DatetimeIndex(source["dates"])
                targets = g.day.to_numpy()
                valid = np.flatnonzero((np.isfinite(y) & (y >= 0)).all(axis=1))
                first_train = 30 if task == "redset" else dates.get_loc("2013-01-01")
                forecast_scale = y[valid[valid <= first_train - 2]].mean()
                lag = 2
            assert np.all(targets >= 0)
            cut = np.searchsorted(valid, targets - lag, side="right")
            k = np.minimum(cut, 28)
            minimum = min(minimum, k.min())
            ix = valid[
                cut[:, None]
                - k[:, None]
                + np.floor((np.arange(28) + 0.5) * k[:, None] / 28).astype(int)
            ]
            assert (ix <= targets[:, None] - lag).all()
            assert (
                dates[ix[:, -1]].to_numpy(dtype="datetime64[ns]") + np.timedelta64(lag, "D")
                <= dates[targets].to_numpy(dtype="datetime64[ns]")
            ).all()
            lead.extend((targets - ix[:, -1]).tolist())
            if forecast_scale is None:
                scale = np.array(
                    [y[valid[r - k0 : r]].mean() for r, k0 in zip(cut, k, strict=True)]
                )
            else:
                scale = np.full(len(targets), forecast_scale)
            prior = y[ix] / scale[:, None, None]
            if task == "nhs":
                # Historical levels contribute ranks only. All marginal values come
                # from the existing forecast, verified separately by validate_panels.
                prior = gather(np.sort(daily[g.index], axis=1), ranks(prior))
            np.testing.assert_array_equal(prior, alt[g.index])
            n += len(g)
        assert n == len(alt) == len(m)
        yield dict(
            task=task,
            period=phase,
            cases=n,
            matched=n,
            min_prior_days=minimum,
            min_days_between_target_and_latest_donor_start=min(lead),
            max_days_between_target_and_latest_donor_start=max(lead),
            future_records=0,
        )


if __name__ == "__main__":
    out = pd.DataFrame([row for task in TASKS for row in check(task)])
    assert len(out) == 16
    out.to_csv(HERE / "alternative_history_audit.csv", index=False)
    print(out.to_string(index=False))
