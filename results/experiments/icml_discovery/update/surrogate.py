"""Fit intraday updates using past meter data without any archived predictions.
The calendar and raw meter history produce cheap daily trajectory proxies."""

import train as fitted
from train import *

CACHE = Path(os.environ["RUN_CACHE"])


def historical(meta, y):
    with np.load(S.parent / "hospital_forecast_v2" / "panel.npz") as a:
        daily = a["y"].astype(float).reshape(-1, 48, 77).transpose(0, 2, 1)
        clock = a["clock_change"][::48].astype(bool)
        dates = pd.DatetimeIndex(a["day"][::48])
        holiday = a["holiday"][::48].astype(bool)
    eligible = np.isfinite(daily).all(2) & ~clock[:, None]
    start = dates.searchsorted("2024-06-01")
    dow = dates.dayofweek.to_numpy()
    typ = (dow >= 5) | holiday
    simple = []
    smart = []
    days = []
    truth = []
    for j in meta.j.unique():
        ix = np.flatnonzero(meta.j.to_numpy() == j)
        avg = daily[eligible[:, j] & (dates < "2024-06-01"), j].mean()
        z = daily[:, j] / avg
        old = np.flatnonzero(eligible[:, j])
        for i in ix:
            t = meta.day.iloc[i] + start
            assert np.allclose(z[t], y[i])
            h = old[old <= t - 2][-84:]
            assert len(h) >= 28
            bytype = h[-28:][typ[h[-28:]] == typ[t]]
            if not len(bytype):
                bytype = h[-28:]
            match = bytype[np.floor((np.arange(28) + 0.5) * len(bytype) / 28).astype(int)]
            simple.append(z[match])
            # A second proxy uses recent days and weekday, with the older paths rescaled to a recent level.
            sel = h[typ[h] == typ[t]][-28:]
            if not len(sel):
                sel = h[-28:]
            idx = sel[np.floor((np.arange(28) + 0.5) * len(sel) / 28).astype(int)]
            like = sel[dow[sel] == dow[t]][-5:]
            if len(like) < 2:
                like = sel[-5:]
            center = 0.45 * np.median(z[like], 0) + 0.55 * np.median(z[sel[-6:]], 0)
            paths = z[idx]
            med = np.median(paths, 0)
            smart.append(np.maximum(0.0, center + 0.85 * (paths - med)))
            truth.append(z[t])
            days.append(i)
    assert np.array_equal(days, np.arange(len(y)))
    return np.stack(simple), np.stack(smart)


def main():
    task = "nhs"
    meta, tr, va, elig = trainidx(task)
    y = load(task, "train", "y")
    h1, h2 = historical(meta, y)
    for code, panels in [("history_only", [h1]), ("calendar_only", [h2]), ("diverse", [h1, h2])]:
        draws = len(panels)
        fitted.task = "nhs_" + code
        fitted.cache = CACHE
        fitted.meta = pd.concat([meta] * draws, ignore_index=True)
        rep = lambda ix: np.concatenate([ix + len(meta) * i for i in range(draws)])
        fitted.tr, fitted.va, fitted.elig = map(rep, (tr, va, elig))
        seq = [get_features(meta, y, h) for h in panels]
        fitted.f = {
            k: np.concatenate([s[k] for s in seq]).astype("float32")
            for k in ("x", "anchor", "scale")
        }
        fitted.f["target"] = np.tile(
            np.stack([y[:, (o + lead) * 2 - 1] for o in ORIGINS for lead in LEADS], 1), (draws, 1)
        )
        del seq
        print(code, draws, flush=True)
        jobs = [(mode, seed, None) for mode in ("transport", "residual") for seed in SEEDS]
        with mp.get_context("fork").Pool(6) as pool:
            v = pd.DataFrame(sum(pool.map(fitted.train, jobs), []))
            v.to_csv(ROOT / "fits" / f"{fitted.task}.csv", index=False)
            best = (
                v.groupby(["model", "epoch"])
                .crps.mean()
                .reset_index()
                .sort_values("crps")
                .drop_duplicates("model")
            )
            pool.map(
                fitted.train,
                [(r.model, seed, int(r.epoch)) for r in best.itertuples() for seed in SEEDS],
            )
        del fitted.f


if __name__ == "__main__":
    configure()
    main()
