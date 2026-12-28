"""Preserve the full validation rule from the 168-hour fev ablation."""

from additional import HERE, cc, np, panels, pd, repair

# isort: split
import sys

import weekly_controls as wc

LEVELS = ("peak", "total", "ramp")


def baselines(task, train, test):
    a, t, x, Q, vs = wc.design(train, True)
    b, z, x1, R, scores = wc.design(test, False)
    meta = train[0]
    starts = np.unique(meta.day)
    first = starts[4 * len(starts) // 5]
    fit = np.flatnonzero(meta.day.to_numpy() + 7 <= first)
    valid = np.flatnonzero(meta.day.to_numpy() >= first)
    assert meta.day.iloc[fit].max() + 7 <= meta.day.iloc[valid].min()
    assert meta.day.max() + 7 <= test[0].day.min()
    m = repair.mass(meta)
    val = {name: v[valid] for name, v in vs.items()}
    val.update(
        wc.extra(
            wc.subset(train, fit), wc.subset(train, valid), tuple(wc.GAUSS) + wc.ANALOGUES, 2027
        )
    )
    val.update(
        wc.direct(
            (a[fit], t[fit], x[fit], Q[fit]),
            (a[valid], t[valid], x[valid]),
            repair.mass(meta.iloc[fit]),
        )
    )
    tab = pd.DataFrame(
        [
            dict(
                task=task,
                method=k,
                score=100 * repair.mass(meta.iloc[valid]) @ v,
                fit_weeks=meta.day.iloc[fit].nunique(),
                validation_weeks=meta.day.iloc[valid].nunique(),
                validation_start=meta.date.iloc[valid].min(),
                validation_last_origin=meta.date.iloc[valid].max(),
            )
            for k, v in val.items()
        ]
    )

    def best(names):
        sub = tab[tab.method.isin(names)]
        return sub.loc[sub.score.idxmin(), "method"]

    pool = wc.PATS + wc.ANALOGUES + tuple(wc.GAUSS)
    choice = {
        "joint_control": best(pool),
        "scalar": best(wc.SCALAR),
        "any_control": best(pool + wc.SCALAR),
        "analogue": best(wc.ANALOGUES),
        "gaussian_fit": best(wc.GAUSS),
    }
    print(task, choice, flush=True)
    for k, v in choice.items():
        tab["selected_" + k] = tab.method == v
    tab.to_csv(HERE / f"{task}_validation.csv", index=False)
    scores.update(wc.extra(train, test, [choice["analogue"], choice["gaussian_fit"]], 1709))
    scores.update(wc.direct((a, t, x, Q), (b, z, x1), m))
    scores.update({key: scores[name] for key, name in choice.items()})
    result = {name: dict(ramp=100 * score) for name, score in scores.items()}
    scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    norm = Q / scale[None, :, None, None]
    for key, obj in (("composite", norm.mean(1)), ("ramp", norm[:, 2])):
        w = repair.solve(np.einsum("i,ijk->jk", m, obj))
        val = np.einsum("j,ihjk,k->ih", w, R, w)
        result["static_" + key] = {metric: 100 * val[:, k] for k, metric in enumerate(LEVELS)}
    for k, name in enumerate(wc.SMOOTH):
        result[name] = {metric: 100 * R[:, j, k, k] for j, metric in enumerate(LEVELS)}
    return result, choice


def scores(panel, cap, train):
    _, h, _, y = panel
    parts = []
    for lo in range(0, len(y), 96):
        sl = slice(lo, lo + 96)
        z = h[sl]
        laws = list(repair.laws(z, cap, lo + (413 if train else 1709)))
        vals = np.stack(laws, axis=1)
        if cap == -np.inf:
            np.testing.assert_array_equal(
                np.sort(vals, axis=2), np.broadcast_to(np.sort(z, axis=1)[:, None], vals.shape)
            )
        else:
            for v in laws:
                repair.checked(v, z, cap, False)
        obs = repair.targets(y[sl])
        q = np.ascontiguousarray(repair.targets(vals).transpose(0, 3, 1, 2))
        q.sort(-1)
        g = repair.grams(q, obs)
        np.testing.assert_allclose(
            g.diagonal(axis1=-2, axis2=-1), repair.crps(q, obs[:, :, None]), atol=1.0e-9, rtol=0.0
        )
        parts.append((q[:, 0], g))
    peaks, g = [np.concatenate(v) for v in zip(*parts, strict=True)]
    return peaks, g


def variants(task, train, test, cap):
    _, Q = scores(train, cap, True)
    peaks, R = scores(test, cap, False)
    m = repair.mass(train[0])
    weights = {}
    scale = np.einsum("i,ihjk->hjk", m, Q)[:, 0, 0]
    G = Q / scale[None, :, None, None]
    for key, obj in (("joint_fit", G[:, 1:].mean(1)), ("ramp_fit", G[:, 2])):
        weights[key] = repair.solve(np.einsum("i,ijk->jk", m, obj))
    eye = np.eye(len(repair.KEY))
    for k in ("twice", "smooth"):
        weights[k] = eye[repair.KEY.index(k)]
    tag = "free" if cap == -np.inf else "protected" + str(round(cap * 100))
    predictions = {}
    logs = []
    for key, w in weights.items():
        score = np.einsum("j,ihjk,k->ih", w, R, w)
        if tag != "free":
            np.testing.assert_allclose(score[:, 0], R[:, 0, 0, 0], atol=1.0e-10, rtol=0.0)
            score[:, 0] = R[:, 0, 0, 0]
        predictions[tag + "_" + key] = {
            metric: 100 * score[:, k] for k, metric in enumerate(LEVELS)
        }
        # Exact identity of equally weighted empirical peak distributions via a
        # Wasserstein-1 distance to the initial sorted sample, ignoring solver dust.
        u = np.abs(peaks - peaks[:, :1]).mean(-1)
        if tag != "free":
            assert not u.any()
        changed = (u[:, w > 1.0e-10] > 0).any(1)
        # Exact 1D transport for a mixture against the original. Integrate the
        # absolute difference in CDFs over all unique support intervals.
        x = peaks.reshape(len(peaks), -1)
        order = x.argsort(1)
        steps = np.repeat((w - eye[0]) / peaks.shape[-1], peaks.shape[-1])
        cdf = np.cumsum(steps[order], axis=1)[:, :-1]
        gaps = np.diff(np.take_along_axis(x, order, axis=1), axis=1)
        distance = (gaps * np.abs(cdf)).sum(1)
        if tag != "free":
            assert np.max(distance) < 1.0e-12
        if key in ("smooth", "twice"):
            np.testing.assert_allclose(distance, u @ w, atol=1.0e-12, rtol=0.0)
        for period, weeks in periods(task):
            meta = test[0].iloc[-weeks:]
            mm = repair.mass(meta)
            logs.append(
                dict(
                    task=task,
                    period=period,
                    method=tag + "_" + key,
                    changed_fraction=mm @ (distance[-weeks:] > 1.0e-10),
                    peak_w1=100 * mm @ distance[-weeks:],
                    any_changed_component=mm @ changed[-weeks:],
                    **dict(zip(repair.KEY, w, strict=True)),
                )
            )
    return predictions, logs


def periods(task):
    return [("full", 0), ("last260", 260), ("last40", 40)] if task == "neso" else [("full", 0)]


def compare(task, meta, scores, choice):
    names = [
        "history",
        "joint_control",
        "scalar",
        "any_control",
        "smooth",
        "static_composite",
        "static_ramp",
        "free_joint_fit",
        "free_ramp_fit",
        "free_smooth",
        "free_twice",
    ]
    # Paired comparisons uses a fixed list of reference identifiers.
    ids = [
        "history",
        "nested",
        "alternative",
        "direct",
        "separate",
        "fixed",
        "rank_choice",
        "hindsight",
    ]
    tables = []
    for period, weeks in periods(task):
        frame = meta.iloc[-weeks:].copy()
        frame["b"] = (frame.day - frame.day.min()) // 14
        for start in range(0, len(names), len(ids)):
            refs = names[start : start + len(ids)]
            aliases = dict(zip(refs, ids, strict=False))
            back = {v: k for k, v in aliases.items()}
            values = {
                aliases.get(key, key): {metric: v[-weeks:] for metric, v in score.items()}
                for key, score in scores.items()
            }
            a = repair.comparisons(task, frame, values, 14).replace({"method": back, "ref": back})
            a = a[a.ref.isin(refs)].copy()
            a["period"] = period
            a["skill"] = 100 * (1 - a["mean"] / a["ref_mean"])
            a["ref_source"] = a.ref.map(choice).fillna(a.ref)
            tables.append(a)
    out = pd.concat(tables, ignore_index=True)
    assert not out.duplicated(["period", "method", "ref", "metric"]).any()
    assert np.isfinite(out[["mean", "diff", "low", "high", "skill"]]).all().all()
    return out


def check(task, df):
    source = pd.read_csv(HERE / f"{task}_chronos_scores.csv").query(
        'ref=="history" and metric in ("peak","total","ramp")'
    )
    for cap in repair.CAPS:
        key = "protected" + str(round(cap * 100)) + "_"
        chosen = df[(df.ref == "history") & df.method.str.startswith(key)].copy()
        chosen["method"] = chosen.method.str.removeprefix(key)
        ref = source[source.power == cap].copy()
        both = chosen.merge(
            ref, how="left", on=["period", "method", "metric"], validate="one_to_one"
        )
        assert len(both) == len(chosen)
        for column in ["mean", "ref_mean", "diff", "low", "high"]:
            np.testing.assert_allclose(
                both[column + "_x"], both[column + "_y"], rtol=0.0, atol=1.0e-8
            )
    print(task, "reproduced protected scores and interval endpoints", flush=True)


def run():
    repair.configure()
    p = cc.pipeline()
    for task in sys.argv[1:] or ("neso", "europe"):
        train, test = panels(task, p, with_levels=True)
        predictions, choice = baselines(task, train, test)
        logs = []
        for cap in (-np.inf, *repair.CAPS):
            more, stats = variants(task, train, test, cap)
            logs.extend(stats)
            predictions.update(more)
            print(task, "fitted", cap, flush=True)
        df = compare(task, test[0], predictions, choice)
        df.to_csv(HERE / f"{task}_controls.csv", index=False)
        pd.DataFrame(logs).to_csv(HERE / f"{task}_cost.csv", index=False)
        print(
            df.query('method=="protected20_joint_fit" and metric=="ramp"')
            .pivot(index="period", columns="ref", values="skill")
            .round(2)
            .to_string(),
            flush=True,
        )
        if (HERE / f"{task}_chronos_scores.csv").exists() and pd.read_csv(
            HERE / f"{task}_chronos_scores.csv"
        ).power.nunique() == 3:
            check(task, df)


if __name__ == "__main__":
    run()
