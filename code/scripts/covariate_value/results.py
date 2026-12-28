"""Small aggregate tables for the research note. No raw electricity data in these files."""

import analyse
import matched
import numpy as np
import pandas as pd
import shares
from analyse import NAMES, OUT, bootstrap, gain, get


def summary_table():
    rows = []
    dose = []
    for f in sorted(OUT.glob("*.npz")):
        if f.name.startswith("pipeline") or "partial" in f.name:
            continue
        a = f.stem.split("_")
        if a[0] not in NAMES:
            continue
        source, seed, model, method = a[:4]
        if source not in NAMES or model not in ("c2", "c2pair", "c3"):
            continue
        if model == "c2pair" and (source == "sparse" and seed == "21" or a[5] != "11"):
            continue
        if model == "c2" and a[-1] != "12":
            continue
        if model == "c3":
            if a[5] not in ("11", "zero"):
                continue
            method = "zero" if a[5] == "zero" else "last six blocks"
        d = get(f)
        for group, select in [
            ("training", d["fold"] == 0),
            ("excluded", d["fold"] == 1),
            ("later", d["fold"] == 2),
        ]:
            for k, what in [
                ("1", "artificial"),
                ("2", "real"),
                ("13", "new phases"),
                ("17", "new sample"),
                ("15", "constant"),
            ]:
                if "c" + k not in d:
                    continue
                removed = d["c" + k]
                both = d["c12"]
                low, high = bootstrap(source, d, select, removed, both)
                units = np.unique(d["site"][select])
                wins = np.bincount(d["site"][select], weights=removed[select] - both[select]) > 0
                rows.append(
                    dict(
                        dataset=source,
                        seed=seed,
                        model=model,
                        recipe=method,
                        sample=group,
                        comparison=what,
                        n=select.sum(),
                        mean_exposures=d["counts"].mean(),
                        without=removed[select].mean(),
                        with_both=both[select].mean(),
                        gain=gain(removed[select], both[select]),
                        lo=low,
                        hi=high,
                        n_series=len(units),
                        n_positive=wins.sum(),
                    )
                )
        if model in ("c2", "c2pair") and method != "zero":
            count = d["counts"]
            idx = np.argsort(count, kind="stable")
            for z, sub in enumerate(np.array_split(idx, 5)):
                dose.append(
                    dict(
                        dataset=source,
                        seed=seed,
                        recipe=method,
                        quintile=z + 1,
                        n=len(sub),
                        mean_count=count[sub].mean(),
                        true_gain=gain(d["c2"][sub], d["c12"][sub]),
                        artificial_gain=gain(d["c1"][sub], d["c12"][sub]),
                        phase_gain=gain(d["c13"][sub], d["c12"][sub]),
                    )
                )
    pd.DataFrame(dose).to_csv(OUT / "counts.csv", index=False)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "main_results.csv", index=False)
    return t


def pipeline():
    if not any(OUT.glob("pipeline_*_1.npz")):
        return
    rows = []
    for opt in ("independent", "joint", "raw"):
        paths = {
            s: OUT / f"pipeline_{opt}_{s}.npz" for s in ("1", "12", "2", "none", "15", "17", "18")
        }
        scores = {s: get(p) for s, p in paths.items() if p.exists()}
        if "12" not in scores:
            continue
        for key1, key2, label in [
            ("1", "12", "artificial"),
            ("2", "12", "real"),
            ("2", "1", "real versus synthetic"),
            ("1", "15", "add constant"),
            ("1", "17", "add fresh draw"),
            ("1", "18", "add white noise"),
            ("17", "12", "new sample"),
            ("15", "12", "constant"),
            ("none", "1", "temperature alone"),
            ("none", "2", "artificial alone"),
            ("none", "12", "both"),
        ]:
            if key1 not in scores or key2 not in scores:
                continue
            a, b = scores[key1], scores[key2]
            n = min(len(a["score"]), len(b["score"]))
            np.testing.assert_array_equal(a["ix"][:n], b["ix"][:n])
            x, y = a["score"][:n], b["score"][:n]
            subset = {k: a[k][:n].flatten() for k in ("day", "group", "site")}
            low, high = bootstrap("sparse", subset, np.ones(x.size, bool), x.flatten(), y.flatten())
            rows.append(
                dict(
                    mode=opt,
                    comparison=label,
                    dates=n,
                    sites=len(np.unique(subset["site"])),
                    n=x.size,
                    base=x.mean(),
                    alternative=y.mean(),
                    gain=gain(x.ravel(), y.ravel()),
                    lo=low,
                    hi=high,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "pipeline_summary.csv", index=False)
    return pd.DataFrame(rows)


def refits(df):
    # Display the identical rows of the four matched comparisons.
    a = df[(df["method"].isin(["refit", "remove"])) & (df["sample"].isin(["training", "later"]))]
    a = a[
        ((a["family"] == "ttm") & (a.epoch == "16"))
        | (a.family == "c2pair")
        | ((a.family == "c3") & (a.epoch == "16"))
    ]
    a = a[a.schedule != "zero"]
    index = ["dataset", "family", "seed", "channels", "schedule", "channel", "covariate"]
    tab = a.pivot_table(index=index, columns=["method", "sample"], values="gain").reset_index()
    tab.columns = ["_".join(filter(bool, x)) for x in tab.columns]
    tab.to_csv(OUT / "matched_refits.csv", index=False)
    return tab


if __name__ == "__main__":
    matched.main()
    df, mat = analyse.run(False)
    tab = refits(df)
    shares.run()
    t = summary_table()
    p = pipeline()
    import diagnostics

    diagnostics.run()
    print(
        t.query('comparison=="artificial"')
        .pivot_table(index=["dataset", "model", "recipe"], columns="sample", values="gain")
        .round(3)
    )
