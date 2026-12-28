"""Observational comparisons using raw submitted errors before leaderboard imputation."""

import argparse
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from common import OUT

REVISION = "6bd73527501b18701b3410dde9064b0e10e96375"
PREFIX = "benchmarks/fev_bench/"
REF = ["seasonal_naive", "lightgbm"]
BOLT = "chronos-bolt"


def group(task):
    name = re.sub(r"_\d+[THDWMQY]$", "", task.split("/")[0])
    for key in ["favorita", "fred", "boomlet", "epf", "proenfo", "solar", "rohlik", "uk_covid"]:
        if name.startswith(key + "_"):
            return key
    return name


def load(archive):
    with tarfile.open(archive) as tar:
        model = yaml.safe_load(tar.extractfile(PREFIX + "models.yaml"))
        raw = pd.concat(
            [pd.read_csv(tar.extractfile(f"{PREFIX}results/{k}.csv")).assign(key=k) for k in model]
        )
    assert len(raw) == 7185 and len(model) == 72 and not raw.duplicated(["task_name", "key"]).any()
    assert raw.trained_on_this_dataset.dtype == bool
    cols = [
        "dataset_config",
        "target",
        "seasonality",
        "initial_cutoff",
        "quantile_levels",
        "num_forecasts",
        "horizon",
        "num_windows",
        "window_step_size",
    ]
    assert raw.groupby("task_name")[cols].nunique().max().max() == 1
    raw["family"] = raw.task_name.map(group)
    raw["model_type"] = raw.key.map({k: v["model_type"] for k, v in model.items()})
    raw["zero_shot"] = raw.key.map({k: v.get("zero_shot", False) for k, v in model.items()})
    raw["hidden"] = raw.key.map({k: v.get("hidden", False) for k, v in model.items()})
    return raw


def table(raw, field):
    return raw.pivot(index="task_name", columns="key", values=field).sort_index()


def ratios(y):
    return 100 * (1 - np.exp(y))


def global_ranks(raw, metric):
    v = table(raw, metric)
    f = table(raw, "trained_on_this_dataset").eq(True)
    assert not f[BOLT].any()
    x = v.div(v[REF[0]], axis=0).clip(0.01, 100).fillna(1.0)
    adjusted = x.mask(f, x[BOLT], axis=0)
    out = pd.DataFrame(
        dict(
            raw=ratios(np.log(x).mean()),
            leaderboard=ratios(np.log(adjusted).mean()),
            flags=f.sum(),
            failures=v.isna().sum(),
        )
    )
    for name in ("raw", "leaderboard"):
        out["rank_" + name] = out[name].rank(ascending=False, method="min").astype(int)
    out["delta_rank"] = out.rank_raw - out.rank_leaderboard
    out["model_name"] = raw.groupby("key").model_name.first()
    out["metric"] = metric
    return out.sort_values("rank_leaderboard").reset_index()


def pairs(raw, metric):
    keys = [
        k
        for k in sorted(set(raw.loc[(raw.model_type == "pretrained") & raw.zero_shot, "key"]))
        if raw.key.eq(k).sum() == 100
    ]
    v = table(raw, metric)
    f = table(raw, "trained_on_this_dataset").eq(True)
    fp = table(raw, "dataset_fingerprint")
    assert v[keys + REF].notna().all().all() and (v[keys + REF] > 0).all().all()
    g = np.array([group(k) for k in v.index])
    a = [k for k in keys if f[k].any()]
    b = [k for k in keys if not f[k].any()]
    anyflag = f.any(axis=1).to_numpy()
    clean = ~np.isin(g, np.unique(g[anyflag]))
    print(
        metric,
        len(a),
        len(b),
        "tasks with any flags",
        anyflag.sum(),
        "families",
        len(set(g)),
        "strict",
        clean.sum(),
        flush=True,
    )
    visible = set(raw.loc[~raw.hidden, "key"])
    records = []
    summaries = []
    for i, k in enumerate(a):
        flag = f[k].to_numpy()
        if not flag.any():
            continue
        family = np.unique(g[flag])
        other = ~np.isin(g, family)
        compared = b + REF
        z = np.log(v[[k]].to_numpy() / v[compared].to_numpy())
        rng = np.random.default_rng(9987 + i)
        # Shared positive weights within each source family, paired across models and splits.
        gs, fi = np.unique(g, return_inverse=True)
        weights = rng.exponential(size=(4999, len(gs)))[:, fi]

        def distribution(mask, z=z, weights=weights):
            means = z[mask].mean(0)
            w = weights[:, mask]
            samples = w @ z[mask] / w.sum(1, keepdims=True)
            estimate = ratios(means)
            low, high = np.quantile(ratios(samples), [0.025, 0.975], axis=0)
            means_by_family = np.stack(
                [z[mask & (g == c)].mean(0) for c in np.unique(g[mask])]
            ).mean(0)
            return estimate, low, high, samples, ratios(means_by_family)

        flagged = distribution(flag)
        regular = distribution(~flag)
        more = distribution(clean)
        diff = ratios(flagged[3]) - ratios(regular[3])
        dlo, dhi = np.quantile(diff, [0.025, 0.975], axis=0)
        loo = []
        for c in family:
            m = g != c
            if (m & flag).any():
                loo.append((ratios(z[m & flag].mean(0)), ratios(z[m & ~flag].mean(0))))
        for j, c in enumerate(compared):
            d = dict(
                metric=metric,
                model=k,
                reference=c,
                visible=c in visible,
                flagged=int(flag.sum()),
                families=len(family),
                unflagged=int((~flag).sum()),
                any_flag_excluded=int(clean.sum()),
                matching_fingerprints=int((fp[k] == fp[c]).sum()),
            )
            for label, x in [("flag", flagged), ("other", regular), ("strict", more)]:
                d[label] = x[0][j]
                if label != "flag" or len(family) > 1:
                    d[label + "_lo"] = x[1][j]
                    d[label + "_hi"] = x[2][j]
                d[label + "_macro"] = x[4][j]
            d.update(
                win_flag=int((z[flag, j] < 0).sum()),
                win_other=int((z[~flag, j] < 0).sum()),
                difference=d["flag"] - d["other"],
                other_families=ratios(z[other, j].mean()),
                win_on_flag=d["flag"] > 0 > d["other"],
                win_on_other=d["flag"] < 0 < d["other"],
                loo_count=sum(1 for r, s in loo if r[j] > 0 > s[j]),
                loo_total=len(loo),
            )
            if len(family) > 1:
                d.update(difference_lo=dlo[j], difference_hi=dhi[j])
            records.append(d)
        for mask, label in [
            (flag, "flagged"),
            (~flag, "other"),
            (other, "exclude_own_family"),
            (clean, "exclude_any_family"),
        ]:
            for base in REF:
                loss = v.loc[mask, compared + [k]].div(v.loc[mask, base], axis=0)
                for name, val in ratios(np.log(loss).mean()).items():
                    summaries.append(
                        dict(
                            metric=metric,
                            split_model=k,
                            split=label,
                            model=name,
                            n=mask.sum(),
                            reference=base,
                            skill=val,
                        )
                    )
    return pd.DataFrame(records), pd.DataFrame(summaries)


def main(path):
    raw = load(path)
    raw.loc[
        raw.trained_on_this_dataset, ["key", "model_name", "task_name", "family", "SQL", "MASE"]
    ].to_csv(OUT / "flagged.csv", index=False)
    ranks = pd.concat([global_ranks(raw, metric) for metric in ["SQL", "MASE"]])
    ranks.to_csv(OUT / "fev_ranks.csv", index=False)
    a, b = zip(*(pairs(raw, m) for m in ["SQL", "MASE"]), strict=True)
    pairs_all = pd.concat(a)
    pairs_all.to_csv(OUT / "fev_pairs.csv", index=False)
    pd.concat(b).to_csv(OUT / "fev_skill.csv", index=False)
    x = pairs_all.query('metric=="SQL"')
    print(ranks.query('metric=="SQL" and flags > 0').round(3).to_string(index=False))
    print(
        x.loc[
            x.reference.isin(["chronos-3-large", "chronos-bolt", "timesfm-3", "lightgbm"]),
            [
                "model",
                "reference",
                "families",
                "flag",
                "other",
                "strict",
                "flag_lo",
                "flag_hi",
                "other_lo",
                "other_hi",
                "difference_lo",
                "difference_hi",
            ],
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, default=OUT / "fev-6bd7352.tar.gz")
    main(p.parse_args().archive)
