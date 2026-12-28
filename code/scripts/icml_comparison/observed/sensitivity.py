"""Public leaderboard sensitivity to source exclusions and multiple submissions."""

from itertools import combinations

import numpy as np
import pandas as pd
from leaderboard import OUT, group, load, ratios, table

if __name__ == "__main__":
    d = load(OUT / "fev-6bd7352.tar.gz")
    fm = "timesfm-2_5"
    flag = table(d, "trained_on_this_dataset").eq(True)
    f = flag[fm].to_numpy()
    g = flag.index.map(group).to_numpy()
    groups = sorted(set(g[f]))
    models = [
        "timesfm-3",
        "chronos-3-large",
        "chronos-2",
        "timestral-209m",
        "tirex-2",
        "lightgbm",
        "seasonal_naive",
        "chronos-bolt",
    ]
    adjust = []
    ranks = []
    for metric in ["SQL", "MASE"]:
        v = table(d, metric)
        z = np.log(v[[fm]].to_numpy() / v[models].to_numpy())
        for size in [0, 1, 2]:
            for drop in combinations(groups, size):
                remaining = ~np.isin(g, drop)
                yes = f & remaining
                no = ~f & remaining
                for j, k in enumerate(models):
                    adjust.append(
                        dict(
                            metric=metric,
                            reference=k,
                            excluded=",".join(drop),
                            sources=len(groups) - size,
                            n=yes.sum(),
                            flag=ratios(z[yes, j].mean()),
                            other=ratios(z[no, j].mean()),
                            wins=(z[yes, j] < 0).sum(),
                        )
                    )
        skill = np.log(v.div(v["seasonal_naive"], axis=0).clip(0.01, 100).fillna(1))
        imputed = skill.mask(flag, skill["chronos-bolt"], axis=0)
        for selection, models_kept in [
            ("all", skill.columns),
            ("visible", d.loc[~d.hidden, "key"].unique()),
            (
                "complete_pretrained",
                d.loc[(d.model_type == "pretrained") & d.zero_shot, "key"]
                .value_counts()
                .loc[lambda n: n == 100]
                .index,
            ),
        ]:
            for scope, values in [
                ("raw", skill),
                ("imputed", imputed),
                ("remove_own_flag", skill.loc[~f]),
                ("no_task_flag", skill.loc[~flag.any(axis=1)]),
                ("no_family_flag", skill.loc[~np.isin(g, np.unique(g[flag.any(axis=1)]))]),
            ]:
                s = ratios(values[models_kept].mean())
                ranks.append(
                    dict(
                        metric=metric,
                        scope=scope,
                        selection=selection,
                        entries=len(s),
                        tasks=len(values),
                        rank=int(s.rank(ascending=False)[fm]),
                        skill=s[fm],
                    )
                )
    pd.DataFrame(ranks).to_csv(OUT / "rank_sensitivity.csv", index=False)
    pd.DataFrame(adjust).to_csv(OUT / "timesfm_exclusions.csv", index=False)
    some = d[d.family.isin(groups) & d.key.isin([*models, fm])].copy()
    some[
        [
            "key",
            "task_name",
            "family",
            "num_windows",
            "horizon",
            "num_forecasts",
            "SQL",
            "MASE",
            "fev_version",
            "dataset_fingerprint",
            "trained_on_this_dataset",
        ]
    ].to_csv(OUT / "timesfm_sources.csv", index=False)
    print(pd.DataFrame(ranks).query('metric=="SQL"').round(3))
    print(
        pd.DataFrame(adjust)
        .query('metric=="SQL" and excluded=="kdd_cup_2022,proenfo"')
        .round(2)
        .to_string(index=False)
    )
