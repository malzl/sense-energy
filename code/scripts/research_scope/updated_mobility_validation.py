"""Coverage, source-boundary checks and stability of the weekly visit clusters."""

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from updated_mobility import DATES, OUT, anatomy, source


def main():
    v, mvp, _, matched = source()
    stable = v.loc[:, v.count() >= 330]

    def classify(x):
        weekday = x.groupby(x.index.dayofweek).mean().div(x.mean(), axis=1).T
        return KMeans(n_clusters=2, n_init=20, random_state=20261126).fit_predict(weekday)

    a = classify(stable.loc[:"2024-06-30"])
    b = classify(stable.loc["2024-07-01":])
    info = {"weekday_clusters_first_vs_second_half_ari": adjusted_rand_score(a, b)}
    rows = []
    for site in mvp.columns.difference(["university"]):
        if site in matched.index:
            tab = pd.concat([mvp[site], v[matched[site]]], axis=1).dropna()
            rows.append(
                dict(
                    site=site,
                    matched_days=len(tab),
                    correlation=tab.corr().iloc[0, 1],
                    new_to_old_visit_total=tab.iloc[:, 1].sum() / tab.iloc[:, 0].sum(),
                )
            )
        else:
            rows.append(dict(site=site, matched_days=0))
    info["previous_campuses"] = rows
    data = anatomy.wc.panel()
    visits = v[matched.to_numpy()].set_axis(matched.index, axis=1)
    data = data.merge(
        visits.rename_axis("date").stack().rename("visits").reset_index(), on=["date", "site_code"]
    )
    data = data.groupby("site_code").filter(lambda g: len(g) >= 120)
    data["log_visits"] = np.log(data.visits)
    data["month"] = data.date.dt.month
    data["dow"] = data.date.dt.dayofweek
    residuals = anatomy.mobility_partial(data)
    results = []
    for _, site in residuals.groupby("site_code"):
        results.append(site[["footfall_pct", "demand_pct"]].corr().iloc[0, 1])
    info["median_partial_correlation"] = np.nanmedian(results)
    # Sensitivity to changes in the composition of reporting venues throughout the year.
    full = v.dropna(axis=1)
    month = pd.DataFrame(
        {
            "records": v.count(axis=1).groupby(DATES.month).sum(),
            "full_cohort_median_relative_visits": full.groupby(DATES.month)
            .mean()
            .div(full.mean())
            .median(axis=1),
        }
    )
    month.to_csv(OUT / "visits_reporting_by_month.csv")
    (OUT / "source_and_cluster_checks.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
