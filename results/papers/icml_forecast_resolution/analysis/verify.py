"""Independent checks for public scores, sensitivity estimates and aggregates."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def read(name):
    return pd.read_csv(HERE / (name + ".csv"))


def repeat(a, b):
    keys = ["method", "ref", "metric"]
    df = read(a + "_scores").merge(read(b + "_scores"), on=keys, validate="1:1")
    assert len(df) > 500
    cols = ["gain", "low", "high", "wins", "units", "groups", "cases"]
    error = np.abs(df[[x + "_x" for x in cols]].values - df[[x + "_y" for x in cols]].values)
    print(a, b, "matched contrasts", len(df), "maximum difference", error.max())
    assert error.max() < 1.0e-5


def public(name, count):
    raw = read(name + "_raw")
    scores = read(name + "_scores")
    base = raw[raw.method == "native"].set_index("task")
    assert base.cases.sum() == count and len(base) == 31 and base.family.nunique() == 17
    groups = pd.factorize(base.family)[0]
    weight = np.random.default_rng(71921).exponential(size=(2999, 17))[:, groups]
    results = []
    for metric, df in scores.groupby("metric"):
        a = raw.pivot(index="task", columns="method", values=metric).loc[base.index]
        log = np.log(a.clip(lower=1.0e-12))
        assert np.isfinite(log.values).all()
        point = log.mean().values
        boot = (weight @ log.to_numpy()) / weight.sum(axis=1, keepdims=True)
        for ref, group in df.groupby("ref"):
            j = a.columns.get_indexer(group.method)
            k = a.columns.get_loc(ref)
            estimate = 100 * (-np.expm1(point[j] - point[k]))
            tails = np.percentile(-100 * np.expm1(boot[:, j] - boot[:, [k]]), [2.5, 97.5], axis=0)
            results.extend(
                np.abs(
                    group[["gain", "low", "high"]].to_numpy() - np.vstack([estimate, tails]).T
                ).ravel()
            )
    print(name, len(scores), "contrasts, max discrepancy in percentage points", max(results))
    assert max(results) < 0.00001
    return raw


def influence(raw):
    x = raw.pivot(index=["family", "task"], columns="method", values="ramp")
    for key in ["native", "ecc", "rank", "smooth", "pairs"]:
        loss = np.log(x.interval_envelope / x[key])
        families = loss.groupby("family")
        equal = 100 * (1 - np.exp(families.mean().mean()))
        omitting = 100 * (1 - np.exp((loss.sum() - families.sum()) / (len(loss) - families.size())))
        print(
            key,
            "task mean, equal family, omission range",
            100 * (1 - np.exp(loss.mean())),
            equal,
            omitting.min(),
            omitting.max(),
        )


def profiles():
    ratios = (
        read("repeats")
        .query("metric=='rate' and N>=96 and ref=='random' and method=='interval_envelope'")
        .set_index("group")
    )
    diagnostic = read("limits").query("grid=='ecc'").groupby("group").sum(numeric_only=True)
    np.testing.assert_allclose(diagnostic.actual / diagnostic.random, ratios.ratio, rtol=1.0e-7)
    assert diagnostic.n.sum() == 900
    print("Observed days below score bound", diagnostic.obs_mean.to_dict())
    a = read("controlled").query("N==96 and m==16").set_index("method")
    print(
        "Gaussian known-law score ratios",
        1 + a.loc[["native", "rank", "proposed", "restore"]].rate / 100,
    )
    for k, n in [
        ("clinical_bands", 21240),
        ("clinical_bands_extra", 19700),
        ("nhs_tempclim_temp", 21240),
        ("early_tempclim_temp", 23701),
    ]:
        df = read(k + "_scores")
        assert (df.cases == n).all() and (df.units == 77).all() and (df.groups == 18).all()


if __name__ == "__main__":
    influence(public("expanded_envelopes", 36118))
    public("sensitivity_public", 1984)
    for n in (8, 16, 32):
        public("thin" + str(n), 1984)
    repeat("expanded", "expanded_envelopes")
    repeat("clinical", "clinical_bands")
    repeat("clinical_extra", "clinical_bands_extra")
    profiles()
